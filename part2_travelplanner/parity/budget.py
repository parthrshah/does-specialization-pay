"""Token-budget governor: one ledger per episode, charged on every LLM call.

The cap counts prompt + completion tokens across ALL calls in an episode
(agents, supervisor routing, critique, verification, repair). Usage comes
from the provider's `usage_metadata`; a character-based estimate is used
only to decide whether the next call still fits, and as a fallback when a
provider omits usage.
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field

CHARS_PER_TOKEN = 3.6  # typical for GPT/Llama-style BPE on English + JSON
# Pre-call estimates are inflated by this factor before the fit check, so a tokenizer that is
# denser than the estimate (code, JSON, numbers) cannot push an episode past its cap. The pilot
# logs estimate vs. provider count per call (`prompt_estimate_ratio`) to recalibrate it.
EST_SAFETY = 1.15
CALIB_MARGIN = 1.05  # on top of the calibrated ratio
PRIOR_RATIO = {"anthropic": 1.45, "claude": 1.45}  # Claude 4.7+ tokenizer: ~30% more tokens per character


class Calibrator:
    """Online, per-model correction of the character-based prompt estimate.

    After every call the provider's prompt count is compared with our raw estimate. Fit checks
    use the 95th percentile of recent ratios (x 1.05), so a denser tokenizer cannot push an
    episode over its cap. Until 5 calls are observed, a conservative prior is used.
    """

    def __init__(self, window: int = 400):
        self.window = window
        self._ratios: dict[str, deque] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _prior(model: str) -> float:
        provider = model.split(":", 1)[0].lower()
        return max(EST_SAFETY, PRIOR_RATIO.get(provider, 1.0))

    def observe(self, model: str, actual_prompt: int, raw_estimate: int) -> None:
        if raw_estimate <= 0 or actual_prompt <= 0:
            return
        with self._lock:
            self._ratios.setdefault(model, deque(maxlen=self.window)).append(actual_prompt / raw_estimate)

    def multiplier(self, model: str) -> float:
        with self._lock:
            r = sorted(self._ratios.get(model, ()))
        if len(r) < 5:
            return self._prior(model)
        return max(1.0, r[min(len(r) - 1, int(0.95 * len(r)))]) * CALIB_MARGIN

    def snapshot(self) -> dict:
        with self._lock:
            return {
                m: {"n": len(r), "p50": sorted(r)[len(r) // 2], "p95": sorted(r)[int(0.95 * (len(r) - 1))]}
                for m, r in self._ratios.items()
                if r
            }


class SpendGuard:
    """Experiment-wide dollar cap. Episodes check it before they start; in-flight episodes finish,
    so the worst-case overshoot is (concurrency x the most expensive episode)."""

    def __init__(self, limit_usd: float | None = None, already_spent: float = 0.0):
        self.limit = limit_usd
        self.spent = float(already_spent)
        self._lock = threading.Lock()

    def add(self, usd: float) -> None:
        if usd:
            with self._lock:
                self.spent += usd

    @property
    def exhausted(self) -> bool:
        return self.limit is not None and self.spent >= self.limit


class BudgetExhausted(RuntimeError):
    """The next call would not fit in the remaining (non-reserve) budget."""


def estimate_tokens_text(text: str) -> int:
    return math.ceil(len(text or "") / CHARS_PER_TOKEN)


def estimate_tokens(messages, tool_schemas: list[dict] | None = None) -> int:
    chars = 0
    for m in messages:
        content = m.content if hasattr(m, "content") else str(m)
        chars += len(content if isinstance(content, str) else json.dumps(content))
        for tc in getattr(m, "tool_calls", None) or []:
            chars += len(json.dumps(tc.get("args", {}))) + 30
        chars += 12  # role/formatting overhead per message
    if tool_schemas:
        chars += len(json.dumps(tool_schemas))
    return math.ceil(chars / CHARS_PER_TOKEN)


@dataclass
class TokenLedger:
    cap: int
    reserve: int
    prompt_tokens: int = 0
    completion_tokens: int = 0  # includes reasoning tokens when the provider reports them
    reasoning_tokens: int = 0  # breakdown only (already inside completion_tokens)
    calls: int = 0
    estimated_calls: int = 0  # calls where the provider gave no usage
    by_phase: dict = field(default_factory=dict)
    by_role: dict = field(default_factory=dict)
    refused: int = 0
    truncated: int = 0  # calls that stopped at max_tokens (finish_reason == "length"); reasoning models risk this
    clamped: int = 0  # calls whose max_tokens was cut to the remaining budget
    cost_usd: float = 0.0
    cache_read_tokens: int = 0  # part of prompt_tokens served from the provider's prompt cache
    cache_write_tokens: int = 0
    estimate_ratios: list = field(default_factory=list, repr=False)  # provider prompt / our estimate
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def used(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def remaining(self) -> int:
        return self.cap - self.used

    @property
    def overrun(self) -> int:
        return max(0, self.used - self.cap)

    def fits(self, est_prompt: int, max_completion: int, use_reserve: bool = False) -> bool:
        limit = self.cap if use_reserve else self.cap - self.reserve
        return self.used + math.ceil(est_prompt * EST_SAFETY) + max_completion <= limit

    def headroom(self, est_prompt: int, use_reserve: bool = False) -> int:
        """Completion tokens still affordable after a prompt of `est_prompt` (already calibrated)."""
        limit = self.cap if use_reserve else self.cap - self.reserve
        return limit - self.used - est_prompt

    def charge(
        self,
        prompt: int,
        completion: int,
        phase: str,
        role: str,
        estimated: bool = False,
        reasoning: int = 0,
        est_prompt: int | None = None,
        truncated: bool = False,
        cost: float = 0.0,
        cache_read: int = 0,
        cache_write: int = 0,
        clamped: bool = False,
    ) -> None:
        with self._lock:
            self.truncated += int(truncated)
            self.clamped += int(clamped)
            self.cost_usd += cost
            self.cache_read_tokens += cache_read
            self.cache_write_tokens += cache_write
            self.prompt_tokens += prompt
            self.completion_tokens += completion
            self.reasoning_tokens += reasoning
            self.calls += 1
            self.estimated_calls += int(estimated)
            if est_prompt and not estimated:
                self.estimate_ratios.append(prompt / est_prompt)
            for bucket, key in ((self.by_phase, phase), (self.by_role, role)):
                b = bucket.setdefault(key, {"prompt": 0, "completion": 0, "calls": 0})
                b["prompt"] += prompt
                b["completion"] += completion
                b["calls"] += 1

    def summary(self) -> dict:
        return {
            "cap": self.cap,
            "reserve": self.reserve,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.used,
            "reasoning_tokens": self.reasoning_tokens,
            "prompt_estimate_ratio": (
                sorted(self.estimate_ratios)[len(self.estimate_ratios) // 2] if self.estimate_ratios else None
            ),
            "calls": self.calls,
            "estimated_calls": self.estimated_calls,
            "refused_calls": self.refused,
            "truncated_calls": self.truncated,
            "clamped_calls": self.clamped,
            "cost_usd": round(self.cost_usd, 6),
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "overrun": self.overrun,
            "by_phase": self.by_phase,
            "by_role": self.by_role,
        }


class RateLimiter:
    """Shared sliding-window limiter for requests/min and tokens/min across worker threads."""

    def __init__(self, rpm: int | None = None, tpm: int | None = None):
        self.rpm, self.tpm = rpm, tpm
        self._events: deque[tuple[float, int]] = deque()
        self._lock = threading.Lock()

    def acquire(self, tokens: int) -> None:
        if not self.rpm and not self.tpm:
            return
        while True:
            with self._lock:
                now = time.monotonic()
                while self._events and now - self._events[0][0] > 60:
                    self._events.popleft()
                req_ok = not self.rpm or len(self._events) < self.rpm
                tok_ok = not self.tpm or sum(t for _, t in self._events) + tokens <= self.tpm
                if req_ok and tok_ok:
                    self._events.append((now, tokens))
                    return
                wait = 60 - (now - self._events[0][0]) + 0.05 if self._events else 1.0
            time.sleep(min(max(wait, 0.05), 5.0))
