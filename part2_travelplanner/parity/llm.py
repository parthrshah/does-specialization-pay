"""Model access. Every LLM call in every condition goes through `LLMGateway.call`.

That single chokepoint is what makes compute parity auditable: it checks the
budget before the call, charges provider-reported usage after it, applies the
shared rate limiter, and records a trace event.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool

from .budget import (
    BudgetExhausted,
    Calibrator,
    RateLimiter,
    SpendGuard,
    TokenLedger,
    estimate_tokens,
    estimate_tokens_text,
)


def build_chat_model(
    spec: str,
    temperature: float | None = 0.0,
    max_retries: int = 6,
    timeout: float = 120.0,
    model_kwargs: dict | None = None,
) -> BaseChatModel:
    """`spec` is '<provider>:<model>', e.g. 'anthropic:claude-haiku-5-5' or 'groq:openai/gpt-oss-120b'.

    Claude uses the native adapter (exact cache/thinking accounting, effort, no sampling
    parameters: Claude 5.5 models reject a non-default temperature). Other providers go
    through LangChain's `init_chat_model`. Groq retired llama-3.3-70b-versatile and
    llama-3.1-8b-instant on 2026-08-16 (replacements: openai/gpt-oss-120b, openai/gpt-oss-20b).
    """
    provider, _, name = spec.partition(":")
    if not name:
        raise ValueError(f"model spec must be provider:model, got {spec!r}")
    kwargs = dict(model_kwargs or {})
    if provider in ("anthropic", "claude"):
        from .providers.anthropic import ClaudeChatModel

        allowed = {"effort", "thinking", "prompt_cache", "max_retries", "timeout", "retry_attempts"}
        bad = set(kwargs) - allowed
        if bad:
            raise ValueError(f"unsupported Claude settings {sorted(bad)}; allowed: {sorted(allowed)}")
        kwargs.setdefault("max_retries", 2)
        kwargs.setdefault("timeout", max(timeout, 300.0))
        return ClaudeChatModel(model=name, **kwargs)
    from langchain.chat_models import init_chat_model

    if temperature is not None:
        kwargs["temperature"] = temperature
    return init_chat_model(name, model_provider=provider, max_retries=max_retries, timeout=timeout, **kwargs)


class LLMGateway:
    """Single chokepoint for every LLM call: budget check, clamped max_tokens, usage, cost, trace."""

    def __init__(
        self,
        model: BaseChatModel,
        ledger: TokenLedger,
        limiter: RateLimiter | None = None,
        trace: list | None = None,
        model_name: str = "unknown",
        calibrator: Calibrator | None = None,
        spend: SpendGuard | None = None,
        min_completion: int = 256,
        exact_counting: bool = True,
    ):
        self.model = model
        self.ledger = ledger
        self.limiter = limiter
        self.trace = trace if trace is not None else []
        self.model_name = model_name
        self.calibrator = calibrator or Calibrator()
        self.spend = spend
        self.min_completion = min_completion
        self.exact_counting = exact_counting

    def call(
        self,
        messages: list[BaseMessage],
        *,
        role: str,
        phase: str,
        max_tokens: int,
        tools: list | None = None,
        use_reserve: bool = False,
        min_tokens: int | None = None,
    ) -> AIMessage:
        schemas = [convert_to_openai_tool(t) for t in tools] if tools else None
        raw_est = estimate_tokens(messages, schemas)
        est, exact = math.ceil(raw_est * self.calibrator.multiplier(self.model_name)), False
        counter = getattr(self.model, "count_prompt_tokens", None) if self.exact_counting else None
        if counter is not None:
            try:  # exact count when the provider offers it (Claude: free endpoint); estimate otherwise
                est, exact = math.ceil(counter(messages, tools) * 1.01) + 8, True
            except Exception as e:  # noqa: BLE001 - counting is an optimisation, never a failure
                self.trace.append({"role": role, "phase": phase, "count_error": f"{type(e).__name__}: {e}"[:200]})
        room = self.ledger.headroom(est, use_reserve=use_reserve)
        need = min(max_tokens, min_tokens if min_tokens is not None else self.min_completion)
        if room < need:
            self.ledger.refused += 1
            raise BudgetExhausted(f"{role}/{phase}: needs ~{est}+{need}, remaining {self.ledger.remaining}")
        out_cap = min(max_tokens, room)
        if self.limiter:
            self.limiter.acquire(est + out_cap)
        runnable = self.model.bind_tools(tools) if tools else self.model
        runnable = runnable.bind(max_tokens=out_cap)
        t0 = time.time()
        ai = runnable.invoke(messages)
        usage = getattr(ai, "usage_metadata", None) or {}
        meta = getattr(ai, "response_metadata", None) or {}
        reasoning = cache_read = cache_write = 0
        if usage.get("input_tokens") is not None:
            # output_tokens already includes any reasoning tokens; the detail is kept for reporting
            prompt, completion, estimated = int(usage["input_tokens"]), int(usage.get("output_tokens", 0)), False
            reasoning = int((usage.get("output_token_details") or {}).get("reasoning", 0) or 0)
            details = usage.get("input_token_details") or {}
            cache_read = int(details.get("cache_read", 0) or 0)
            cache_write = int(details.get("cache_creation", 0) or 0)
            self.calibrator.observe(self.model_name, prompt, raw_est)
        else:
            args = " ".join(str(tc.get("args")) for tc in (ai.tool_calls or []))
            prompt, completion, estimated = est, estimate_tokens_text(str(ai.content) + args), True
        finish = meta.get("finish_reason") or meta.get("stop_reason")
        cost = float(meta.get("cost_usd") or 0.0)
        self.ledger.charge(
            prompt,
            completion,
            phase=phase,
            role=role,
            estimated=estimated,
            reasoning=reasoning,
            est_prompt=raw_est,
            truncated=finish in ("length", "max_tokens"),
            cost=cost,
            cache_read=cache_read,
            cache_write=cache_write,
            clamped=out_cap < max_tokens,
        )
        if self.spend is not None:
            self.spend.add(cost)
        self.trace.append(
            {
                "role": role,
                "phase": phase,
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "reasoning_tokens": reasoning,
                "cache_read_tokens": cache_read,
                "estimated_prompt": est,
                "exact_count": exact,
                "max_tokens": out_cap,
                "finish_reason": finish,
                "cost_usd": round(cost, 6),
                "tool_calls": [tc["name"] for tc in (ai.tool_calls or [])],
                "seconds": round(time.time() - t0, 3),
                "cumulative": self.ledger.used,
            }
        )
        return ai


class ScriptedChatModel(BaseChatModel):
    """Deterministic stand-in for an LLM, used by tests and harness dry runs.

    `policy(messages, tool_names) -> AIMessage` decides each reply. Usage is
    reported from character counts so the budget ledger is exercised exactly
    as with a real provider.
    """

    policy: Any = None

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        names = [convert_to_openai_tool(t)["function"]["name"] for t in tools]
        return self.bind(tool_names=names, **kwargs)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        policy: Callable = self.policy
        ai = policy(messages, kwargs.get("tool_names") or [])
        prompt = estimate_tokens(messages)
        args = " ".join(str(tc.get("args")) for tc in (ai.tool_calls or []))
        completion = estimate_tokens_text(str(ai.content) + args)
        ai.usage_metadata = {"input_tokens": prompt, "output_tokens": completion, "total_tokens": prompt + completion}
        return ChatResult(generations=[ChatGeneration(message=ai)])
