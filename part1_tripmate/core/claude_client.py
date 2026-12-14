"""
core/claude_client.py
=====================
Claude (Anthropic Messages API) behind the same .invoke() interface the rest of
TripMate uses for OpenRouter models, so every design runs unchanged on Claude.

Settings held fixed for every call, so only the architecture varies:
  * thinking disabled: Llama models in Part 1 do not think either, and thinking
    tokens would otherwise eat into each agent's max_tokens.
  * no temperature: Claude 5.5 models reject non-default sampling parameters.
  * automatic prompt caching: cheaper, and it does not change the tokens a call
    processes, so the token budget (compute parity) is unaffected.

Usage is reported the same way as for OpenRouter: input tokens include cache
reads and writes, output tokens include everything generated.
"""
import os
import random
import time
from types import SimpleNamespace

# USD per million tokens: (input, output, cache-read multiplier, cache-write multiplier)
# Source: platform.claude.com/docs/en/about-claude/pricing (checked 2026-12-03)
CLAUDE_PRICES = {
    "claude-haiku-5-5": (0.10, 0.50, 0.10, 1.25),
    "claude-sonnet-5-5": (2.00, 10.00, 0.05, 1.25),
}

RETRYABLE = ("RateLimitError", "APIConnectionError", "APITimeoutError", "InternalServerError",
             "OverloadedError", "ServiceUnavailableError")


def claude_cost(model: str, uncached: int, output: int, cache_read: int, cache_write: int) -> float:
    price_in, price_out, read_mult, write_mult = CLAUDE_PRICES.get(model, (0.0, 0.0, 0.1, 1.25))
    return (uncached * price_in + cache_read * price_in * read_mult
            + cache_write * price_in * write_mult + output * price_out) / 1_000_000


class ClaudeChat:
    def __init__(self, model: str, max_attempts: int = 8):
        import anthropic  # needs ANTHROPIC_API_KEY in the environment

        if not os.getenv("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY is missing (needed for anthropic:* models).")
        self.model = model
        self.max_attempts = max_attempts
        self.client = anthropic.Anthropic(max_retries=2, timeout=300)

    def invoke(self, messages, max_tokens: int = 800, config=None, **_):
        system = "\n\n".join(m.content for m in messages if m.type == "system")
        turns = [{"role": "user" if m.type == "human" else "assistant", "content": m.content}
                 for m in messages if m.type != "system"]
        # thinking off for every model: Haiku accepts "disabled"; Sonnet 5.5 requires "between_tools", which
        # also means no thinking before a plain (tool-free) reply
        thinking = {"type": "between_tools"} if "sonnet" in self.model else {"type": "disabled"}
        request = {"model": self.model, "max_tokens": int(max_tokens), "messages": turns,
                   "thinking": thinking, "extra_body": {"cache_control": {"type": "ephemeral"}}}
        if system:
            request["system"] = system
        for attempt in range(self.max_attempts):
            try:
                resp = self.client.messages.create(**request)
                break
            except Exception as e:  # noqa: BLE001 - retry transient provider errors only
                if type(e).__name__ not in RETRYABLE or attempt == self.max_attempts - 1:
                    raise
                time.sleep(min(60, 2 ** attempt) * (0.5 + random.random()))
        u = resp.usage
        uncached = int(u.input_tokens or 0)
        cache_read = int(getattr(u, "cache_read_input_tokens", 0) or 0)
        cache_write = int(getattr(u, "cache_creation_input_tokens", 0) or 0)
        output = int(u.output_tokens or 0)
        text = "".join(getattr(b, "text", "") for b in resp.content if b.type == "text")
        return SimpleNamespace(
            content=text,
            usage_metadata={"input_tokens": uncached + cache_read + cache_write, "output_tokens": output},
            response_metadata={"token_usage": {"cost": claude_cost(self.model, uncached, output, cache_read,
                                                                  cache_write)},
                               "stop_reason": resp.stop_reason},
        )
