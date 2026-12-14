"""List prices used to turn token usage into dollars (USD per million tokens).

Source: https://platform.claude.com/docs/en/about-claude/pricing (checked 2026-12-03).
Prices are only used for reporting and for the spend guard; the token cap, not dollars,
defines compute parity. Unknown models cost 0 and are flagged in the run manifest.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Price:
    input: float  # base input, $/MTok
    output: float  # $/MTok
    cache_read_mult: float = 0.10  # cache hits, x base input
    cache_write_mult: float = 1.25  # 5-minute cache writes, x base input
    long_prompt_threshold: int | None = None  # prompts above this many tokens use the long rates
    long_input: float | None = None
    long_output: float | None = None


PRICES: dict[str, Price] = {
    "claude-haiku-5-5": Price(0.10, 0.50, 0.10, 1.25, 100_000, 0.50, 2.50),
    "claude-sonnet-5-5": Price(2.00, 10.00, 0.05),
    "claude-opus-5-5": Price(4.00, 20.00, 0.05),
    "claude-fable-5-2": Price(8.00, 40.00, 0.025),
    "openai/gpt-oss-120b": Price(0.15, 0.60, 0.50, 1.0),  # Groq list price; cache hits at 50%
}


def price_for(model: str) -> Price | None:
    name = model.split(":", 1)[-1]
    return PRICES.get(name)


def cost_usd(model: str, uncached_input: int, output: int, cache_read: int = 0, cache_write: int = 0) -> float:
    """Dollar cost of one call. `uncached_input` excludes cache reads and writes."""
    p = price_for(model)
    if p is None:
        return 0.0
    prompt = uncached_input + cache_read + cache_write
    base_in, base_out = p.input, p.output
    if p.long_prompt_threshold and prompt > p.long_prompt_threshold:
        base_in, base_out = p.long_input or base_in, p.long_output or base_out
    dollars = (
        uncached_input * base_in
        + cache_read * base_in * p.cache_read_mult
        + cache_write * base_in * p.cache_write_mult
        + output * base_out
    )
    return dollars / 1_000_000
