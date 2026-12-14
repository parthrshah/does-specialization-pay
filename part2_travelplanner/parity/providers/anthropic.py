"""Native Claude chat model for the harness (Anthropic Messages API via the official SDK).

Why not a generic wrapper: compute parity needs exact accounting, and current Claude models
have API rules a generic wrapper can get wrong:

* Prompt tokens = uncached input + cache reads + cache writes (the API reports them separately).
* Thinking tokens are billed as output and count toward `max_tokens`; they are reported in
  `usage.output_tokens_details.thinking_tokens` and logged as reasoning tokens.
* Thinking blocks must be sent back unchanged when a tool result follows. The raw content
  blocks of every reply are kept in `additional_kwargs["anthropic_content"]` and replayed.
* Claude 5.5 models reject non-default sampling parameters, so no temperature is ever sent.
* `output_config.effort` fixes how much the model thinks; it is held constant per model.

The agent code only sees an `AIMessage` with plain-text `content` and `tool_calls`, exactly
as with any other provider.
"""

from __future__ import annotations

import os
import random
import threading
import time
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import PrivateAttr

from ..pricing import cost_usd

CONTENT_KEY = "anthropic_content"
LENGTH_STOPS = {"max_tokens", "model_context_window_exceeded"}
# Organisation-wide concurrency limits are shared by every model, so in-flight API calls are capped
# per process (set PARITY_MAX_INFLIGHT to tune). Retries on 429/529 use jittered exponential backoff
# that honours `retry-after`, on top of the SDK's own short retries.
_INFLIGHT = threading.BoundedSemaphore(int(os.environ.get("PARITY_MAX_INFLIGHT", "16")))
RETRY_ATTEMPTS = 10
RETRY_CAP_S = 60.0


def _retry_after(err: Exception) -> float | None:
    resp = getattr(err, "response", None)
    try:
        value = resp.headers.get("retry-after") if resp is not None else None
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def with_backoff(fn, *args, _attempts: int = RETRY_ATTEMPTS, **kwargs):
    """Call `fn` under the in-flight cap, retrying rate-limit, overload and connection errors.

    Batch sweeps use the patient default; interactive paths (the API's parser) pass fewer attempts.
    """
    import anthropic

    retryable = (
        anthropic.RateLimitError,
        anthropic.InternalServerError,
        anthropic.APIConnectionError,
        anthropic.APITimeoutError,
    )
    _attempts = max(1, _attempts)
    for attempt in range(1, _attempts + 1):
        try:
            with _INFLIGHT:
                return fn(*args, **kwargs)
        except retryable as err:
            if attempt == _attempts:
                raise
            hinted = _retry_after(err)
            delay = min(RETRY_CAP_S, hinted if hinted is not None else 2.0 * 2 ** (attempt - 1))
            time.sleep(delay * random.uniform(0.8, 1.25))
    raise RuntimeError("unreachable")


def tool_schema(tool: Any) -> dict:
    """LangChain tool / function / dict -> Anthropic tool definition."""
    if isinstance(tool, dict) and "input_schema" in tool:
        return tool
    fn = convert_to_openai_tool(tool)["function"]
    return {
        "name": fn["name"],
        "description": fn.get("description", ""),
        "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
    }


def _text_block(text: str) -> dict:
    return {"type": "text", "text": text}


def _assistant_blocks(m: AIMessage) -> list[dict]:
    raw = (m.additional_kwargs or {}).get(CONTENT_KEY)
    if raw:
        blocks = [dict(b) for b in raw]
        has_output = any(
            b.get("type") in ("text", "tool_use") and (b.get("type") != "text" or b.get("text")) for b in blocks
        )
        if has_output:
            # empty text blocks are rejected by the API; thinking/tool_use blocks pass through unchanged
            return [b for b in blocks if not (b.get("type") == "text" and not b.get("text"))]
        # a reply cut off inside its thinking has nothing to continue from: send a placeholder instead
        return [_text_block("(no output)")]
    blocks: list[dict] = []
    text = (
        m.content
        if isinstance(m.content, str)
        else "".join(p.get("text", "") for p in m.content if isinstance(p, dict) and p.get("type") == "text")
    )
    if text.strip():
        blocks.append(_text_block(text))
    for tc in m.tool_calls or []:
        blocks.append({"type": "tool_use", "id": tc["id"], "name": tc["name"], "input": tc.get("args") or {}})
    return blocks or [_text_block("(no output)")]


def to_anthropic(messages: list[BaseMessage]) -> tuple[str, list[dict]]:
    """LangChain messages -> (system, messages). Consecutive same-role turns are merged and
    tool results are placed first in a user turn, as the API requires."""
    system_parts: list[str] = []
    out: list[dict] = []

    def push(role: str, blocks: list[dict]) -> None:
        if out and out[-1]["role"] == role:
            merged = out[-1]["content"] + blocks
            if role == "user":
                merged = [b for b in merged if b.get("type") == "tool_result"] + [
                    b for b in merged if b.get("type") != "tool_result"
                ]
            out[-1]["content"] = merged
        else:
            out.append({"role": role, "content": list(blocks)})

    for m in messages:
        if isinstance(m, SystemMessage):
            system_parts.append(m.content if isinstance(m.content, str) else str(m.content))
        elif isinstance(m, ToolMessage):
            push(
                "user", [{"type": "tool_result", "tool_use_id": m.tool_call_id, "content": str(m.content) or "(empty)"}]
            )
        elif isinstance(m, AIMessage):
            push("assistant", _assistant_blocks(m))
        elif isinstance(m, HumanMessage):
            text = m.content if isinstance(m.content, str) else str(m.content)
            push("user", [_text_block(text or "(empty)")])
        else:
            raise TypeError(f"unsupported message type {type(m).__name__}")
    if not out or out[0]["role"] != "user":
        out.insert(0, {"role": "user", "content": [_text_block("(start)")]})
    return "\n\n".join(p for p in system_parts if p), out


def to_ai_message(resp: Any, model: str) -> AIMessage:
    """SDK `Message` -> AIMessage with exact usage, cost and the raw blocks for round trips."""
    blocks = [b.model_dump(exclude_none=True) for b in resp.content]
    text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
    tool_calls = [
        {"name": b["name"], "args": b.get("input") or {}, "id": b["id"], "type": "tool_call"}
        for b in blocks
        if b.get("type") == "tool_use"
    ]
    u = resp.usage
    uncached = int(u.input_tokens or 0)
    cache_read = int(getattr(u, "cache_read_input_tokens", 0) or 0)
    cache_write = int(getattr(u, "cache_creation_input_tokens", 0) or 0)
    output = int(u.output_tokens or 0)
    details = getattr(u, "output_tokens_details", None)
    thinking = int(getattr(details, "thinking_tokens", 0) or 0) if details is not None else 0
    prompt = uncached + cache_read + cache_write
    stop = resp.stop_reason
    return AIMessage(
        content=text,
        tool_calls=tool_calls,
        additional_kwargs={CONTENT_KEY: blocks},
        usage_metadata={
            "input_tokens": prompt,
            "output_tokens": output,
            "total_tokens": prompt + output,
            "input_token_details": {"cache_read": cache_read, "cache_creation": cache_write},
            "output_token_details": {"reasoning": thinking},
        },
        response_metadata={
            "model": getattr(resp, "model", model),
            "stop_reason": stop,
            "finish_reason": "length" if stop in LENGTH_STOPS else stop,
            "cost_usd": cost_usd(model, uncached, output, cache_read, cache_write),
            "request_id": getattr(resp, "_request_id", None),
        },
    )


class ClaudeChatModel(BaseChatModel):
    """Claude via the official SDK. `effort` and `thinking` are fixed for every call."""

    model: str
    effort: str | None = "medium"
    thinking: dict | None = None  # None = model default (adaptive thinking on Claude 5.x)
    prompt_cache: bool = True  # automatic prompt caching: cheaper, same token counts
    max_retries: int = 2  # SDK-level quick retries; `with_backoff` handles the long ones
    timeout: float = 300.0
    retry_attempts: int = RETRY_ATTEMPTS  # long backoff loop around each call (see with_backoff)
    _client: Any = PrivateAttr(default=None)

    @property
    def _llm_type(self) -> str:
        return "claude"

    @property
    def client(self):
        if self._client is None:
            import anthropic  # imported lazily so the harness runs without the SDK installed

            self._client = anthropic.Anthropic(max_retries=self.max_retries, timeout=self.timeout)
        return self._client

    def bind_tools(self, tools, **kwargs):
        return self.bind(tools=[tool_schema(t) for t in tools], **kwargs)

    def request(self, messages: list[BaseMessage], max_tokens: int, tools: list[dict] | None = None) -> dict:
        system, msgs = to_anthropic(messages)
        req: dict[str, Any] = {"model": self.model, "max_tokens": int(max_tokens), "messages": msgs}
        if system:
            req["system"] = system
        if tools:
            req["tools"] = tools
        if self.thinking:
            req["thinking"] = self.thinking
        extra: dict[str, Any] = {}
        if self.effort:
            extra["output_config"] = {"effort": self.effort}
        if self.prompt_cache:
            extra["cache_control"] = {"type": "ephemeral"}
        if extra:
            req["extra_body"] = extra
        return req

    def count_prompt_tokens(self, messages: list[BaseMessage], tools: list | None = None) -> int:
        """Exact prompt size from the free token-counting endpoint (same tokenizer, tools and settings)."""
        req = self.request(messages, 1, [tool_schema(t) for t in tools] if tools else None)
        req.pop("max_tokens", None)
        return int(with_backoff(self.client.messages.count_tokens, _attempts=self.retry_attempts, **req).input_tokens)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        req = self.request(messages, kwargs.get("max_tokens") or 4096, kwargs.get("tools"))
        t0 = time.time()
        resp = with_backoff(self.client.messages.create, _attempts=self.retry_attempts, **req)
        ai = to_ai_message(resp, self.model)
        ai.response_metadata["latency_s"] = round(time.time() - t0, 3)
        return ChatResult(generations=[ChatGeneration(message=ai)])
