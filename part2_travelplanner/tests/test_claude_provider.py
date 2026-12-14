"""Claude adapter: message conversion, thinking-block round trip, usage/cost accounting, request shape.

Offline: responses are real SDK `Message` objects built from dicts, the client is a stub.
A live smoke test runs only with ANTHROPIC_API_KEY and PARITY_LIVE=1.
"""

import os

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

anthropic = pytest.importorskip("anthropic")

from parity.budget import BudgetExhausted, SpendGuard, TokenLedger  # noqa: E402
from parity.llm import LLMGateway, build_chat_model  # noqa: E402
from parity.pricing import cost_usd  # noqa: E402
from parity.providers.anthropic import CONTENT_KEY, ClaudeChatModel, to_ai_message, to_anthropic  # noqa: E402


def make_message(
    content,
    input_tokens=100,
    output_tokens=50,
    cache_read=0,
    cache_write=0,
    thinking=0,
    stop="end_turn",
    model="claude-haiku-5-5",
):
    return anthropic.types.Message.model_validate(
        {
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": content,
            "stop_reason": stop,
            "stop_sequence": None,
            "usage": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cache_read_input_tokens": cache_read,
                "cache_creation_input_tokens": cache_write,
                "output_tokens_details": {"thinking_tokens": thinking},
            },
        }
    )


class StubMessages:
    def __init__(self, replies, count=None):
        self.replies, self.requests, self.count, self.counted = list(replies), [], count, []

    def create(self, **req):
        self.requests.append(req)
        return self.replies.pop(0)

    def count_tokens(self, **req):
        self.counted.append(req)
        if self.count is None:
            raise RuntimeError("counting unavailable")
        return type("Count", (), {"input_tokens": self.count})()


class StubClient:
    def __init__(self, replies, count=None):
        self.messages = StubMessages(replies, count)


def stub_model(replies, count=None, **kw) -> ClaudeChatModel:
    m = ClaudeChatModel(model="claude-haiku-5-5", **kw)
    m._client = StubClient(replies, count)
    return m


def test_conversion_merges_tool_results_and_keeps_thinking_blocks():
    raw = [
        {"type": "thinking", "thinking": "", "signature": "SIG"},
        {"type": "tool_use", "id": "tu_1", "name": "search_flights", "input": {"origin": "A"}},
        {"type": "tool_use", "id": "tu_2", "name": "search_flights", "input": {"origin": "B"}},
    ]
    msgs = [
        SystemMessage(content="sys"),
        HumanMessage(content="plan"),
        AIMessage(
            content="",
            tool_calls=[
                {"name": "search_flights", "args": {"origin": "A"}, "id": "tu_1"},
                {"name": "search_flights", "args": {"origin": "B"}, "id": "tu_2"},
            ],
            additional_kwargs={CONTENT_KEY: raw},
        ),
        ToolMessage(content="r1", tool_call_id="tu_1"),
        ToolMessage(content="r2", tool_call_id="tu_2"),
        HumanMessage(content="now draft"),
    ]
    system, out = to_anthropic(msgs)
    assert system == "sys"
    assert [m["role"] for m in out] == ["user", "assistant", "user"]
    assert out[1]["content"] == raw  # replayed unchanged, signature included
    assert [b["type"] for b in out[2]["content"]] == ["tool_result", "tool_result", "text"]


def test_conversion_without_raw_blocks_and_truncated_thinking():
    _, out = to_anthropic(
        [HumanMessage(content="q"), AIMessage(content="hello", tool_calls=[{"name": "t", "args": {}, "id": "x"}])]
    )
    assert [b["type"] for b in out[1]["content"]] == ["text", "tool_use"]
    cut = AIMessage(
        content="", additional_kwargs={CONTENT_KEY: [{"type": "thinking", "thinking": "", "signature": "S"}]}
    )
    _, out = to_anthropic([HumanMessage(content="q"), cut, HumanMessage(content="again")])
    assert out[1]["content"] == [{"type": "text", "text": "(no output)"}]


def test_usage_cost_and_finish_reason():
    resp = make_message(
        [
            {"type": "thinking", "thinking": "", "signature": "S"},
            {"type": "text", "text": "plan"},
            {"type": "tool_use", "id": "tu", "name": "search_cities", "input": {"state": "Texas"}},
        ],
        input_tokens=40,
        output_tokens=500,
        cache_read=900,
        cache_write=60,
        thinking=300,
        stop="max_tokens",
    )
    ai = to_ai_message(resp, "claude-haiku-5-5")
    assert ai.content == "plan" and ai.tool_calls[0]["args"] == {"state": "Texas"}
    u = ai.usage_metadata
    assert u["input_tokens"] == 1000 and u["output_tokens"] == 500 and u["output_token_details"]["reasoning"] == 300
    assert u["input_token_details"] == {"cache_read": 900, "cache_creation": 60}
    assert ai.response_metadata["finish_reason"] == "length"
    expected = (40 * 0.10 + 900 * 0.10 * 0.10 + 60 * 0.10 * 1.25 + 500 * 0.50) / 1e6
    assert ai.response_metadata["cost_usd"] == pytest.approx(expected)
    assert cost_usd("claude-sonnet-5-5", 1_000_000, 0, cache_read=1_000_000) == pytest.approx(2.0 + 0.1)


def test_request_shape_has_effort_cache_tools_and_no_sampling_params():
    m = stub_model([make_message([{"type": "text", "text": "ok"}])], effort="medium")
    from parity.tools import ToolGateway  # noqa: F401  (tool schema conversion is exercised via a plain function)

    def search_cities(state: str) -> str:
        """Cities in a state."""
        return ""

    ai = (
        m.bind_tools([search_cities])
        .bind(max_tokens=777)
        .invoke([SystemMessage(content="s"), HumanMessage(content="q")])
    )
    req = m._client.messages.requests[0]
    assert ai.content == "ok"
    assert req["max_tokens"] == 777 and req["system"] == "s"
    assert req["tools"][0]["name"] == "search_cities" and "input_schema" in req["tools"][0]
    assert req["extra_body"] == {"output_config": {"effort": "medium"}, "cache_control": {"type": "ephemeral"}}
    assert not {"temperature", "top_p", "top_k"} & set(req)


def test_build_chat_model_validates_claude_settings():
    m = build_chat_model("anthropic:claude-sonnet-5-5", temperature=0.0, model_kwargs={"effort": "low"})
    assert isinstance(m, ClaudeChatModel) and m.effort == "low"
    with pytest.raises(ValueError):
        build_chat_model("anthropic:claude-sonnet-5-5", model_kwargs={"temperature": 0})


def test_gateway_clamps_max_tokens_with_exact_count_and_tracks_spend():
    reply = make_message([{"type": "text", "text": "x"}], input_tokens=900, output_tokens=100)
    m = stub_model([reply], count=1000)
    led = TokenLedger(cap=5000, reserve=1000)
    spend = SpendGuard(limit_usd=1.0)
    gw = LLMGateway(m, led, model_name="anthropic:claude-haiku-5-5", spend=spend)
    msgs = [HumanMessage(content="y" * 2000)]
    gw.call(msgs, role="planner", phase="plan", max_tokens=8000)
    sent = m._client.messages.requests[0]["max_tokens"]
    assert gw.trace[0]["exact_count"] and gw.trace[0]["estimated_prompt"] == 1018  # ceil(1000 x 1.01) + 8
    assert sent == 4000 - 1018 and led.clamped == 1 and led.used == 1000
    counted = m._client.messages.counted[0]
    assert "max_tokens" not in counted and "tools" not in counted and counted["model"] == "claude-haiku-5-5"
    assert spend.spent == pytest.approx(led.cost_usd) and spend.spent > 0
    with pytest.raises(BudgetExhausted):  # 4000 - 1000 used - 1018 < min_tokens 2500
        gw.call(msgs, role="planner", phase="plan", max_tokens=8000, min_tokens=2500)


def test_gateway_falls_back_to_calibrated_estimate_when_counting_fails():
    reply = make_message([{"type": "text", "text": "x"}], input_tokens=900, output_tokens=100)
    m = stub_model([reply], count=None)
    led = TokenLedger(cap=50_000, reserve=0)
    gw = LLMGateway(m, led, model_name="anthropic:claude-haiku-5-5")
    gw.call([HumanMessage(content="y" * 2000)], role="p", phase="p", max_tokens=8000)
    assert "count_error" in gw.trace[0]
    call = gw.trace[1]
    assert not call["exact_count"] and call["estimated_prompt"] > 556  # raw estimate x conservative prior


@pytest.mark.skipif(
    not (os.getenv("ANTHROPIC_API_KEY") and os.getenv("PARITY_LIVE") == "1"),
    reason="live test: set ANTHROPIC_API_KEY and PARITY_LIVE=1",
)
def test_live_tool_round_trip_with_thinking():
    def search_flights(origin: str, destination: str, date: str) -> str:
        """Search flights between two cities on a date (YYYY-MM-DD)."""
        return ""

    m = build_chat_model("anthropic:claude-haiku-5-5", model_kwargs={"effort": "medium"})
    led = TokenLedger(cap=60_000, reserve=0)
    gw = LLMGateway(m, led, model_name="anthropic:claude-haiku-5-5")
    msgs = [
        SystemMessage(content="Use the tool, then answer in one sentence."),
        HumanMessage(content="Find a flight from Boston to Denver on 2022-03-16."),
    ]
    ai = gw.call(msgs, role="t", phase="p", max_tokens=4000, tools=[search_flights])
    assert ai.tool_calls
    msgs += [ai, ToolMessage(content="F123 dep 08:10 arr 11:02 $212", tool_call_id=ai.tool_calls[0]["id"])]
    ai2 = gw.call(msgs, role="t", phase="p", max_tokens=4000, tools=[search_flights])
    assert "F123" in ai2.content or "212" in ai2.content
    assert led.cost_usd > 0 and led.prompt_tokens > 0


def test_backoff_retries_rate_limits_then_succeeds(monkeypatch):
    import httpx

    from parity.providers import anthropic as prov

    monkeypatch.setattr(prov.time, "sleep", lambda s: None)
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            resp = httpx.Response(429, headers={"retry-after": "1"}, request=httpx.Request("POST", "https://api.test"))
            raise anthropic.RateLimitError("concurrency limit", response=resp, body=None)
        return "ok"

    assert prov.with_backoff(flaky) == "ok" and calls["n"] == 3

    def always_bad_request():
        resp = httpx.Response(400, request=httpx.Request("POST", "https://api.test"))
        raise anthropic.BadRequestError("bad", response=resp, body=None)

    with pytest.raises(anthropic.BadRequestError):  # client errors are never retried
        prov.with_backoff(always_bad_request)


def test_interactive_paths_give_up_quickly(monkeypatch):
    import httpx

    from parity.llm import build_chat_model
    from parity.providers import anthropic as prov

    monkeypatch.setattr(prov.time, "sleep", lambda s: None)
    calls = {"n": 0}

    def down():
        calls["n"] += 1
        raise anthropic.APIConnectionError(request=httpx.Request("POST", "https://api.test"))

    with pytest.raises(anthropic.APIConnectionError):
        prov.with_backoff(down, _attempts=2)
    assert calls["n"] == 2  # the sweep default would have tried 10 times

    m = build_chat_model("anthropic:claude-haiku-5-5", model_kwargs={"retry_attempts": 2, "timeout": 30.0})
    assert m.retry_attempts == 2 and m.timeout == 30.0
    assert build_chat_model("anthropic:claude-haiku-5-5").retry_attempts == prov.RETRY_ATTEMPTS
