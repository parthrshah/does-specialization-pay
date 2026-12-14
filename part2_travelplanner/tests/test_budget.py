import pytest
from langchain_core.messages import AIMessage, HumanMessage

from parity.budget import BudgetExhausted, TokenLedger, estimate_tokens
from parity.llm import LLMGateway, ScriptedChatModel


def echo_model(reply="ok"):
    return ScriptedChatModel(policy=lambda msgs, tools: AIMessage(content=reply))


def test_ledger_charges_and_reports():
    led = TokenLedger(cap=1000, reserve=100)
    led.charge(300, 50, phase="gather", role="transport")
    led.charge(200, 20, phase="plan", role="planner")
    s = led.summary()
    assert s["total_tokens"] == 570 and s["calls"] == 2
    assert s["by_role"]["transport"]["prompt"] == 300
    assert led.remaining == 430 and led.overrun == 0


def test_fits_respects_reserve():
    led = TokenLedger(cap=1000, reserve=200)
    led.charge(700, 0, "g", "r")
    assert not led.fits(50, 100)  # 850 > 800 usable
    assert led.fits(50, 100, use_reserve=True)  # 850 <= 1000


def test_gateway_refuses_before_spending():
    led = TokenLedger(cap=500, reserve=100)
    gw = LLMGateway(echo_model(), led)
    msgs = [HumanMessage(content="x" * 2000)]  # ~556 tokens estimated
    with pytest.raises(BudgetExhausted):
        gw.call(msgs, role="single", phase="gather", max_tokens=64)
    assert led.used == 0 and led.refused == 1


def test_gateway_charges_provider_usage():
    led = TokenLedger(cap=100_000, reserve=0)
    gw = LLMGateway(echo_model("hello"), led)
    gw.call([HumanMessage(content="plan a trip")], role="planner", phase="plan", max_tokens=100)
    assert led.calls == 1 and led.prompt_tokens > 0 and led.completion_tokens > 0
    assert led.estimated_calls == 0  # usage came from the model's usage_metadata


def test_estimate_counts_tool_schemas():
    msgs = [HumanMessage(content="hi")]
    assert estimate_tokens(msgs, [{"type": "function", "function": {"name": "x" * 400}}]) > estimate_tokens(msgs)


def test_safety_factor_inflates_prompt_estimate():
    from parity.budget import EST_SAFETY

    led = TokenLedger(cap=1000, reserve=0)
    est = int(900 / EST_SAFETY) + 5  # fits unscaled (est + 0 <= 1000) but not after inflation
    assert est <= 1000 and not led.fits(est, 100)


def _usage_model(reasoning: int, finish: str = "stop"):
    def policy(msgs, tools):
        return AIMessage(content="ok")

    class M(ScriptedChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            res = super()._generate(messages, stop, run_manager, **kwargs)
            ai = res.generations[0].message
            ai.usage_metadata = {
                "input_tokens": 120,
                "output_tokens": 40 + reasoning,
                "total_tokens": 160 + reasoning,
                "output_token_details": {"reasoning": reasoning},
            }
            ai.response_metadata = {"finish_reason": finish}
            return res

    return M(policy=policy)


def test_reasoning_tokens_count_against_the_cap():
    led = TokenLedger(cap=100_000, reserve=0)
    gw = LLMGateway(_usage_model(reasoning=300), led)
    gw.call([HumanMessage(content="plan")], role="planner", phase="plan", max_tokens=1024)
    s = led.summary()
    assert s["completion_tokens"] == 340 and s["reasoning_tokens"] == 300 and s["total_tokens"] == 460
    assert gw.trace[-1]["reasoning_tokens"] == 300 and s["prompt_estimate_ratio"] > 1


def test_truncated_calls_are_counted():
    led = TokenLedger(cap=100_000, reserve=0)
    gw = LLMGateway(_usage_model(reasoning=900, finish="length"), led)
    gw.call([HumanMessage(content="plan")], role="planner", phase="plan", max_tokens=940)
    assert led.summary()["truncated_calls"] == 1 and gw.trace[-1]["finish_reason"] == "length"
