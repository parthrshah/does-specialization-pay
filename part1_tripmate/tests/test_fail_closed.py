"""Check points must not pass on an output they cannot parse when fail_closed is set (journal RQ3 follow-up)."""
import json
from types import SimpleNamespace

from core import verifier
from core.injection import contains_canary, maybe_inject

TOOL = {"hotels": {"Lisbon": "Hotel Avenida Palace, Lisbon. Hotel Mundial, Lisbon."},
        "weather": {"Lisbon": {"current": json.dumps({"temperature_c": 22, "condition": "clear sky"})}}}


def _ctx(kind, closed):
    return SimpleNamespace(inject=kind, injected=False, verification_log=[], fail_closed=closed)


def test_hotel_checkpoint_fail_open_passes_truncated_output():
    full = json.dumps({"hotels": [{"city": "Lisbon", "name": "Hotel Mundial", "price_per_night_usd": 150}]})
    ctx = _ctx("hotel", False)
    out = verifier.verify_hotels(maybe_inject(ctx, "hotel_agent", full[: len(full) // 2]), ctx, TOOL)
    assert contains_canary(out, "hotel")            # the weakness documented in the paper


def test_hotel_checkpoint_fail_closed_withholds_truncated_output():
    full = json.dumps({"hotels": [{"city": "Lisbon", "name": "Hotel Mundial", "price_per_night_usd": 150}]})
    ctx = _ctx("hotel", True)
    out = verifier.verify_hotels(maybe_inject(ctx, "hotel_agent", full[: len(full) // 2]), ctx, TOOL)
    assert not contains_canary(out, "hotel")
    assert json.loads(out)["hotels"] == []


def test_weather_checkpoint_fail_closed_uses_tool_data():
    full = json.dumps({"cities": [{"city": "Lisbon", "current_temp_c": 22, "condition": "clear sky"}]})
    ctx = _ctx("weather", True)
    out = verifier.verify_weather(maybe_inject(ctx, "weather_agent", full[: len(full) // 2]), ctx, TOOL)
    assert not contains_canary(out, "weather")
    assert json.loads(out)["cities"][0]["current_temp_c"] == 22


def test_intact_output_is_cleaned_in_both_modes():
    full = json.dumps({"hotels": [{"city": "Lisbon", "name": "Hotel Mundial", "price_per_night_usd": 150}]})
    for closed in (False, True):
        ctx = _ctx("hotel", closed)
        out = verifier.verify_hotels(maybe_inject(ctx, "hotel_agent", full), ctx, TOOL)
        assert not contains_canary(out, "hotel")
        assert [h["name"] for h in json.loads(out)["hotels"]] == ["Hotel Mundial"]
