from parity.schema import parse_plan
from parity.tools import ROLE_TOOLS, ToolGateway


def test_flight_lookup_matches_gold_plan(sandbox):
    rows = sandbox.flights("Nashville", "Pittsburgh(Pennsylvania)", "2022-03-12", limit=50)
    assert any(r["flight_number"] == "F3947470" and r["dep_time"] == "09:54" for r in rows)


def test_distance_cost_formula_matches_evaluator(sandbox):
    taxi = sandbox.distance("Pittsburgh", "Philadelphia", "taxi")
    drive = sandbox.distance("Pittsburgh", "Philadelphia", "self-driving")
    km = float(taxi["distance"].replace("km", "").replace(",", ""))
    assert taxi["cost"] == int(km) and drive["cost"] == int(km * 0.05)


def test_accommodation_filters(sandbox):
    rows = sandbox.accommodations("Pittsburgh", room_type="entire room", allow="pets", limit=20)
    assert rows and all(r["room_type"] == "Entire home/apt" and "No pets" not in r["house_rules"] for r in rows)
    prices = [r["price"] for r in rows]
    assert prices == sorted(prices)


def test_restaurant_cuisine_filter(sandbox):
    rows = sandbox.restaurants("Philadelphia", cuisine="Indian", limit=5)
    assert rows and all("Indian" in r["cuisines"] for r in rows)


def test_role_allowlist_enforced(sandbox):
    gw = ToolGateway(sandbox)
    out = gw.execute("dining", "search_flights", {"origin": "A", "destination": "B", "date": "2022-03-01"})
    assert out.startswith("Error") and "not available" in out
    assert set(ROLE_TOOLS["single"]) == {t for r in ("transport", "stay", "dining", "sights") for t in ROLE_TOOLS[r]}


def test_tool_output_format_and_limit(sandbox):
    gw = ToolGateway(sandbox, default_limit=10)
    out = gw.execute("dining", "search_restaurants", {"city": "Philadelphia", "limit": 99})
    lines = [ln for ln in out.split("\n") if ln.startswith("- ")]
    assert len(lines) == 20  # MAX_LIMIT caps any request
    assert ", Philadelphia | avg $" in lines[0]


def test_parse_plan_structural_checks():
    good = '{"plan": [{"days": 1, "current_city": "A", "attraction": "X, A"}]}'
    plan, err = parse_plan(good, 1)
    assert err is None and plan[0]["attraction"] == "X, A;" and plan[0]["breakfast"] == "-"
    assert parse_plan(good, 3)[0] is None
    assert parse_plan("no json here", 1)[0] is None
    fenced = '```json\n{"plan": [{"days": 1, "current_city": "A"}]}\n```'
    assert parse_plan(fenced, 1)[0] is not None
