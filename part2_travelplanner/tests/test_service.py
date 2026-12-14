"""Planning API: auth, ownership, validation, limits, routing policy, job lifecycle, evaluator process.

Offline: the scripted stand-in model plays every agent; parsing and checking are faked except in
the evaluator-process test, which runs the real official checks in a persistent worker.
"""

import json
import time

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from parity.evaluation import COMMONSENSE_KEYS, HARD_KEYS
from parity.scripted import scripted_factory
from parity.service.app import create_app
from parity.service.engine import PlanningEngine
from parity.service.parser import Geo, ParseError, RequestParser
from parity.service.policy import Policy, derive_policy, nearest_days
from parity.service.schemas import TripRequest
from parity.service.settings import ServiceSettings

KEY, OTHER = "test-key-1", "test-key-2"


def trip_from_task(t) -> TripRequest:
    lc = t.local_constraint
    return TripRequest(
        org=t.org,
        dest=t.dest,
        days=t.days,
        visiting_city_number=t.visiting_city_number,
        dates=list(t.dates),
        people_number=t.people_number,
        budget=t.budget,
        local_constraint={
            "house_rule": lc.get("house rule"),
            "cuisine": lc.get("cuisine"),
            "room_type": lc.get("room type"),
            "transportation": lc.get("transportation"),
        },
    )


class FakeEvaluator:
    def check(self, query_data, plan):
        return {
            "commonsense": {k: [True, None] for k in COMMONSENSE_KEYS},
            "hard": {k: [True, None] for k in HARD_KEYS},
            "error": None,
        }


@pytest.fixture()
def make_client(sandbox, tasks, tmp_path):
    def build(**overrides):
        settings = ServiceSettings(
            **{
                "data_dir": "data",
                "api_keys": (KEY, OTHER),
                "policy_path": str(tmp_path / "none.json"),
                "default_cap": 200_000,
                "reserve": 8_000,
                **overrides,
            }
        )
        task = tasks[1]
        engine = PlanningEngine(
            settings,
            model_factory=scripted_factory(sandbox),
            parser=lambda q: (trip_from_task(task), {"total_tokens": 0, "cost_usd": 0.0}),
            evaluator=FakeEvaluator(),
            sandbox=sandbox,
        )
        engine.start()
        return TestClient(create_app(settings, engine, start_engine=False)), task

    return build


def wait(client, jid, key=KEY, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        r = client.get(f"/v1/plans/{jid}", headers={"x-api-key": key})
        if r.json()["status"] in ("succeeded", "failed"):
            return r.json()
        time.sleep(0.2)
    raise AssertionError("job did not finish")


def test_health_auth_and_full_plan_lifecycle(make_client):
    client, task = make_client()
    with client:
        assert client.get("/healthz").json()["status"] == "ok"
        assert client.get("/readyz").status_code == 200
        body = {"query": task.query, "strategy": "single"}
        assert client.post("/v1/plans", json=body).status_code == 401
        assert client.post("/v1/plans", json=body, headers={"x-api-key": "nope"}).status_code == 401
        r = client.post("/v1/plans", json=body, headers={"authorization": f"Bearer {KEY}"})
        assert r.status_code == 202 and r.headers["x-request-id"]
        job = wait(client, r.json()["id"])
        assert job["status"] == "succeeded", job["error"]
        res = job["result"]
        assert len(res["plan"]) == task.days and res["checks"]["final_pass"] is True
        assert res["usage"]["total_tokens"] > 0 and res["usage"]["total_tokens"] <= 200_000
        assert job["route"]["strategy"] == "single" and job["route"]["reason"] == "requested by the client"
        # other callers cannot read it
        assert client.get(f"/v1/plans/{job['id']}", headers={"x-api-key": OTHER}).status_code == 404
        metrics = client.get("/metrics").text
        assert "planner_plans_total" in metrics and "planner_ready 1" in metrics


def test_auto_routing_uses_policy_and_structured_input(make_client, tmp_path):
    client, task = make_client()
    with client:
        r = client.post("/v1/route", json={"query": task.query}, headers={"x-api-key": KEY})
        assert r.status_code == 200
        assert r.json()["route"]["strategy"] == "single"  # default policy before results exist
        structured = json.loads(trip_from_task(task).model_dump_json())
        r = client.post(
            "/v1/plans",
            json={"query": task.query, "structured": structured, "strategy": "sequential"},
            headers={"x-api-key": KEY},
        )
        assert wait(client, r.json()["id"])["result"]["strategy"] == "sequential"


def test_validation_and_limits(make_client):
    client, task = make_client(requests_per_minute=3)
    with client:
        h = {"x-api-key": KEY}
        assert client.post("/v1/plans", json={"query": "short"}, headers=h).status_code == 422
        assert client.post("/v1/plans", json={"query": task.query, "strategy": "swarm"}, headers=h).status_code == 422
        big = {"query": "x" * 40_000}
        assert client.post("/v1/plans", json=big, headers=h).status_code == 413
        assert client.post("/v1/plans", json={"query": task.query, "max_tokens": 10}, headers=h).status_code in (
            422,
            429,
        )
        codes = [client.get("/v1/policy", headers=h).status_code for _ in range(4)]
        assert 429 in codes


def test_daily_spend_cap_blocks_new_plans(make_client):
    client, task = make_client(daily_spend_usd=0.0)
    with client:
        r = client.post("/v1/plans", json={"query": task.query}, headers={"x-api-key": KEY})
        assert r.status_code == 429 and "spend" in r.json()["detail"]


def test_settings_refuse_unauthenticated_production():
    with pytest.raises(RuntimeError):
        ServiceSettings(api_keys=()).validate()
    ServiceSettings(api_keys=(), allow_anonymous=True).validate()


def test_parser_validation_against_the_sandbox(tasks):
    geo = Geo.load("data")
    p = RequestParser.__new__(RequestParser)
    p.geo = geo
    t = tasks[1]
    good = trip_from_task(t).model_dump()
    good["org"] = t.org.upper()
    req = p.validate("```json\n" + json.dumps(good) + "\n```")
    assert req.org == t.org and req.tier == t.level
    with pytest.raises(ParseError):
        p.validate(json.dumps({**good, "org": "Atlantis"}))
    with pytest.raises(ParseError):
        p.validate(json.dumps({**good, "dates": good["dates"][:-1]}))
    with pytest.raises(ParseError):
        p.validate("sorry, I can't help with that")


def test_tier_matches_benchmark_labels(tasks):
    for t in tasks.values():
        assert trip_from_task(t).tier == t.level


def test_policy_picks_cheapest_within_tolerance():
    rows = []
    for cond, micro, cost in (("single", 0.90, 0.01), ("supervisor", 0.95, 0.03), ("supervisor_verify", 0.96, 0.05)):
        for i in range(10):
            rows.append(
                {
                    "model": "m",
                    "fault": "none",
                    "error": False,
                    "condition": cond,
                    "level": "hard",
                    "days": 7,
                    "micro": micro,
                    "final_pass": micro > 0.92,
                    "tokens": 1000 * cost,
                    "cost_usd": cost,
                }
            )
    pol = derive_policy(pd.DataFrame(rows), "m", tolerance=0.02)
    assert pol.cells["hard-7"]["strategy"] == "supervisor"  # within 2 points of the best, cheaper than verify
    req = TripRequest(
        org="Austin",
        dest="Texas",
        days=6,
        visiting_city_number=3,
        dates=[f"2022-03-{d:02d}" for d in range(1, 7)],
        people_number=2,
        budget=5000,
        local_constraint={"house_rule": "pets", "room_type": "private room"},
    )
    assert nearest_days(6) == 5 and req.tier == "hard"
    assert pol.decide(req).cell == "hard-5" and pol.decide(req).strategy == "supervisor"  # tier fallback
    assert Policy().decide(req).strategy == "single"


@pytest.mark.slow
def test_persistent_evaluator_process_matches_batch_checks(tasks):
    from parity.data import load_gold_plans
    from parity.service.evaluator import EvaluatorProcess

    gold = load_gold_plans("data")
    train = {t.idx: t for t in __import__("parity.data", fromlist=["load_tasks"]).load_tasks("train", "data")}
    ev = EvaluatorProcess("data")
    try:
        ev.start()
        out = ev.check(train[1].query_data(), gold[1])
        assert out["error"] is None and all(v[0] for v in out["commonsense"].values())
        bad = ev.check(train[1].query_data(), [{"days": 1}])
        assert (
            bad["commonsense"] is None
            or bad["error"] is not None
            or not all(v[0] for v in bad["commonsense"].values() if v[0] is not None)
        )
    finally:
        ev.close()


class FailOnceEvaluator(FakeEvaluator):
    """First plan fails the budget check (with the checker's reason), later plans pass."""

    def __init__(self):
        self.calls = 0

    def check(self, query_data, plan):
        self.calls += 1
        out = super().check(query_data, plan)
        if self.calls == 1:
            out["hard"]["valid_cost"] = [False, "The total cost exceeds the budget"]
        return out


def test_failed_check_triggers_one_repair_pass(sandbox, tasks, tmp_path):
    settings = ServiceSettings(
        data_dir="data", api_keys=(KEY,), policy_path=str(tmp_path / "none.json"), default_cap=200_000, reserve=8_000
    )
    task = tasks[1]
    for repair, expected in ((True, 2), (False, 1)):
        ev = FailOnceEvaluator()
        engine = PlanningEngine(
            settings,
            model_factory=scripted_factory(sandbox),
            parser=lambda q: (trip_from_task(task), {"total_tokens": 0, "cost_usd": 0.0}),
            evaluator=ev,
            sandbox=sandbox,
        )
        engine.start()
        with TestClient(create_app(settings, engine, start_engine=False)) as client:
            r = client.post(
                "/v1/plans",
                json={"query": task.query, "strategy": "sequential", "repair": repair},
                headers={"x-api-key": KEY},
            )
            res = wait(client, r.json()["id"])["result"]
        assert len(res["attempts"]) == expected
        assert res["attempts"][0]["final_pass"] is False
        if repair:
            assert res["repaired"] and res["checks"]["final_pass"] and res["attempts"][1]["strategy"] == "single"
            assert res["usage"]["total_tokens"] == sum(a["tokens"] for a in res["attempts"])
        else:
            assert not res["repaired"] and res["checks"]["final_pass"] is False


def test_policy_set_routes_per_model(tmp_path):
    from parity.service.policy import PolicySet

    f = tmp_path / "policy.json"
    f.write_text(
        json.dumps(
            {
                "models": {
                    "haiku": {"default": "single", "cells": {"hard-7": {"strategy": "single", "reason": "r"}}},
                    "sonnet": {"default": "single", "cells": {"hard-7": {"strategy": "supervisor", "reason": "r"}}},
                }
            }
        )
    )
    ps = PolicySet.load(f)
    req = TripRequest(
        org="Austin",
        dest="Texas",
        days=7,
        visiting_city_number=3,
        dates=[f"2022-03-{d:02d}" for d in range(1, 8)],
        people_number=2,
        budget=5000,
        local_constraint={"house_rule": "pets", "room_type": "private room", "cuisine": ["Chinese"]},
    )
    assert ps.decide(req, "haiku").strategy == "single" and ps.decide(req, "sonnet").strategy == "supervisor"
    assert ps.decide(req, "opus").strategy == "single"  # unknown model: default policy
    assert PolicySet.load(tmp_path / "missing.json").decide(req).strategy == "single"


def test_model_outage_returns_502_not_500(make_client):
    import anthropic
    import httpx

    client, task = make_client()

    def down(_q):
        raise anthropic.APIConnectionError(request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"))

    client.app.state.engine._parser = down
    with client:
        r = client.post("/v1/route", json={"query": task.query}, headers={"x-api-key": KEY})
        assert r.status_code == 502 and "unavailable" in r.json()["detail"]
