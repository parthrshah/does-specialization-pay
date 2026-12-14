import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)
HARD = ("Plan a 7-day trip from Boston to Lisbon, Porto and Madrid, June 1-7 2027, under $3,000. Hotels near a "
        "metro station, travel between cities by train, and vegetarian food every day.")


def test_health_and_meta():
    assert client.get("/healthz").json() == {"status": "ok"}
    meta = client.get("/api/meta").json()
    assert meta["mock"] is True and len(meta["offline_cities"]) == 21
    assert {m["key"] for m in meta["models"]} == {"haiku", "llama70b", "llama8b"}


def test_index_served():
    r = client.get("/")
    assert r.status_code == 200 and "TripMate Router" in r.text


def test_parse_endpoint_returns_checks_and_decision():
    r = client.post("/api/parse", json={"request": HARD, "model": "llama70b"}).json()
    assert r["ok"] and r["spec"]["tier"] == "hard" and len(r["spec"]["rules"]) == 3
    assert r["decision"]["design"] in {"single", "single_dbd", "pipeline", "pipeline_dbd", "hub"}


@pytest.mark.parametrize("design", ["auto", "single", "single_dbd", "pipeline", "pipeline_dbd", "hub"])
def test_plan_every_design_end_to_end(design):
    r = client.post("/api/plan", json={"request": HARD, "model": "llama70b", "design": design})
    assert r.status_code == 200, r.text
    res = r.json()["result"]
    assert res["plan_markdown"] and res["checks"] and res["compute"]["llm_calls"] >= 1
    names = {c["name"] for c in res["checks"]}
    assert {"days", "cities", "budget", "hotel", "daily:vegetarian", "days_have_content"} <= names  # strict checks
    assert len(res["verification"]) >= 1           # checkpoints ran (verify defaults to on)
    if design in ("single", "hub", "single_dbd"):
        assert res["compute"]["budget_tokens"] > 0   # equal-compute cap applied


def test_compare_two_designs():
    r = client.post("/api/compare", json={"request": HARD, "model": "haiku", "designs": ["single", "pipeline"]})
    assert r.status_code == 200, r.text
    assert set(r.json()["results"]) == {"single", "pipeline"}


def test_bad_requests_are_explained():
    assert client.post("/api/plan", json={"request": "a weekend in Paris please", "model": "haiku"}).status_code == 422
    unknown_city = "Plan a 3-day trip from Boston to Reykjavik under $1,500."
    r = client.post("/api/plan", json={"request": unknown_city, "model": "haiku"})
    assert r.status_code == 422 and "Offline mode covers" in r.json()["detail"]
    assert client.post("/api/plan", json={"request": HARD, "model": "gpt"}).status_code == 400
    assert client.post("/api/plan", json={"request": HARD, "design": "swarm"}).status_code == 400


def test_api_key_required_when_configured(monkeypatch):
    monkeypatch.setenv("TRIPMATE_API_KEYS", "k1,k2")
    assert client.post("/api/plan", json={"request": HARD}).status_code == 401
    assert client.post("/api/plan", json={"request": HARD}, headers={"X-API-Key": "k2"}).status_code == 200


def test_replay_catalog_and_detail():
    cat = client.get("/api/replay").json()
    assert len(cat) >= 15 and "llama70b" in cat["H05"]["models"]
    run = cat["H05"]["models"]["llama70b"][0]
    d = client.get(f"/api/replay/{run['run_id']}").json()
    assert d["task_id"] == "H05" and d["plan_markdown"] and "compute" in d
    assert client.get("/api/replay/nope").status_code == 404


def test_replay_shows_fault_injection_runs():
    cat = client.get("/api/replay").json()
    runs = [r for r in cat["M04"]["models"]["llama8b"] if r["fault"]]
    assert runs and any(r["leaked"] for r in runs) and any(not r["leaked"] for r in runs)
    leak = next(r for r in runs if r["leaked"])
    d = client.get(f"/api/replay/{leak['run_id']}").json()
    assert d["fault"]["reached_final"] and not d["fault"]["checks_on"] and d["fault"]["canary"]
    assert d["checks"] and isinstance(d["strict_valid"], bool)
    blocked = client.get(f"/api/replay/{next(r for r in runs if not r['leaked'])['run_id']}").json()
    assert blocked["fault"]["checks_on"] and blocked["fault"]["caught_at"]


def test_replay_includes_long_trip_factorial_runs():
    cat = client.get("/api/replay").json()
    designs = {r["design"] for r in cat["L01"]["models"]["haiku"]}
    assert {"single", "single_dbd", "pipeline", "pipeline_dbd", "single_emph", "single_restate"} <= designs
