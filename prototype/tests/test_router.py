import json

from app.router import DESIGNS, Router


def make(tmp_path, models):
    p = tmp_path / "policy.json"
    p.write_text(json.dumps({"fallback_rationale": "fallback", "models": models}))
    return Router(p)


def test_router_follows_policy_and_explains(tmp_path):
    r = make(tmp_path, {"m": {"label": "M", "recommended": {"easy": "single", "medium": "pipeline", "hard": "pipeline"},
                              "evidence": {"pipeline": {"hard": {"valid": 0.9, "n": 10, "tokens": 9000}},
                                           "single": {"hard": {"valid": 0.4, "n": 10, "tokens": 9500}}},
                              "reference_tokens": {"hard": 9000}}})
    d = r.choose("m", "hard")
    assert d.design == "pipeline" and d.auto and "90%" in d.rationale and "40%" in d.rationale
    assert [e["design"] for e in d.evidence] == ["pipeline", "single"]
    assert r.reference_tokens("m", "hard") == 9000


def test_manual_override_and_unknown_model(tmp_path):
    r = make(tmp_path, {})
    assert r.choose("m", "hard", "hub").design == "hub"
    d = r.choose("unknown", "medium")
    assert d.design == "single" and d.rationale == "fallback"
    try:
        r.choose("m", "hard", "swarm")
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
    assert set(DESIGNS) == {"single", "single_dbd", "pipeline", "pipeline_dbd", "hub"}


def test_shipped_policy_is_consistent():
    r = Router()
    for key, m in r.policy["models"].items():
        assert set(m["recommended"]) == {"easy", "medium", "hard"}
        assert all(d in DESIGNS for d in m["recommended"].values())
        for tier, design in m["recommended"].items():
            ev = {e["design"]: e for e in r.evidence(key, tier)}
            assert design in ev, (key, tier, design)
