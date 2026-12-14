"""Runner safeguards: circuit breaker on repeated failures, preflight check, balanced resumable order."""

import json

import pytest

from parity.config import ExperimentConfig
from parity.runner import run_experiment


class Boom:
    def bind_tools(self, *a, **k):
        return self

    def bind(self, *a, **k):
        return self

    def invoke(self, *a, **k):
        raise RuntimeError("credit balance is too low")


def test_circuit_breaker_stops_a_failing_sweep(tmp_path, sandbox):
    cfg = ExperimentConfig(
        name="cb",
        models=["fake:m"],
        per_cell=1,
        concurrency=1,
        max_consecutive_errors=5,
        output=str(tmp_path / "cb.jsonl"),
    )
    out = run_experiment(cfg, make_model=lambda spec, task: Boom(), sandbox=sandbox, progress=False)
    recs = [json.loads(line) for line in out.read_text().splitlines()]
    assert 5 <= len(recs) <= 7 < 36  # stops shortly after 5 failures in a row instead of failing all 36
    assert all("credit balance" in r["error"] for r in recs)
    man = json.loads(out.with_suffix(".manifest.json").read_text())
    assert man["circuit_breaker"]["open"] and man["skipped_not_started"] >= 29


def test_preflight_fails_fast_without_a_key(tmp_path, sandbox, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    cfg = ExperimentConfig(
        name="pf",
        models=["anthropic:claude-haiku-5-5"],
        per_cell=1,
        temperature=None,
        output=str(tmp_path / "pf.jsonl"),
    )
    with pytest.raises(RuntimeError, match="preflight failed"):
        run_experiment(cfg, sandbox=sandbox, progress=False)
    assert not (tmp_path / "pf.jsonl").exists() or not (tmp_path / "pf.jsonl").read_text()
