"""End-to-end plumbing of all four conditions with the scripted stand-in model."""

import pytest

from parity import CONDITIONS
from parity.config import BudgetSpec, EpisodeSpec, ExperimentConfig
from parity.runner import run_episode
from parity.scripted import scripted_factory

CFG = ExperimentConfig(name="test", models=["scripted:x"])


def spec(cond, idx, cap=200_000, reserve=8_000, rounds=3, verify=None, fault="none", target="stay"):
    return EpisodeSpec(
        "test",
        "scripted:x",
        cond,
        idx,
        0,
        BudgetSpec(cap, reserve),
        rounds,
        verify or ("llm" if cond == "supervisor_verify" else "none"),
        fault,
        target,
    )


@pytest.mark.parametrize("cond", CONDITIONS)
@pytest.mark.parametrize("idx", [1, 171])
def test_condition_delivers_plan(cond, idx, sandbox, tasks):
    rec = run_episode(spec(cond, idx), tasks[idx], CFG, sandbox, scripted_factory(sandbox), None)
    assert rec["error"] is None
    assert rec["plan"] and len(rec["plan"]) == tasks[idx].days
    assert rec["ledger"]["overrun"] == 0
    assert rec["snapshots"], "every condition must record anytime snapshots"


def test_review_loop_revises_flawed_draft(sandbox, tasks):
    rec = run_episode(spec("sequential", 1), tasks[1], CFG, sandbox, scripted_factory(sandbox), None)
    rounds = [s["round"] for s in rec["snapshots"]]
    assert rounds[:2] == [0, 1] and rec["stop_reason"] == "final"


def test_supervisor_redispatch_on_need(sandbox, tasks):
    rec = run_episode(spec("supervisor", 1), tasks[1], CFG, sandbox, scripted_factory(sandbox), None)
    assert any(e["event"] == "need" and e["role"] == "stay" for e in rec["events"])
    assert rec["ledger"]["by_role"]["stay"]["calls"] >= 2  # dispatched, then re-dispatched


def test_zero_refine_rounds_means_single_draft(sandbox, tasks):
    rec = run_episode(spec("sequential", 1, rounds=0), tasks[1], CFG, sandbox, scripted_factory(sandbox), None)
    assert [s["round"] for s in rec["snapshots"]] == [0]


@pytest.mark.parametrize("cond", CONDITIONS)
def test_tight_budget_never_overruns(cond, sandbox, tasks):
    rec = run_episode(
        spec(cond, 171, cap=12_000, reserve=5_000), tasks[171], CFG, sandbox, scripted_factory(sandbox), None
    )
    assert rec["error"] is None
    assert rec["ledger"]["total_tokens"] <= 12_000
    assert rec["ledger"]["refused_calls"] >= 1  # the governor had to stop something


def test_equal_tool_step_headroom():
    from parity.agents.core import Settings

    s = Settings()
    assert s.single_steps == 4 * s.specialist_steps
