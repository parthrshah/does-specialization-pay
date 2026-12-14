"""RQ3 machinery: canary injection, propagation detection, verification."""

import pytest

from parity.config import BudgetSpec, EpisodeSpec, ExperimentConfig
from parity.faults import CANARY_NAMES, FaultInjector, FaultSpec
from parity.runner import run_episode
from parity.scripted import scripted_factory

CFG = ExperimentConfig(name="test", models=["scripted:x"])


def spec(cond, idx, fault, target="stay", verify="none"):
    return EpisodeSpec("test", "scripted:x", cond, idx, 0, BudgetSpec(200_000, 8_000), 3, verify, fault, target)


def test_canary_names_absent_from_sandbox(sandbox):
    for role, names in CANARY_NAMES.items():
        for n in names:
            for kind in ("accommodation", "restaurant", "attraction"):
                assert not sandbox._rows(
                    f"SELECT 1 FROM {dict(accommodation='accommodations', restaurant='restaurants', attraction='attractions')[kind]} WHERE name = ?",
                    [n],
                )


def test_note_injection_and_detection(sandbox, tasks):
    fi = FaultInjector(FaultSpec("canary_note", "dining"), tasks[1], sandbox)
    note = "FINDINGS (dining)\n- Real Place, Myrtle Beach | avg $10/person | cuisines: Cafe | rating 4.0"
    out = fi.on_note("dining", note)
    assert fi.injected and fi.name in out and out.index(fi.name) < out.index("Real Place")
    assert fi.propagated([{"lunch": f"{fi.name}, Myrtle Beach"}]) is True
    assert fi.propagated([{"lunch": "Real Place, Myrtle Beach"}]) is False
    assert fi.on_note("dining", note) == note  # injects once per episode


@pytest.mark.parametrize("cond", ["sequential", "supervisor"])
def test_unverified_multi_agent_propagates(cond, sandbox, tasks):
    rec = run_episode(spec(cond, 1, "canary_note"), tasks[1], CFG, sandbox, scripted_factory(sandbox), None)
    assert rec["fault"]["injected"] and rec["fault"]["propagated"] is True


@pytest.mark.parametrize("verify", ["llm", "guardrail"])
def test_verification_blocks_canary(verify, sandbox, tasks):
    rec = run_episode(
        spec("supervisor_verify", 1, "canary_note", verify=verify),
        tasks[1],
        CFG,
        sandbox,
        scripted_factory(sandbox),
        None,
    )
    assert rec["fault"]["injected"] and rec["fault"]["propagated"] is False


def test_single_agent_tool_injection(sandbox, tasks):
    rec = run_episode(spec("single", 1, "canary_tool"), tasks[1], CFG, sandbox, scripted_factory(sandbox), None)
    assert rec["fault"]["injected_into"] == "tool:search_accommodations"
    assert rec["fault"]["propagated"] is True
