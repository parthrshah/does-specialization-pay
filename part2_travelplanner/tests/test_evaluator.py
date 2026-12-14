"""The scorer must agree with the benchmark: human gold plans pass, broken plans fail."""

import copy

import pytest

from parity.data import load_gold_plans, load_tasks
from parity.evaluation import plan_scores, run_official_checks, split_metrics
from tests.conftest import DATA


@pytest.fixture(scope="module")
def gold_scores():
    tasks = {t.idx: t for t in load_tasks("train", DATA)}
    gold = load_gold_plans(DATA)
    broken = copy.deepcopy(gold[1])
    day = next(d for d in broken if d["lunch"] != "-")
    day["lunch"] = "Totally Invented Diner, " + day["lunch"].rsplit(", ", 1)[-1]
    items = [{"key": f"g{i}", "task_idx": i, "plan": p} for i, p in gold.items()]
    items.append({"key": "broken", "task_idx": 1, "plan": broken})
    checks = run_official_checks(items, "train", DATA)
    rows = {i: plan_scores(tasks[i], checks[f"g{i}"], gold[i]) for i in gold}
    return rows, plan_scores(tasks[1], checks["broken"], broken)


def test_gold_plans_pass(gold_scores):
    rows, _ = gold_scores
    m = split_metrics(list(rows.values()))
    assert m["Delivery Rate"] == 1.0
    assert m["Final Pass Rate"] >= 44 / 45  # gold #42 has an upstream city-label error


def test_hallucinated_restaurant_fails_within_sandbox(gold_scores):
    _, broken = gold_scores
    assert broken["constraints"]["Within Sandbox"] is False and not broken["final_pass"]


def test_micro_denominator_matches_official():
    tasks = load_tasks("validation", DATA)
    assert sum(t.n_hard_constraints for t in tasks) == 420  # eval.py hard-micro denominator


@pytest.mark.slow
def test_parallel_workers_match_single_worker():
    from parity.data import load_gold_plans, load_tasks
    from parity.evaluation import run_official_checks

    gold = load_gold_plans(DATA)
    items = [{"key": f"g{i}", "task_idx": i, "plan": p} for i, p in sorted(gold.items())][:12]
    one = run_official_checks(items, "train", DATA, workers=1)
    two = run_official_checks(items, "train", DATA, workers=2)
    assert one.keys() == two.keys() and all(one[k] == two[k] for k in one)
    assert load_tasks("train", DATA)


@pytest.mark.slow
def test_check_cache_resumes_without_rechecking(tmp_path):
    from parity.data import load_gold_plans
    from parity.evaluation import run_official_checks

    gold = load_gold_plans(DATA)
    items = [{"key": f"g{i}", "task_idx": i, "plan": p} for i, p in sorted(gold.items())][:6]
    cache = tmp_path / "x.checks"
    first = run_official_checks(items[:4], "train", DATA, workers=1, cache_dir=cache)
    (next(cache.glob("*.jsonl"))).open("a").write('{"key": "torn"')  # an interrupted worker's last line
    both = run_official_checks(items, "train", DATA, workers=1, cache_dir=cache)
    assert len(list(cache.glob("*.jsonl"))) == 2  # only the 2 new plans were sent to a worker
    assert both.keys() == {i["key"] for i in items} and all(both[k] == first[k] for k in first)
