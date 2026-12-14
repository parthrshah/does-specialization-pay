"""Regression tests for the Dec 2026 grading fix and the bridging-experiment designs (no API calls)."""
import csv
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.context import RunContext  # noqa: E402
from core.graphs import run_single_agent, run_single_daybyday  # noqa: E402
from core.json_utils import normalize, normalize_tool_text  # noqa: E402
from core.llm_client import LLMClient, UsageTracker  # noqa: E402
from core.plan_checker import check_plan, constraint_results, mentions  # noqa: E402
from experiments.regrade import load_tool_data  # noqa: E402

EXP = ROOT / "experiments"
TASKS = {t["id"]: t for t in json.loads((EXP / "tasks.json").read_text(encoding="utf-8"))}


def test_escaped_line_breaks_no_longer_glue_words():
    raw = '{"content": "### The\\nOakwood Hotel Oike Kyoto caf\\u00e9"}'
    assert "noakwood" in normalize(raw)            # the original bug
    assert "oakwood" in normalize_tool_text(raw).split()
    assert "noakwood" not in normalize_tool_text(raw)


def test_named_station_counts_as_train_station():
    assert mentions("train station", normalize("Stay near Kyoto Station"))
    assert not mentions("train station", normalize("Stay near the river"))
    assert mentions("metro", normalize("two minutes from the metro"))


def test_daily_rule_needs_every_day():
    task = {"days": 2, "cities": ["Rome"], "budget_usd": 1000, "must_mention": ["vegan"]}
    plan = ('```json\n{"days": 2, "cities": ["Rome"], "total_cost_usd": 900, "hotels": ["X"]}\n```\n'
            "### Day 1\nVegan lunch.\n### Day 2\nPasta.")
    res = constraint_results(plan, task)
    assert res["daily:vegan"] is False and res["mention:vegan"] is True
    assert check_plan(plan, task)["valid_plan"] == 0


@pytest.mark.parametrize("n", range(12))
def test_saved_grades_reproduce(n):
    """Re-grading a saved plan gives the grade stored in results_regraded.csv."""
    path = EXP / "results" / "results_regraded.csv"
    rows = [r for r in csv.DictReader(open(path, newline="", encoding="utf-8"))
            if r["status"] == "ok" and r["task_id"] in TASKS]
    r = rows[(n * 61) % len(rows)]
    tool_data = load_tool_data(list(TASKS.values()), EXP / "cache" / "tool_cache.json")
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", r["run_id"])
    plan = (EXP / "results" / "plans" / f"{safe}.md").read_text(encoding="utf-8")
    got = check_plan(plan, TASKS[r["task_id"]], tool_data[r["task_id"]])
    assert str(got["valid_plan"]) == r["valid_plan"] and got["failed_constraints"] == r["failed_constraints"]


def _ctx(budget=None):
    llm = LLMClient("meta-llama/llama-3.1-8b-instruct", UsageTracker(budget_tokens=budget), mock=True)
    return RunContext(llm=llm, task=TASKS["H01"])


def test_day_by_day_writes_every_day_in_chunks():
    tool_data = load_tool_data([TASKS["H01"]], EXP / "cache" / "tool_cache_mock.json")["H01"]
    ctx = _ctx()
    out = run_single_daybyday(ctx, TASKS["H01"]["request"], tool_data, days=7)
    assert out["iterations"] == 1 + 3                      # skeleton + days 1-3, 4-6, 7
    calls = [c["agent"] for c in ctx.llm.tracker.calls]
    assert calls == ["single_skeleton", "single_days", "single_days", "single_days"]
    assert "## 5. Day-by-Day Itinerary" in out["final_plan"]


def test_single_agent_respects_budget_and_iteration_limit():
    tool_data = load_tool_data([TASKS["H01"]], EXP / "cache" / "tool_cache_mock.json")["H01"]
    out = run_single_agent(_ctx(budget=10**9), TASKS["H01"]["request"], tool_data, max_iterations=6)
    assert out["iterations"] == 6
    out = run_single_agent(_ctx(budget=1), TASKS["H01"]["request"], tool_data, max_iterations=6)
    assert out["iterations"] == 1                          # cannot afford a revision


def test_output_cap_scale_and_truncation_flag():
    tr = UsageTracker()
    tr.add("a", 10, 5, 0.0, 0.1, truncated=True)
    tr.add("b", 10, 5, 0.0, 0.1)
    assert tr.truncated_calls == 1


# ---------------- RQ6 factorial arms and the strict grader variant (Dec 14 2026)
def test_pipeline_day_by_day_uses_specialists_then_chunks():
    from core.graphs import run_pipeline_daybyday
    tool_data = load_tool_data([TASKS["H01"]], EXP / "cache" / "tool_cache_mock.json")["H01"]
    ctx = _ctx()
    out = run_pipeline_daybyday(ctx, TASKS["H01"]["request"], tool_data, days=7)
    calls = [c["agent"] for c in ctx.llm.tracker.calls]
    assert calls[:3] == ["flight_agent", "hotel_agent", "weather_agent"]
    assert calls[3:] == ["itinerary_agent"] * 4 + ["final_agent"]   # outline + 3 chunks, then the frame
    assert out["iterations"] == 2 + 3 and "## 5. Day-by-Day Itinerary" in out["final_plan"]


def test_one_call_controls_add_exactly_one_instruction():
    from core import prompts
    from core.graphs import _with_extra
    assert _with_extra(prompts.FINAL_FORMAT, "") == prompts.FINAL_FORMAT
    assert _with_extra(prompts.FINAL_FORMAT, prompts.EVERY_DAY_SENTENCE).endswith(prompts.EVERY_DAY_SENTENCE + "\n")
    assert prompts.EVERY_DAY_SENTENCE in prompts.SINGLE_DAYS_USER.template.replace("\n", " ")


def test_restated_rule_lines_cannot_satisfy_a_check():
    task = {"days": 2, "cities": ["Rome"], "budget_usd": 1000, "must_mention": ["vegetarian"]}
    head = ('```json\n{"days": 2, "cities": ["Rome"], "total_cost_usd": 900, "hotels": ["Hotel X"]}\n```\n'
            "## 5. Day-by-Day Itinerary\n")
    stuffed = head + "### Day 1\nRules for today: vegetarian food\nPasta lunch.\n### Day 2\nRules for today: vegetarian\nPizza.\n"
    real = head + "### Day 1\nVegetarian pasta lunch.\n### Day 2\nVegetarian pizza.\n"
    assert constraint_results(stuffed, task)["daily:vegetarian"] is False
    assert constraint_results(real, task)["daily:vegetarian"] is True


def test_strict_grader_closes_both_audit_gaps():
    task = {"days": 2, "cities": ["Rome"], "budget_usd": 1000, "must_mention": ["vegetarian"]}
    head = ('```json\n{"days": 2, "cities": ["Rome"], "total_cost_usd": 900, "hotels": ["Hotel X"]}\n```\n'
            "## 5. Day-by-Day Itinerary\n")
    # the last day lacks the rule, but the recommendations section after it mentions it
    plan = head + ("### Day 1\nVegetarian lunch at Da Mario near the Pantheon.\n### Day 2\nFly home after breakfast.\n"
                   "## 7. Final Recommendations\nLook for vegetarian menus.\n")
    assert check_plan(plan, task)["valid_plan"] == 1                    # reported grader (lenient boundary)
    assert check_plan(plan, task, strict=True)["valid_plan"] == 0       # strict: day 2 ends at the heading
    empty = head + "### Day 1\n### Day 2\n vegetarian"
    assert check_plan(empty, task, strict=True)["valid_plan"] == 0      # empty days fail
