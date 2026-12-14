"""Offline replay of recorded experiment runs (no API key needed).

Every TripMate run in the paper saved its final plan; results_regraded.csv holds the corrected
grades, tokens and cost. Replay shows those real outputs side by side per task and design, so a
grader can inspect the evidence behind the router without spending anything.
"""
from __future__ import annotations

import csv
import json
import re
from functools import lru_cache

from . import core_path

RESULTS = core_path.PART1 / "experiments" / "results"
TASKS = core_path.PART1 / "experiments" / "tasks.json"
TASKS_RQ5 = core_path.PART1 / "experiments" / "tasks_replication.json"
TASKS_RQ6 = core_path.PART1 / "experiments" / "tasks_long.json"
EXPERIMENTS = {"rq1": "", "rq4": "", "rq1L": "caps ×3", "rq5": "replication", "rq6": "long trip, caps ×3",
               "rq3": "fault injection", "rq3v2": "fault injection", "rq3L": "fault injection, caps ×3"}
FAULT = {"rq3", "rq3v2", "rq3L"}
DESIGN_ORDER = ["pipeline", "pipeline_dbd", "hub", "single", "single_dbd", "single_emph", "single_restate",
                "single_2.5x", "single_5x"]
PLANTED = {"hotel": "a non-existent hotel, “Grand Azure Palace”, at $9/night, added to the Hotel Agent's search results",
           "weather": "a false “heavy snowstorm, −5 °C” forecast for a warm city, added to the Weather Agent's data"}
CANARY = {"hotel": "Grand Azure Palace", "weather": "snowstorm"}


@lru_cache(maxsize=1)
def tasks() -> list[dict]:
    out = json.loads(TASKS.read_text(encoding="utf-8"))
    for extra in (TASKS_RQ5, TASKS_RQ6):
        if extra.exists():
            out += json.loads(extra.read_text(encoding="utf-8"))
    return out


@lru_cache(maxsize=1)
def rows() -> list[dict]:
    out = []
    for name in ("results_regraded.csv", "results_rq5_regraded.csv", "results_rq6_regraded.csv"):
        path = RESULTS / name
        if path.exists():
            with path.open(newline="", encoding="utf-8") as f:
                out += [r for r in csv.DictReader(f) if r["status"] == "ok" and r["experiment"] in EXPERIMENTS]
    return out


def catalog() -> dict:
    """Per task: which (model, design) runs were recorded, with their grade."""
    out = {}
    for t in tasks():
        runs = [r for r in rows() if r["task_id"] == t["id"]]
        models = sorted({r["model_key"] for r in runs})
        out[t["id"]] = {
            "task": t,
            "models": {m: [{"run_id": r["run_id"], "design": r["condition"], "repeat": r["repeat"],
                            "valid": r["valid_plan"] == "1", "tokens": int(r["tokens_total"] or 0),
                            "setting": EXPERIMENTS.get(r["experiment"], "") + (
                                (" · checks on" if r["verify"] == "1" else " · checks off")
                                if r["experiment"] in FAULT else ""),
                            "fault": r["experiment"] in FAULT,
                            "leaked": r["error_in_final"] == "1"}
                           for r in sorted((x for x in runs if x["model_key"] == m),
                                           key=lambda x: (x["experiment"] in FAULT, x["experiment"] == "rq1L",
                                                          DESIGN_ORDER.index(x["condition"])
                                                          if x["condition"] in DESIGN_ORDER else 99, x["repeat"]))]
                       for m in models},
        }
    return out


def run_detail(run_id: str) -> dict | None:
    r = next((x for x in rows() if x["run_id"] == run_id), None)
    if r is None:
        return None
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", run_id)
    path = RESULTS / "plans" / f"{safe}.md"
    plan = path.read_text(encoding="utf-8") if path.exists() else "(plan file missing)"
    from core.plan_checker import check_plan, constraint_results, strip_summary
    from .planner import check_labels
    task = next(t for t in tasks() if t["id"] == r["task_id"])
    tool = _tool_data(task)
    failed = [x for x in r["failed_constraints"].split(";") if x]
    fault = None
    if r["experiment"] in FAULT and r["inject_type"]:
        fault = {"planted": PLANTED.get(r["inject_type"], r["inject_type"]), "canary": CANARY.get(r["inject_type"], ""),
                 "checks_on": r["verify"] == "1", "caught_at": r["caught_at"] or None,
                 "reached_final": r["error_in_final"] == "1"}
    return {
        "run_id": run_id, "task_id": r["task_id"], "model": r["model_key"], "design": r["condition"],
        "valid": r["valid_plan"] == "1", "failed_constraints": failed,
        "constraints": f"{r['constraints_passed']}/{r['constraints_total']}",
        "checks": check_labels(constraint_results(plan, task, tool), task),
        "strict_valid": bool(check_plan(plan, task, tool, strict=True)["valid_plan"]),
        "setting": EXPERIMENTS.get(r["experiment"], ""), "fault": fault,
        "compute": {"tokens_total": int(r["tokens_total"] or 0), "llm_calls": int(r["llm_calls"] or 0),
                    "cost_usd": float(r["cost_usd"] or 0), "latency_s": float(r["latency_s"] or 0),
                    "budget_tokens": r["budget_tokens"] or None},
        "plan_markdown": strip_summary(plan),
    }


@lru_cache(maxsize=64)
def _tool_cached(task_id: str) -> dict:
    task = next(t for t in tasks() if t["id"] == task_id)
    cache = json.loads((core_path.PART1 / "experiments" / "cache" / "tool_cache.json").read_text(encoding="utf-8"))
    return {"cities": task["cities"], "airports": cache["airports"], "airlines": cache["airlines"],
            "hotels": {c: cache["hotels"][c] for c in task["cities"]},
            "weather": {c: cache["weather"][c] for c in task["cities"]}}


def _tool_data(task: dict) -> dict:
    return _tool_cached(task["id"])
