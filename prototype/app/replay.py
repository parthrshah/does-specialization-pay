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
EXPERIMENTS = {"rq1": "", "rq4": "", "rq1L": "caps ×3", "rq5": "replication"}
DESIGN_ORDER = ["pipeline", "hub", "single", "single_dbd", "single_2.5x", "single_5x"]


@lru_cache(maxsize=1)
def tasks() -> list[dict]:
    out = json.loads(TASKS.read_text(encoding="utf-8"))
    if TASKS_RQ5.exists():
        out += json.loads(TASKS_RQ5.read_text(encoding="utf-8"))
    return out


@lru_cache(maxsize=1)
def rows() -> list[dict]:
    out = []
    for name in ("results_regraded.csv", "results_rq5_regraded.csv"):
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
                            "setting": EXPERIMENTS.get(r["experiment"], "")}
                           for r in sorted((x for x in runs if x["model_key"] == m),
                                           key=lambda x: (x["experiment"] == "rq1L",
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
    from core.plan_checker import strip_summary
    failed = [x for x in r["failed_constraints"].split(";") if x]
    return {
        "run_id": run_id, "task_id": r["task_id"], "model": r["model_key"], "design": r["condition"],
        "valid": r["valid_plan"] == "1", "failed_constraints": failed,
        "constraints": f"{r['constraints_passed']}/{r['constraints_total']}",
        "compute": {"tokens_total": int(r["tokens_total"] or 0), "llm_calls": int(r["llm_calls"] or 0),
                    "cost_usd": float(r["cost_usd"] or 0), "latency_s": float(r["latency_s"] or 0),
                    "budget_tokens": r["budget_tokens"] or None},
        "plan_markdown": strip_summary(plan),
    }
