"""
analysis/part1_strict.py
========================
Re-grade every saved TripMate plan with the STRICT grader variant (validity audit, Dec 14 2026):
a day section ends at the next non-day heading, and every day must have content. The grader used
for all reported results is unchanged; this file feeds the sensitivity analyses only.

Output: results/part1/strict_grades.csv  (run_id, valid_lenient, valid_strict, failed_strict)
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P1 = ROOT / "part1_tripmate"
sys.path.insert(0, str(P1))
from core.plan_checker import check_plan  # noqa: E402
from experiments import config  # noqa: E402
from experiments.regrade import load_tool_data  # noqa: E402

RES = P1 / "experiments" / "results"
OUT = ROOT / "results" / "part1"
TASK_FILES = ["tasks.json", "tasks_replication.json", "tasks_long.json"]
CSVS = ["results_regraded.csv", "results_rq5_regraded.csv", "results_rq6_regraded.csv"]


def main():
    tasks = []
    for f in TASK_FILES:
        p = P1 / "experiments" / f
        if p.exists():
            tasks += json.loads(p.read_text(encoding="utf-8"))
    by_id = {t["id"]: t for t in tasks}
    tool = load_tool_data(tasks, config.CACHE_FILE)
    out = []
    for f in CSVS:
        p = RES / f
        if not p.exists():
            continue
        for r in csv.DictReader(p.open(encoding="utf-8")):
            if r["status"] != "ok":
                continue
            safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", r["run_id"])
            plan = (RES / "plans" / f"{safe}.md").read_text(encoding="utf-8")
            g = check_plan(plan, by_id[r["task_id"]], tool[r["task_id"]], strict=True)
            out.append({"run_id": r["run_id"], "valid_lenient": r["valid_plan"], "valid_strict": g["valid_plan"],
                        "failed_strict": g["failed_constraints"]})
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "strict_grades.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    changed = sum(1 for x in out if str(x["valid_lenient"]) != str(x["valid_strict"]))
    print(f"strict grades: {len(out)} plans, {changed} verdicts differ from the reported grader")


if __name__ == "__main__":
    main()
