"""
experiments/regrade.py
======================
Re-grade every saved plan with the current checker (no model calls).

Usage:  python experiments/regrade.py [--csv experiments/results/results.csv] [--out ...]
Writes a copy of the CSV with the quality columns recomputed, and prints how many
grades changed. Used for the Dec 8 2026 grading fix (escaped line breaks in the
Tavily cache; named stations satisfy "train station").
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.plan_checker import check_plan  # noqa: E402
from experiments import config  # noqa: E402

QUALITY = ["valid_plan", "constraints_passed", "constraints_total", "constraint_pass_rate", "json_ok",
           "failed_constraints"]


def load_tool_data(tasks, cache_file):
    cache = json.loads(Path(cache_file).read_text(encoding="utf-8"))
    return {t["id"]: {"cities": t["cities"], "airports": cache["airports"], "airlines": cache["airlines"],
                      "hotels": {c: cache["hotels"][c] for c in t["cities"]},
                      "weather": {c: cache["weather"][c] for c in t["cities"]}} for t in tasks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(config.RESULTS_DIR / "results.csv"))
    ap.add_argument("--plans", default=str(config.RESULTS_DIR / "plans"))
    ap.add_argument("--out", default=str(config.RESULTS_DIR / "results_regraded.csv"))
    ap.add_argument("--tasks", default=str(config.TASKS_FILE))
    a = ap.parse_args()
    tasks = json.loads(Path(a.tasks).read_text(encoding="utf-8"))
    by_id = {t["id"]: t for t in tasks}
    tool_data = load_tool_data(tasks, config.CACHE_FILE)
    rows = list(csv.DictReader(open(a.csv, newline="", encoding="utf-8")))
    changed = 0
    for r in rows:
        if r["status"] != "ok":
            continue
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", r["run_id"])
        plan = (Path(a.plans) / f"{safe}.md").read_text(encoding="utf-8")
        new = check_plan(plan, by_id[r["task_id"]], tool_data[r["task_id"]])
        r["valid_plan_original"] = r["valid_plan"]
        r["failed_constraints_original"] = r["failed_constraints"]
        changed += int(str(new["valid_plan"]) != str(r["valid_plan"]))
        r.update({k: new[k] for k in QUALITY})
    fields = list(rows[0].keys())
    for extra in ("valid_plan_original", "failed_constraints_original"):
        if extra not in fields:
            fields.append(extra)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    ok = [r for r in rows if r["status"] == "ok"]
    v0 = sum(int(r["valid_plan_original"]) for r in ok) / len(ok)
    v1 = sum(int(r["valid_plan"]) for r in ok) / len(ok)
    print(f"{len(ok)} plans re-graded, {changed} valid/invalid flips; valid {v0:.0%} -> {v1:.0%}; wrote {a.out}")


if __name__ == "__main__":
    main()
