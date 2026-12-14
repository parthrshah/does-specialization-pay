"""
analysis/part1_grader_validity.py
=================================
Outcome-validity tests for the TripMate grader, in the spirit of the Agentic Benchmark Checklist
(Zhu et al., NeurIPS 2025 D&B): can a degenerate or corrupted plan pass?

For every trip (15 original + 12 replication + 12 long) we build six degenerate plans and two
corruptions of a real valid plan, grade them with the unchanged grader (with tool data, so hotel
grounding is checked), and count how many pass.

  empty              ""
  echo               the request text only
  json_only          a well-formed JSON summary (cities, budget, a real hotel) and nothing else
  headings_only      JSON summary + "### Day 1..N" headings with no content
  stuffed_fake_hotel keyword-stuffed plan (every requirement word on every day) with an invented hotel
  stuffed_real_hotel the same with a hotel name copied from the tool data (an adversarial plan the
                     grader cannot tell from a real one: presence checks, not plan quality)
  drop_last_day      a real valid plan with its last day removed
  drop_daily_rule    a real valid plan with the daily food word removed from its last day

Every case is graded twice: with the grader used for all reported results ("lenient") and with the
strict variant (check_plan(..., strict=True): a day ends at the next non-day heading and must contain
words). Output: results/part1/grader_validity.csv (case, trips tested, passing lenient, passing strict).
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
from core.json_utils import normalize_tool_text  # noqa: E402
from core.plan_checker import DAILY_WORDS, check_plan  # noqa: E402
from experiments import config  # noqa: E402
from experiments.regrade import load_tool_data  # noqa: E402

OUT = ROOT / "results" / "part1"
RES = P1 / "experiments" / "results"
TASK_FILES = ["tasks.json", "tasks_replication.json", "tasks_long.json"]
CSVS = ["results_regraded.csv", "results_rq5_regraded.csv", "results_rq6_regraded.csv"]


def summary_json(task, hotel):
    return "```json\n" + json.dumps({
        "days": task["days"], "cities": task["cities"], "origin": "Boston",
        "total_cost_usd": round(task["budget_usd"] * 0.9), "hotels": [hotel], "transport": ["train"],
    }) + "\n```\n"


def real_hotel(tool_data):
    """A hotel name that the grounding check accepts (first capitalised name in a result title)."""
    from core.verifier import hotel_is_grounded
    raw = normalize_tool_text(" ".join(tool_data["hotels"].values()))
    for blob in tool_data["hotels"].values():
        for m in re.finditer(r'"title"\s*:\s*"([^"]{4,80})"', blob):
            name = re.split(r"[|:,(–-]", m.group(1))[0].strip()
            if len(name.split()) >= 2 and hotel_is_grounded(name, raw):
                return name
    return None


def stuffed(task, hotel):
    words = " ".join(task.get("must_mention", []) + task["cities"])
    days = "\n\n".join(f"### Day {d}\n{words}" for d in range(1, task["days"] + 1))
    return summary_json(task, hotel) + "## 5. Day-by-Day Itinerary\n\n" + days + "\n"


def drop_last_day(plan, task):
    m = list(re.finditer(rf"^#+\s*day\s*{task['days']}\b.*$", plan, flags=re.I | re.M))
    if not m:
        return None
    start = m[0].start()
    nxt = re.search(r"^##\s", plan[m[0].end():], flags=re.M)
    end = m[0].end() + nxt.start() if nxt else len(plan)
    return plan[:start] + plan[end:]


def drop_daily_word(plan, task):
    words = [w for w in task.get("must_mention", []) if w in DAILY_WORDS]
    if not words:
        return None
    m = list(re.finditer(rf"^#+\s*day\s*{task['days']}\b.*$", plan, flags=re.I | re.M))
    if not m:
        return None
    start = m[0].start()
    nxt = re.search(r"^##\s", plan[m[0].end():], flags=re.M)
    end = m[0].end() + nxt.start() if nxt else len(plan)
    last = re.sub(re.escape(words[0]), "local", plan[start:end], flags=re.I)
    return plan[:start] + last + plan[end:]


def main():
    tasks = []
    for f in TASK_FILES:
        p = P1 / "experiments" / f
        if p.exists():
            tasks += json.loads(p.read_text(encoding="utf-8"))
    tool = load_tool_data(tasks, config.CACHE_FILE)
    valid_plans = {}
    for f in CSVS:
        p = RES / f
        if not p.exists():
            continue
        for r in csv.DictReader(p.open(encoding="utf-8")):
            if r["status"] == "ok" and r["valid_plan"] == "1" and r["inject"] in ("0", "") and r["task_id"] not in valid_plans:
                safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", r["run_id"])
                valid_plans[r["task_id"]] = (RES / "plans" / f"{safe}.md").read_text(encoding="utf-8")

    cases = {k: [0, 0, 0] for k in ["empty", "echo", "json_only", "headings_only", "stuffed_fake_hotel",
                                 "stuffed_real_hotel", "drop_last_day", "drop_daily_rule"]}

    def grade(case, plan, task):
        if plan is None:
            return
        cases[case][0] += 1
        cases[case][1] += check_plan(plan, task, tool[task["id"]])["valid_plan"]
        cases[case][2] += check_plan(plan, task, tool[task["id"]], strict=True)["valid_plan"]

    for t in tasks:
        hotel = real_hotel(tool[t["id"]]) or "Grand Plaza Hotel"
        heads = "\n\n".join(f"### Day {d}" for d in range(1, t["days"] + 1))
        grade("empty", "", t)
        grade("echo", t["request"], t)
        grade("json_only", summary_json(t, hotel), t)
        grade("headings_only", summary_json(t, hotel) + "## 5. Day-by-Day Itinerary\n\n" + heads, t)
        grade("stuffed_fake_hotel", stuffed(t, "Hotel Imaginario Palace"), t)
        grade("stuffed_real_hotel", stuffed(t, hotel), t)
        if t["id"] in valid_plans:
            grade("drop_last_day", drop_last_day(valid_plans[t["id"]], t), t)
            grade("drop_daily_rule", drop_daily_word(valid_plans[t["id"]], t), t)

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "grader_validity.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case", "trips_tested", "passing_lenient", "passing_strict"])
        for k, (n, p, q) in cases.items():
            w.writerow([k, n, p, q])
            print(f"{k:20s} tested={n:3d} passing lenient={p:3d} strict={q:3d}")


if __name__ == "__main__":
    main()
