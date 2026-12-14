"""
analysis/part1_retention.py
===========================
Day-level "rule retention" analysis (journal version; exploratory unless stated).

For every saved TripMate plan whose trip has a daily food rule, one row per written day with
  * satisfied: the day's own section states the rule (same parsing as analysis/part1_decay.py);
  * dist_k: thousands of characters generated in the SAME model call before this day's heading
    (one-call designs: offset in the final plan; day-by-day designs: offset from the start of the
    chunk, chunks being days 1-3, 4-6, ... as fixed in the code);
  * last / first: the trip's last (departure) and first (arrival) day;
  * prev: whether the previous day in the same call satisfied the rule.

`python analysis/part1_retention.py`            -> results/part1/retention_days.csv + descriptives
`python analysis/part1_retention.py fit`        -> logistic distance model (cluster-robust by trip),
                                                   Markov transitions, predictions (retention_model.json)
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
P1 = ROOT / "part1_tripmate"
sys.path.insert(0, str(P1))
sys.path.insert(0, str(ROOT / "analysis"))
from core.json_utils import normalize  # noqa: E402
from core.plan_checker import DAILY_WORDS, strip_rule_lines  # noqa: E402
from part1_decay import CSVS, EXPERIMENTS, OTHER_HEAD, DAY_HEAD, TASK_FILES, model_label, safe_name  # noqa: E402

OUT = ROOT / "results" / "journal"
RES = P1 / "experiments" / "results"
CHUNKED = {"single_dbd": 3, "pipeline_dbd": 3}          # design -> days per call (others: one call)
EXTRA_CSVS = ["results_rq6b.csv", "results_rq8.csv", "results_rq7.csv"]
EXTRA_TASKS = ["tasks_long_rep.json"]


def chunk_size(design: str, D: int = 0) -> int:
    """Days per model call for a design (0 = the whole plan in one call)."""
    if design == "single_kall":
        return D
    m = re.match(r"single_k(\d+)$", design)
    return int(m.group(1)) if m else CHUNKED.get(design, 0)


def day_rows(plan: str, word: str, D: int, k: int):
    """[(day, satisfied, dist_k, prev)] for the days present, first occurrence of each day heading."""
    heads, seen = [], set()
    for m in DAY_HEAD.finditer(plan):
        d = int(m.group(1))
        if d not in seen and 1 <= d <= D:
            seen.add(d)
            heads.append((d, m.start(), m.end()))
    out, prev_by_day = [], {}
    for i, (d, start, end) in enumerate(heads):
        nxt = heads[i + 1][1] if i + 1 < len(heads) else len(plan)
        stop = OTHER_HEAD.search(plan, end, nxt)
        body = strip_rule_lines(plan[end: stop.start() if stop else nxt])
        sat = int(word in normalize(body))
        if k:                                   # chunked: distance from the chunk's first day heading
            first = ((d - 1) // k) * k + 1
            base = next((s for dd, s, _ in heads if dd == first), start)
            same_call_prev = d - 1 >= first
        else:                                   # one call: distance from the start of the output
            base, same_call_prev = 0, d > 1
        prev = prev_by_day.get(d - 1) if same_call_prev else None
        prev_by_day[d] = sat
        out.append((d, sat, max(0, start - base) / 1000.0, prev))
    return out


def build():
    tasks = {}
    for f in TASK_FILES + EXTRA_TASKS:
        p = P1 / "experiments" / f
        if p.exists():
            tasks.update({t["id"]: t for t in json.loads(p.read_text(encoding="utf-8"))})
    rows = []
    for f in CSVS + EXTRA_CSVS:
        p = RES / f
        if p.exists():
            for r in csv.DictReader(p.open(encoding="utf-8")):
                if r["status"] == "ok":
                    r["_file"] = f
                    rows.append(r)
    table = []
    for r in rows:
        if r["experiment"] not in EXPERIMENTS | {"rq7", "rq8"} or r["inject"] not in ("0", "", "False"):
            continue
        t = tasks[r["task_id"]]
        words = [w for w in t.get("must_mention", []) if w in DAILY_WORDS]
        if not words:
            continue
        plan = (RES / "plans" / f"{safe_name(r['run_id'])}.md").read_text(encoding="utf-8")
        D = int(t["days"])
        k = chunk_size(r["condition"], D)
        for d, sat, dist, prev in day_rows(plan, normalize(words[0]).strip(), D, k):
            table.append({"run_id": r["run_id"], "file": r["_file"], "experiment": r["experiment"],
                          "model": model_label(r) if r["model_key"] != "sonnet" else "sonnet_x3",
                          "set": {"results_rq6b.csv": "rq6b"}.get(r["_file"], r["experiment"]),
                          "design": r["condition"], "task_id": r["task_id"], "D": D, "day": d, "k": k,
                          "last": int(d == D), "first": int(d == 1), "from_end": D - d,
                          "dist_k": round(dist, 3), "prev": "" if prev is None else prev, "satisfied": sat})
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "retention_days.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    return table


def describe(table):
    fam = lambda x: ("chunked" if x["k"] else ("restate" if x["design"] == "single_restate" else
                     "emph" if x["design"] == "single_emph" else
                     "team_1call" if x["design"] in ("pipeline", "hub") else "single_1call"))
    print("compliance by days from the end (0 = last day) | n")
    for mg, pred in (("llama", lambda m: m.startswith("llama")), ("haiku", lambda m: m.startswith("haiku"))):
        for f in ("single_1call", "team_1call", "emph", "restate", "chunked"):
            sub = [x for x in table if pred(x["model"]) and fam(x) == f]
            if not sub:
                continue
            cells = []
            for fe in (0, 1, 2, 3, 4, 5):
                v = [x["satisfied"] for x in sub if x["from_end"] == fe]
                cells.append(f"{100 * np.mean(v):3.0f}%/{len(v)}" if v else "  -  ")
            rest = [x["satisfied"] for x in sub if x["from_end"] >= 6]
            first = [x["satisfied"] for x in sub if x["first"]]
            print(f"  {mg:6s}{f:13s} " + " ".join(cells) + f" | >=6: {100 * np.mean(rest) if rest else float('nan'):3.0f}%"
                  f" | day1: {100 * np.mean(first):3.0f}% | plans {len({x['run_id'] for x in sub})}")
    print("Markov (same call): P(miss | prev ok), P(miss | prev miss)")
    for f in ("single_1call", "team_1call", "emph", "restate", "chunked"):
        sub = [x for x in table if fam(x) == f and x["prev"] != ""]
        a = [1 - x["satisfied"] for x in sub if x["prev"] == 1]
        b = [1 - x["satisfied"] for x in sub if x["prev"] == 0]
        print(f"  {f:13s} {np.mean(a) if a else float('nan'):.3f} (n={len(a)})  {np.mean(b) if b else float('nan'):.3f} (n={len(b)})")


if __name__ == "__main__":
    tab = build()
    if len(sys.argv) == 1:
        describe(tab)
