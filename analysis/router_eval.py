"""
analysis/router_eval.py
=======================
Held-out evaluation of TripMate Router's decision rule (leave one trip out).

For each model and each trip t in that model's evidence set, the router's rule (analysis/make_policy.py:
medium/hard/long trips -> the design with the highest valid-plan rate, ties to fewer tokens; easy trips ->
the cheapest design within 5 points of the best) is re-derived WITHOUT trip t, and the chosen design's
recorded outcome on t is scored. Compared with fixed strategies (always one design) and a per-trip oracle.

Evidence sets match how the prototype runs each model: Llama with the original output caps (RQ1 + RQ4),
Claude Haiku with caps x3 (RQ1L + RQ5 + RQ6). Candidates are the equal-compute designs that ran on every
trip of the set. Grades: the reported (pre-registered) grader and, as a sensitivity check, the strict one.

Output: results/part1/router_eval.csv
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "part1_tripmate" / "experiments" / "results"
OUT = ROOT / "results" / "part1"
EVIDENCE = {"llama8b": {"rq1", "rq4"}, "llama70b": {"rq1"}, "haiku": {"rq1L", "rq5", "rq6"}}
EQUAL_COMPUTE = ["pipeline", "pipeline_dbd", "hub", "single", "single_dbd"]


def load():
    strict = {}
    sp = OUT / "strict_grades.csv"
    if sp.exists():
        strict = {r["run_id"]: int(r["valid_strict"]) for r in csv.DictReader(sp.open(encoding="utf-8"))}
    rows = []
    for f in ("results_regraded.csv", "results_rq5_regraded.csv", "results_rq6_regraded.csv"):
        p = RES / f
        if p.exists():
            rows += [r for r in csv.DictReader(p.open(encoding="utf-8")) if r["status"] == "ok" and r["inject"] in ("0", "")]
    for r in rows:
        r["v_lenient"] = int(r["valid_plan"])
        r["v_strict"] = strict.get(r["run_id"], int(r["valid_plan"]))
    return rows


def group(tier: str) -> str:
    return "easy" if tier == "easy" else "mh"


def choose(cells: dict, trips: list, grp: str):
    """cells[(design, trip)] = (valid, tokens). Rule from make_policy.py applied to `trips`."""
    designs = sorted({d for d, _ in cells})
    stats = {}
    for d in designs:
        got = [cells[(d, t)] for t in trips if (d, t) in cells]
        if got:
            stats[d] = (np.mean([g[0] for g in got]), np.mean([g[1] for g in got]))
    if grp == "easy":
        best = max(v for v, _ in stats.values())
        ok = [d for d in stats if stats[d][0] >= best - 0.05]
        return min(ok, key=lambda d: stats[d][1])
    return min(stats, key=lambda d: (-stats[d][0], stats[d][1]))


def main():
    rows = load()
    out = []
    for grade in ("v_lenient", "v_strict"):
        for model, exps in EVIDENCE.items():
            sel = [r for r in rows if r["model_key"] == model and r["experiment"] in exps]
            trips = sorted({r["task_id"] for r in sel})
            tier = {r["task_id"]: r["tier"] for r in sel}
            # equal-compute designs that ran on every trip of the evidence set
            cover = defaultdict(set)
            for r in sel:
                cover[r["condition"]].add(r["task_id"])
            designs = [d for d in EQUAL_COMPUTE if cover[d] >= set(trips)]
            acc = defaultdict(list)
            for r in sel:
                if r["condition"] in designs:
                    acc[(r["condition"], r["task_id"])].append((r[grade], int(r["tokens_total"])))
            cells = {k: (np.mean([x[0] for x in v]), np.mean([x[1] for x in v])) for k, v in acc.items()}
            routed, tokens, picks = [], [], defaultdict(int)
            for t in trips:
                train = [u for u in trips if u != t and group(tier[u]) == group(tier[t])]
                d = choose(cells, train, group(tier[t]))
                picks[d] += 1
                routed.append(cells[(d, t)][0])
                tokens.append(cells[(d, t)][1])
            row = {"grader": grade[2:], "model": model, "trips": len(trips), "candidates": "+".join(designs),
                   "routed_valid": round(float(np.mean(routed)), 3), "routed_tokens": round(float(np.mean(tokens))),
                   "picks": ";".join(f"{k}:{v}" for k, v in sorted(picks.items())),
                   "oracle_valid": round(float(np.mean([max(cells[(d, t)][0] for d in designs) for t in trips])), 3)}
            for d in designs:
                row[f"always_{d}"] = round(float(np.mean([cells[(d, t)][0] for t in trips])), 3)
            out.append(row)
            print(row)
    keys = sorted({k for r in out for k in r}, key=lambda k: (not k.startswith(("grader", "model", "trips", "cand", "routed", "picks", "oracle")), k))
    with (OUT / "router_eval.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    main()
