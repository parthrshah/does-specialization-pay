"""Derive the prototype's routing policy from the TripMate experiment results.

Rule (fixed before looking at RQ4 results, see docs/bridge_preregistration.md):
* Candidates: the equal-compute designs (pipeline, hub, single, single_dbd). Budget-sweep arms
  (single_2.5x, single_5x) use more compute and are never recommended by default.
* Medium and hard tiers: pool both tiers (20 runs per design and model) and pick the design
  with the highest valid-plan rate; ties go to the design with fewer tokens per run. The decision uses
  the benchmark trips that every candidate ran (paired); held-out (RQ5) and long (RQ6) trips are
  reported as additional evidence.
* Easy tier: every design is near ceiling, so pick the cheapest design whose valid-plan rate
  is within 5 points of the best.

Usage: python analysis/make_policy.py [--csv ...] [--out prototype/policy.json]
"""
import argparse
import csv
import datetime as dt
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = {"llama70b": "Llama 3.3 70B", "llama8b": "Llama 3.1 8B", "haiku": "Claude Haiku 5.5"}
EQUAL_COMPUTE = ["pipeline", "hub", "single", "single_dbd", "pipeline_dbd"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(ROOT / "part1_tripmate/experiments/results/results_regraded.csv"))
    ap.add_argument("--out", default=str(ROOT / "prototype/policy.json"))
    a = ap.parse_args()
    # Evidence must match how the prototype runs each model: Llama with the original output caps
    # (RQ1 + RQ4), Claude Haiku with caps x3 (RQ1L), plus the RQ5 replication trips (caps x3, which
    # never bind for Llama). Haiku's capped-as-run RQ1/RQ4 rows are excluded because its team was cut off.
    def usable(r):
        if r["status"] != "ok":
            return False
        if r["model_key"] == "haiku":
            return r["experiment"] in ("rq1L", "rq5", "rq6")
        return r["experiment"] in ("rq1", "rq4", "rq5")
    rows = [r for r in csv.DictReader(open(a.csv, newline="", encoding="utf-8")) if usable(r)]
    rq5 = Path(a.csv).with_name("results_rq5_regraded.csv")
    if rq5.exists():
        extra = [r for r in csv.DictReader(open(rq5, newline="", encoding="utf-8")) if usable(r)]
        # only models whose three RQ5 designs all ran, so every design is compared on the same trips
        # only models whose three RQ5 designs each cover every replication trip (complete, paired)
        cover = defaultdict(set)
        all_trips = {r["task_id"] for r in extra}
        for r in extra:
            cover[(r["model_key"], r["condition"])].add(r["task_id"])
        complete = {m for m in {r["model_key"] for r in extra}
                    if all(cover[(m, d)] >= all_trips for d in ("pipeline", "single", "single_dbd"))}
        rows += [r for r in extra if r["model_key"] in complete]
    rq6 = Path(a.csv).with_name("results_rq6_regraded.csv")
    if rq6.exists():
        # RQ6 long trips (10-14 days, caps x3, Claude Haiku): pooled with the hard tier, the tier the
        # request parser assigns to them; like the RQ5 trips they do not define the coverage rule below
        extra = [r for r in csv.DictReader(open(rq6, newline="", encoding="utf-8")) if usable(r)]
        for r in extra:
            r["tier"] = "hard"
        rows += extra
    cell = defaultdict(list)
    for r in rows:
        cell[(r["model_key"], r["condition"], r["tier"])].append(r)
    models = {}
    for mk in sorted({r["model_key"] for r in rows}):
        evidence, ref = {}, {}
        tier_tasks = defaultdict(set)
        for r in rows:
            tier_tasks[r["tier"]].add(r["task_id"])
        core_ev = {}
        for d in EQUAL_COMPUTE:
            for tier in ("easy", "medium", "hard"):
                rs = cell.get((mk, d, tier), [])
                core = {t for t in tier_tasks[tier] if not t.startswith(("R-", "L"))}
                if rs and {r["task_id"] for r in rs} >= core:
                    evidence.setdefault(d, {})[tier] = {
                        "valid": round(sum(int(r["valid_plan"]) for r in rs) / len(rs), 3), "n": len(rs),
                        "tokens": round(sum(int(r["tokens_total"]) for r in rs) / len(rs)),
                        "cost_usd": round(sum(float(r["cost_usd"] or 0) for r in rs) / len(rs), 6)}
                    cr = [r for r in rs if r["task_id"] in core]
                    core_ev.setdefault(d, {})[tier] = {
                        "valid": round(sum(int(r["valid_plan"]) for r in cr) / len(cr), 3), "n": len(cr),
                        "tokens": round(sum(int(r["tokens_total"]) for r in cr) / len(cr))}
        for tier in ("easy", "medium", "hard"):
            pipe = [int(r["tokens_total"]) for r in cell.get((mk, "pipeline", tier), [])
                    if r["experiment"] in ("rq1", "rq1L")]
            if pipe:
                ref[tier] = round(sum(pipe) / len(pipe))
        if not evidence:
            continue

        def pooled(d):
            # decide on the benchmark trips that EVERY candidate ran (paired, balanced); the extra RQ5/RQ6
            # trips are shown as evidence but do not tilt the comparison toward designs that ran on them
            c = [core_ev[d][t] for t in ("medium", "hard") if t in core_ev[d]]
            n = sum(x["n"] for x in c)
            return (sum(x["valid"] * x["n"] for x in c) / n if n else -1,
                    -sum(x["tokens"] * x["n"] for x in c) / n if n else 0)
        hard_pick = max(evidence, key=pooled)
        easy = {d: core_ev[d]["easy"] for d in core_ev if "easy" in core_ev[d]}
        best = max(x["valid"] for x in easy.values()) if easy else 0
        easy_pick = min((d for d in easy if easy[d]["valid"] >= best - 0.05), key=lambda d: easy[d]["tokens"]) \
            if easy else hard_pick
        models[mk] = {"label": LABELS.get(mk, mk), "recommended": {"easy": easy_pick, "medium": hard_pick,
                                                                    "hard": hard_pick},
                      "evidence": evidence, "evidence_core": core_ev, "reference_tokens": ref}
    policy = {"generated": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
              "source": ("part1_tripmate/experiments/results: results_regraded.csv + results_rq5_regraded.csv + "
                         "results_rq6_regraded.csv (Llama: RQ1, RQ4, RQ5; Claude Haiku: RQ1L, RQ5, RQ6; corrected grader)"),
              "rule": __doc__.split("Usage:")[0].strip(),
              "fallback_rationale": ("No TripMate evidence for this model, so the router uses the single agent, "
                                     "which led every team in the controlled Part 2 study (TravelPlanner, Claude)."),
              "budget_factor": 1.25, "models": models}
    Path(a.out).write_text(json.dumps(policy, indent=1), encoding="utf-8")
    for mk, m in models.items():
        print(mk, m["recommended"], {d: {t: v["valid"] for t, v in c.items()} for d, c in m["evidence"].items()})


if __name__ == "__main__":
    main()
