"""
analysis/part1_factorial.py
===========================
RQ6 factorial analysis (pre-specified: Amendment 4 of part1_tripmate/docs/bridge_preregistration.md).

Roles (generalist vs five specialists) x output decomposition (one call vs a few days per call), Claude
Haiku 5.5, 12 new long trips (10-14 days), 3 repeats, plus two one-call controls (single_emph: the
day-by-day "EVERY day" sentence; single_restate: rules restated under every day heading).

Unit of analysis: trip (12 clusters); trip-level mean over repeats. Exact two-sided sign test on
trip-level differences (zeros dropped), paired bootstrap 95% CI over trips (10,000 resamples, seed 0),
Holm over the confirmatory family {H6a, H6b, H6c}. Robustness: GEE linear-probability model
valid ~ roles * decomposition (cluster = trip, exchangeable). Everything is repeated with the strict
grader (results/part1/strict_grades.csv) as a sensitivity analysis.

Outputs: results/part1/rq6_arms.csv, rq6_contrasts.csv, rq6_gee.txt
"""
from __future__ import annotations

import csv
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "part1_tripmate" / "experiments" / "results"
OUT = ROOT / "results" / "part1"
ARMS = ["single", "single_dbd", "pipeline", "pipeline_dbd", "single_emph", "single_restate"]


EPS = 1e-9   # trip means are thirds: a true tie in a composite contrast can come out as +-1e-17


def sign_p(diffs):
    pos, neg = sum(d > EPS for d in diffs), sum(d < -EPS for d in diffs)
    n = pos + neg
    if n == 0:
        return 1.0
    k = min(pos, neg)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def boot_ci(diffs, n_boot=10000, seed=0):
    d = np.asarray(diffs, float)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    return np.percentile(means, 2.5), np.percentile(means, 97.5)


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def holm(ps):
    order = np.argsort(ps)
    adj = [0.0] * len(ps)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def load():
    strict = {}
    sp = OUT / "strict_grades.csv"
    if sp.exists():
        strict = {r["run_id"]: int(r["valid_strict"]) for r in csv.DictReader(sp.open(encoding="utf-8"))}
    rows = [r for r in csv.DictReader((RES / "results_rq6_regraded.csv").open(encoding="utf-8"))
            if r["status"] == "ok" and r["experiment"] == "rq6"]
    for r in rows:
        r["v_lenient"] = int(r["valid_plan"])
        r["v_strict"] = strict.get(r["run_id"], int(r["valid_plan"]))
    return rows


def main():
    rows = load()
    trips = sorted({r["task_id"] for r in rows})
    arms_out, contr_out, gee_txt = [], [], []
    for grade in ("v_lenient", "v_strict"):
        cell = defaultdict(list)
        for r in rows:
            cell[(r["condition"], r["task_id"])].append(r)
        # complete blocks only: every arm x trip must have all repeats
        reps = {k: len(v) for k, v in cell.items()}
        full = max(reps.values())
        complete = [t for t in trips if all(reps.get((a, t), 0) == full for a in ARMS)]
        tm = {(a, t): np.mean([x[grade] for x in cell[(a, t)]]) for a in ARMS for t in complete}
        for a in ARMS:
            rs = [x for t in complete for x in cell[(a, t)]]
            k = sum(x[grade] for x in rs)
            lo, hi = wilson(k, len(rs))
            arms_out.append({"grader": grade[2:], "arm": a, "runs": len(rs), "valid": round(k / len(rs), 3),
                             "wilson_lo": round(lo, 3), "wilson_hi": round(hi, 3),
                             "tokens": round(np.mean([int(x["tokens_total"]) for x in rs])),
                             "calls": round(np.mean([int(x["llm_calls"]) for x in rs]), 1),
                             "cost_usd": round(np.mean([float(x["cost_usd"]) for x in rs]), 5),
                             "truncated_calls": sum(int(x["truncated_calls"] or 0) for x in rs)})

        def d(a, b):
            return [tm[(a, t)] - tm[(b, t)] for t in complete]

        contrasts = {
            "H6a decomposition (mean of dbd-single, pdbd-pipeline)":
                [(x + y) / 2 for x, y in zip(d("single_dbd", "single"), d("pipeline_dbd", "pipeline"))],
            "H6b roles (mean of pipeline-single, pdbd-dbd)":
                [(x + y) / 2 for x, y in zip(d("pipeline", "single"), d("pipeline_dbd", "single_dbd"))],
            "H6c interaction ((pdbd-pipeline)-(dbd-single))":
                [x - y for x, y in zip(d("pipeline_dbd", "pipeline"), d("single_dbd", "single"))],
            "single_dbd - single": d("single_dbd", "single"),
            "pipeline_dbd - pipeline": d("pipeline_dbd", "pipeline"),
            "pipeline - single": d("pipeline", "single"),
            "pipeline_dbd - single_dbd": d("pipeline_dbd", "single_dbd"),
            "single_dbd - single_emph (wording confound)": d("single_dbd", "single_emph"),
            "single_emph - single": d("single_emph", "single"),
            "single_restate - single": d("single_restate", "single"),
            "single_dbd - single_restate": d("single_dbd", "single_restate"),
        }
        ps = []
        block = []
        for name, diffs in contrasts.items():
            lo, hi = boot_ci(diffs)
            p = sign_p(diffs)
            block.append({"grader": grade[2:], "contrast": name, "trips": len(diffs),
                          "mean_diff": round(float(np.mean(diffs)), 3), "ci_lo": round(lo, 3), "ci_hi": round(hi, 3),
                          "wins": sum(x > EPS for x in diffs), "ties": sum(abs(x) <= EPS for x in diffs),
                          "losses": sum(x < -EPS for x in diffs), "sign_p": round(p, 4)})
            ps.append(p)
        adj = holm(ps[:3])
        for i, b in enumerate(block):
            b["holm_p"] = round(adj[i], 4) if i < 3 else ""
        contr_out += block

        # GEE robustness (run level, factorial arms only)
        import pandas as pd
        import statsmodels.api as sm
        import statsmodels.formula.api as smf
        df = pd.DataFrame([{"valid": x[grade], "trip": x["task_id"],
                            "roles": int(x["condition"].startswith("pipeline")),
                            "decomp": int(x["condition"].endswith("dbd"))}
                           for x in rows if x["condition"] in ARMS[:4] and x["task_id"] in complete])
        fit = smf.gee("valid ~ roles * decomp", groups="trip", data=df, family=sm.families.Gaussian(),
                      cov_struct=sm.cov_struct.Exchangeable()).fit()
        gee_txt.append(f"=== {grade[2:]} grader: {len(df)} runs, {df['trip'].nunique()} trips ===\n"
                       + fit.summary().tables[1].as_text())

    for name, data in (("rq6_arms.csv", arms_out), ("rq6_contrasts.csv", contr_out)):
        with (OUT / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    (OUT / "rq6_gee.txt").write_text("\n\n".join(gee_txt) + "\n", encoding="utf-8")
    for a in arms_out:
        print(a)
    for c in contr_out:
        print(c)


if __name__ == "__main__":
    main()
