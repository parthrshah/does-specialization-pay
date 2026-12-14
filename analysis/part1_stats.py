"""Part 1 (TripMate) statistics: RQ1 replication on 3 models, RQ3 verification, RQ4 bridging arms.

Analysis plan fixed in docs/bridge_preregistration.md:
* unit = task; per task and design, average the valid-plan indicator over repeats;
* compare designs on the 10 medium + hard tasks (easy tasks are at ceiling);
* exact two-sided sign test on per-task differences (ties dropped) + paired bootstrap 95% CI
  (10,000 resamples of tasks, seed 0) for the mean difference;
* pooled test over models = sign test on all (task, model) pairs.

Writes results/part1/*.csv and paper/numbers_part1.tex (LaTeX macros used by the paper).

Sensitivity analysis: `python analysis/part1_stats.py --grader strict` re-runs everything with the strict
grader variant (results/part1/strict_grades.csv from analysis/part1_strict.py) and writes the CSVs to
results/part1/strict/ (no LaTeX macros). The reported results use the pre-specified grader.
"""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "part1_tripmate/experiments/results/results_regraded.csv"
CSV_RQ5 = ROOT / "part1_tripmate/experiments/results/results_rq5_regraded.csv"
OUT = ROOT / "results/part1"
MACROS = ROOT / "paper/numbers_part1.tex"
MODELS = ["llama8b", "llama70b", "haiku"]
LABEL = {"llama8b": "Llama 3.1 8B", "llama70b": "Llama 3.3 70B", "haiku": "Claude Haiku 5.5"}
DESIGNS = ["pipeline", "hub", "single", "single_2.5x", "single_5x", "single_dbd"]
HARD_TIERS = ("medium", "hard")
RNG = np.random.default_rng(0)


GRADER = "reported"


def load():
    rows = [r for r in csv.DictReader(open(CSV, newline="", encoding="utf-8")) if r["status"] == "ok"]
    if CSV_RQ5.exists():
        rows += [r for r in csv.DictReader(open(CSV_RQ5, newline="", encoding="utf-8")) if r["status"] == "ok"]
    strict = {}
    if GRADER == "strict":
        strict = {x["run_id"]: int(x["valid_strict"])
                  for x in csv.DictReader(open(ROOT / "results/part1/strict_grades.csv", encoding="utf-8"))}
    for r in rows:
        r["valid"] = strict[r["run_id"]] if GRADER == "strict" else int(r["valid_plan"])
        r["cpr"] = float(r["constraint_pass_rate"])
        r["tokens"] = int(r["tokens_total"])
        r["cost"] = float(r["cost_usd"] or 0)
        r["calls"] = int(r["llm_calls"])
    return rows


def sign_test(diffs) -> float:
    pos, neg = sum(d > 1e-9 for d in diffs), sum(d < -1e-9 for d in diffs)   # tolerance: ties are exact zeros
    n = pos + neg
    if n == 0:
        return 1.0
    k = min(pos, neg)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def boot_ci(diffs, reps=10_000):
    d = np.asarray(diffs, float)
    if len(d) == 0:
        return (float("nan"), float("nan"))
    idx = RNG.integers(0, len(d), size=(reps, len(d)))
    means = d[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def per_task(rows, model, design, tiers, exp=None):
    """task -> mean valid over repeats (RQ1 rows for rq1 designs, RQ4 rows for bridge arms)."""
    exp = exp or ("rq4" if design in ("single_2.5x", "single_5x", "single_dbd") else "rq1")
    acc = defaultdict(list)
    for r in rows:
        if r["experiment"] == exp and r["model_key"] == model and r["condition"] == design and r["tier"] in tiers:
            acc[r["task_id"]].append(r["valid"])
    return {t: sum(v) / len(v) for t, v in acc.items()}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load()
    macros = {}

    def mac(name, value):
        macros[name] = value

    # ---------------- design summary per model (all 15 tasks, and medium+hard)
    summary = []
    n_tasks = len({r["task_id"] for r in rows if r["experiment"] == "rq1"})
    for m in MODELS:
        for d in DESIGNS:
            exp = "rq4" if d in ("single_2.5x", "single_5x", "single_dbd") else "rq1"
            rs = [r for r in rows if r["experiment"] == exp and r["model_key"] == m and r["condition"] == d]
            if len({r["task_id"] for r in rs}) < n_tasks:      # report complete arms only
                continue
            mh = [r for r in rs if r["tier"] in HARD_TIERS]
            k, n = sum(r["valid"] for r in rs), len(rs)
            lo, hi = wilson(k, n)
            k2, n2 = sum(r["valid"] for r in mh), len(mh)
            row = {"model": m, "design": d, "runs": n, "valid": k / n, "valid_lo": lo, "valid_hi": hi,
                   "runs_mh": n2, "valid_mh": k2 / n2 if n2 else float("nan"),
                   "cpr": np.mean([r["cpr"] for r in rs]), "tokens": np.mean([r["tokens"] for r in rs]),
                   "tokens_mh": np.mean([r["tokens"] for r in mh]) if mh else float("nan"),
                   "calls": np.mean([r["calls"] for r in rs]), "cost": np.mean([r["cost"] for r in rs])}
            for tier in ("easy", "medium", "hard"):
                tr = [r for r in rs if r["tier"] == tier]
                row[f"valid_{tier}"] = sum(r["valid"] for r in tr) / len(tr) if tr else float("nan")
            summary.append(row)
    write(OUT / "design_summary.csv", summary)

    # ---------------- paired contrasts vs the pipeline on medium + hard tasks
    contrasts, pooled = [], defaultdict(list)
    for m in MODELS:
        base = per_task(rows, m, "pipeline", HARD_TIERS)
        for d in DESIGNS:
            if d == "pipeline":
                continue
            other = per_task(rows, m, d, HARD_TIERS)
            tasks = sorted(set(base) & set(other))
            if not tasks:
                continue
            diffs = [other[t] - base[t] for t in tasks]      # design minus pipeline
            lo, hi = boot_ci(diffs)
            contrasts.append({"model": m, "design": d, "tasks": len(tasks), "mean_diff": float(np.mean(diffs)),
                              "ci_lo": lo, "ci_hi": hi, "better": sum(x > 0 for x in diffs),
                              "worse": sum(x < 0 for x in diffs), "ties": sum(x == 0 for x in diffs),
                              "sign_p": sign_test(diffs)})
            pooled[d].extend(diffs if m != "haiku" else [])
    for d, diffs in pooled.items():
        if diffs:
            lo, hi = boot_ci(diffs)
            contrasts.append({"model": "llama_pooled", "design": d, "tasks": len(diffs),
                              "mean_diff": float(np.mean(diffs)), "ci_lo": lo, "ci_hi": hi,
                              "better": sum(x > 0 for x in diffs), "worse": sum(x < 0 for x in diffs),
                              "ties": sum(x == 0 for x in diffs), "sign_p": sign_test(diffs)})
    write(OUT / "contrasts_vs_pipeline.csv", contrasts)

    # ---------------- decomposition effect within single agents (RQ4: day by day vs. single, medium + hard)
    def contrast(model, a, b, exp_a, exp_b, tiers=HARD_TIERS):
        A, B = per_task(rows, model, a, tiers, exp_a), per_task(rows, model, b, tiers, exp_b)
        tasks = sorted(set(A) & set(B))
        return [A[t] - B[t] for t in tasks]

    def summarize(label, model, diffs):
        lo, hi = boot_ci(diffs) if diffs else (float("nan"), float("nan"))
        return {"contrast": label, "model": model, "tasks": len(diffs),
                "mean_diff": float(np.mean(diffs)) if diffs else float("nan"), "ci_lo": lo, "ci_hi": hi,
                "better": sum(x > 0 for x in diffs), "worse": sum(x < 0 for x in diffs),
                "ties": sum(x == 0 for x in diffs), "sign_p": sign_test(diffs)}

    extra, pool = [], defaultdict(list)
    for m in MODELS:
        d = contrast(m, "single_dbd", "single", "rq4", "rq1")
        if d:
            extra.append(summarize("rq4: day-by-day minus single", m, d))
            pool["rq4: day-by-day minus single"] += d
        dl = contrast(m, "single_dbd", "pipeline", "rq1L", "rq1L") if m == "haiku" else []
        if dl:
            extra.append(summarize("rq1L: day-by-day minus pipeline", m, dl))
            extra.append(summarize("rq1L: single minus pipeline", m, contrast(m, "single", "pipeline", "rq1L", "rq1L")))
            extra.append(summarize("rq1L: day-by-day minus single", m, contrast(m, "single_dbd", "single", "rq1L", "rq1L")))
        # RQ5 replication: all 12 new trips are medium or hard; complete models only
        trips5 = {r["task_id"] for r in rows if r["experiment"] == "rq5"}
        if not all({r["task_id"] for r in rows if r["experiment"] == "rq5" and r["model_key"] == m
                    and r["condition"] == d} >= trips5 for d in ("pipeline", "single", "single_dbd")):
            continue
        for a, b in (("single_dbd", "single"), ("single_dbd", "pipeline"), ("single", "pipeline")):
            d5 = contrast(m, a, b, "rq5", "rq5")
            if d5:
                label = f"rq5: {a.replace('single_dbd', 'day-by-day')} minus {b}"
                extra.append(summarize(label, m, d5))
                pool[label] += d5
    for label, diffs in pool.items():
        extra.append(summarize(label, "pooled", diffs))
    write(OUT / "mechanism_contrasts.csv", extra)

    # RQ5 per design and model
    rq5 = []
    for m in MODELS:
        trips = {r["task_id"] for r in rows if r["experiment"] == "rq5"}
        cover = {d: {r["task_id"] for r in rows if r["experiment"] == "rq5" and r["model_key"] == m
                     and r["condition"] == d} for d in ("pipeline", "single", "single_dbd")}
        if not all(c >= trips for c in cover.values()):      # paired comparison needs every design on every trip
            continue
        for d in ("pipeline", "single", "single_dbd"):
            rs = [r for r in rows if r["experiment"] == "rq5" and r["model_key"] == m and r["condition"] == d]
            if rs:
                k = sum(r["valid"] for r in rs)
                lo, hi = wilson(k, len(rs))
                rq5.append({"model": m, "design": d, "runs": len(rs), "valid": k / len(rs), "lo": lo, "hi": hi,
                            "cpr": np.mean([r["cpr"] for r in rs]), "tokens": np.mean([r["tokens"] for r in rs]),
                            "calls": np.mean([r["calls"] for r in rs]), "cost": np.mean([r["cost"] for r in rs]),
                            "truncated_calls": sum(int(r.get("truncated_calls") or 0) for r in rs)})
    write(OUT / "rq5_summary.csv", rq5)

    # ---------------- failure taxonomy (which constraint failed), RQ1 + RQ4
    fail = defaultdict(lambda: defaultdict(int))
    for r in rows:
        if r["experiment"] not in ("rq1", "rq4"):
            continue
        for k in filter(None, r["failed_constraints"].split(";")):
            fail[(r["model_key"], r["condition"])][k.split(":")[0]] += 1
    write(OUT / "failure_taxonomy.csv", [{"model": m, "design": d, **dict(c)} for (m, d), c in sorted(fail.items())])

    # ---------------- RQ3: planted error reaching the final plan, verification off / on (v1 and fixed v2)
    rq3 = []
    for m in MODELS:
        for exp, v in (("rq3", "0"), ("rq3", "1"), ("rq3v2", "1"), ("rq3L", "0"), ("rq3L", "1")):
            rs = [r for r in rows if r["experiment"] == exp and r["model_key"] == m and r["verify"] == v]
            if not rs:
                continue
            k = sum(int(r["error_in_final"] or 0) for r in rs)
            lo, hi = wilson(k, len(rs))
            rq3.append({"model": m, "experiment": exp, "verify": v, "runs": len(rs), "reached": k,
                        "rate": k / len(rs), "lo": lo, "hi": hi,
                        "valid": np.mean([r["valid"] for r in rs]), "tokens": np.mean([r["tokens"] for r in rs])})
    write(OUT / "rq3_propagation.csv", rq3)

    # ---------------- macros for the paper
    def pct(x):
        return f"{100 * x:.0f}\\%"
    for s in summary:
        key = f"{s['model']}{s['design'].replace('_', '').replace('.', '')}"
        mac(f"Valid{key}", pct(s["valid"]))
        mac(f"ValidMH{key}", pct(s["valid_mh"]))
        mac(f"Tok{key}", f"{s['tokens']:,.0f}")
        mac(f"Runs{key}", str(s["runs"]))
    for c in contrasts:
        key = f"{c['model']}{c['design'].replace('_', '').replace('.', '')}"
        mac(f"Diff{key}", f"{100 * c['mean_diff']:+.0f}")
        mac(f"CI{key}", f"[{100 * c['ci_lo']:+.0f}, {100 * c['ci_hi']:+.0f}]")
        mac(f"P{key}", f"{c['sign_p']:.3f}" if c["sign_p"] >= 0.001 else "<0.001")
        mac(f"WL{key}", f"{c['better']}/{c['worse']}/{c['ties']}")
    for q in rq3:
        key = f"{q['model']}{q['experiment']}v{q['verify']}"
        mac(f"Prop{key}", f"{q['reached']}/{q['runs']}")
    mac("PartOneRuns", str(sum(1 for r in rows)))
    mac("PartOneCost", f"\\${sum(r['cost'] for r in rows):.2f}")
    MACROS.parent.mkdir(parents=True, exist_ok=True)
    MACROS.write_text("% generated by analysis/part1_stats.py; do not edit\n" + "\n".join(
        f"\\newcommand{{\\{k.replace('0', 'zero').replace('1', 'one').replace('2', 'two').replace('3', 'three').replace('4', 'four').replace('5', 'five').replace('6', 'six').replace('7', 'seven').replace('8', 'eight').replace('9', 'nine')}}}{{{v}}}"
        for k, v in macros.items()) + "\n", encoding="utf-8")
    print(json.dumps({"runs": len(rows), "contrasts": [{k: (round(v, 3) if isinstance(v, float) else v)
                                                        for k, v in c.items()} for c in contrasts]}, indent=1))


def write(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    import sys
    if "--grader" in sys.argv and sys.argv[sys.argv.index("--grader") + 1] == "strict":
        GRADER = "strict"
        OUT = OUT / "strict"
        MACROS = ROOT / "results/part1/strict/numbers_part1_strict.tex"
    main()
