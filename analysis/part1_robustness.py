"""
analysis/part1_robustness.py
============================
Key TripMate contrasts under the reported (pre-specified) grader and under the strict grader variant
(validity audit), with the same statistics as the paper: per-trip means over repeats, paired differences,
exact two-sided sign test (ties dropped), paired bootstrap 95% CI (10,000 resamples, seed 0).

Output: results/part1/robustness.csv and paper/tables/tab_robust.tex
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
TAB = ROOT / "paper" / "tables"
MH = ("medium", "hard")


def sign_p(d):
    pos, neg = sum(x > 1e-9 for x in d), sum(x < -1e-9 for x in d)
    n = pos + neg
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(pos, neg) + 1)) / 2 ** n)


def boot(d, n=10000, seed=0):
    a = np.asarray(d, float)
    m = a[np.random.default_rng(seed).integers(0, len(a), (n, len(a)))].mean(axis=1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def load():
    strict = {r["run_id"]: int(r["valid_strict"]) for r in csv.DictReader((OUT / "strict_grades.csv").open())}
    rows = []
    for f in ("results_regraded.csv", "results_rq5_regraded.csv", "results_rq6_regraded.csv"):
        p = RES / f
        if p.exists():
            rows += [r for r in csv.DictReader(p.open(encoding="utf-8")) if r["status"] == "ok" and r["inject"] in ("0", "")]
    for r in rows:
        r["reported"] = int(r["valid_plan"])
        r["strict"] = strict[r["run_id"]]
    return rows


def means(rows, grade, exp, model, design, tiers=None):
    acc = defaultdict(list)
    for r in rows:
        if r["experiment"] == exp and r["model_key"] == model and r["condition"] == design and (
                tiers is None or r["tier"] in tiers):
            acc[r["task_id"]].append(r[grade])
    return {t: np.mean(v) for t, v in acc.items()}


def paired(rows, grade, spec):
    """spec: list of (exp_a, design_a, exp_b, design_b, model, tiers); returns a - b over shared trips."""
    diffs = []
    for exp_a, da, exp_b, db, model, tiers in spec:
        a = means(rows, grade, exp_a, model, da, tiers)
        b = means(rows, grade, exp_b, model, db, tiers)
        diffs += [a[t] - b[t] for t in sorted(set(a) & set(b))]
    return diffs


def main():
    rows = load()
    llama = ("llama8b", "llama70b")
    contrasts = [
        ("RQ1: pipeline $-$ single, Llama 8B+70B, all trips",
         [("rq1", "pipeline", "rq1", "single", m, None) for m in llama]),
        ("RQ1: pipeline $-$ single, Llama 8B+70B, medium+hard",
         [("rq1", "pipeline", "rq1", "single", m, MH) for m in llama]),
        ("RQ4: day by day $-$ single, 8B+Haiku, medium+hard",
         [("rq4", "single_dbd", "rq1", "single", m, MH) for m in ("llama8b", "haiku")]),
        ("RQ4: day by day $-$ pipeline, Llama 8B, medium+hard",
         [("rq4", "single_dbd", "rq1", "pipeline", "llama8b", MH)]),
        ("RQ5: day by day $-$ pipeline, Haiku, 12 new trips",
         [("rq5", "single_dbd", "rq5", "pipeline", "haiku", None)]),
        ("RQ6: day by day $-$ one call, generalist",
         [("rq6", "single_dbd", "rq6", "single", "haiku", None)]),
        ("RQ6: day by day $-$ one call, specialists",
         [("rq6", "pipeline_dbd", "rq6", "pipeline", "haiku", None)]),
        ("RQ6: specialists $-$ generalist, one call",
         [("rq6", "pipeline", "rq6", "single", "haiku", None)]),
        ("RQ6: specialists $-$ generalist, day by day",
         [("rq6", "pipeline_dbd", "rq6", "single_dbd", "haiku", None)]),
    ]
    out = []
    for name, spec in contrasts:
        row = {"contrast": name}
        for g in ("reported", "strict"):
            d = paired(rows, g, spec)
            lo, hi = boot(d)
            row.update({f"{g}_n": len(d), f"{g}_diff": float(np.mean(d)), f"{g}_lo": lo, f"{g}_hi": hi,
                        f"{g}_wl": f"{sum(x > 1e-9 for x in d)}/{sum(x < -1e-9 for x in d)}", f"{g}_p": sign_p(d)})
        out.append(row)
    with (OUT / "robustness.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    def cell(r, g):
        p = r[f"{g}_p"]
        ps = "<0.001" if p < 0.001 else f"{p:.3f}"
        return (f"${100 * r[f'{g}_diff']:+.0f}$ [{100 * r[f'{g}_lo']:+.0f}, {100 * r[f'{g}_hi']:+.0f}] & "
                f"{r[f'{g}_wl']} & {ps}")
    lines = [r"\begin{table}[!h]", r"\centering\small", r"\setlength{\tabcolsep}{3.5pt}",
             r"\caption{\textbf{Key TripMate contrasts under the reported grader and the strict grader} "
             r"(day ends at the next section heading; every day must have content). Points, 95\% paired "
             r"bootstrap CI over trips, trips better/worse, exact sign-test $p$. No conclusion reverses: the "
             r"decomposition effects grow, the Llama team advantage shrinks, and on Llama~8B day by day moves "
             r"from slightly behind to ahead of the pipeline (both n.s.).}",
             r"\label{tab:robust}",
             r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
             r"\begin{tabular}{@{}lrclrcl@{}}", r"\toprule",
             r" & \multicolumn{3}{c}{\textbf{Reported grader}} & \multicolumn{3}{c}{\textbf{Strict grader}} \\",
             r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
             r"Contrast (unit: trip $\times$ model) & $\Delta$ [95\% CI] & W/L & $p$ & $\Delta$ [95\% CI] & W/L & $p$ \\",
             r"\midrule"]
    for r in out:
        lines.append(f"{r['contrast']} & {cell(r, 'reported')} & {cell(r, 'strict')} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / "tab_robust.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for r in out:
        print(f"{r['contrast'][:55]:55s} rep {100*r['reported_diff']:+5.1f} [{100*r['reported_lo']:+.0f},{100*r['reported_hi']:+.0f}] "
              f"{r['reported_wl']} p={r['reported_p']:.4f} | strict {100*r['strict_diff']:+5.1f} "
              f"[{100*r['strict_lo']:+.0f},{100*r['strict_hi']:+.0f}] {r['strict_wl']} p={r['strict_p']:.4f}")


if __name__ == "__main__":
    main()
