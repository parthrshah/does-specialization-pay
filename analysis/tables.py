"""LaTeX tables for the paper, generated from the result files (never typed by hand).

Writes paper/tables/tab_main.tex and paper/tables/tab_mech.tex.
"""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
P2 = ROOT / "part2_travelplanner/results/main"
P1 = ROOT / "results/part1"
TP1 = ROOT / "part1_tripmate/experiments/results/results_regraded.csv"
OUT = ROOT / "paper/tables"
RNG = np.random.default_rng(0)


def rows(p):
    return list(csv.DictReader(open(p, newline="", encoding="utf-8")))


def pval(p):
    p = float(p)
    if p < 0.001:
        return "$<$0.001"
    return f"{p:.3f}"


def sign_test(diffs):
    pos, neg = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
    n = pos + neg
    if n == 0:
        return 1.0
    k = min(pos, neg)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def main_table():
    s = rows(P2 / "summary_overall.csv")
    con = rows(P2 / "planned_contrasts_vs_single.csv")
    cq = rows(P2 / "cost_quality.csv")
    names = {"single": "Single + self-refine", "sequential": "Sequential team", "supervisor": "Supervisor hub",
             "supervisor_verify": "Supervisor + LLM verifier", "pipeline": "Pipeline (5 agents)",
             "hub": "Supervisor hub"}
    lines = [r"\begin{table}[t]", r"\centering\small", r"\setlength{\tabcolsep}{3.8pt}",
             r"\caption{\textbf{Main results at equal compute.} Pass = TravelPlanner final pass (all 8 commonsense and "
             r"all applicable hard constraints) or TripMate valid plan (every check). $\Delta$ = design minus single "
             r"agent; TravelPlanner $p$: exact McNemar, Holm over 3 contrasts (pre-specified); TripMate $p$: exact sign "
             r"test over the 15 tasks (mean of 2 repeats). Tokens include hidden reasoning; cost is relative to the "
             r"single agent on the same model. \dag\ post hoc, output caps $\times3$.}",
             r"\label{tab:main}",
             r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
             r"Model & Design & Pass (95\% CI) & $\Delta$ (pts) & $p$ & Tokens / plan & Cost $\times$ \\", r"\midrule",
             r"\multicolumn{7}{@{}l}{\textit{Part 2: TravelPlanner, 180 validation queries, 250k-token cap}} \\"]
    for mk, ml in (("claude-haiku-5-5", "Claude Haiku 5.5"), ("claude-sonnet-5-5", "Claude Sonnet 5.5")):
        first = True
        for cond in ("single", "sequential", "supervisor", "supervisor_verify"):
            r = next(x for x in s if mk in x["model"] and x["condition"] == cond)
            c = next((x for x in con if mk in x["model"] and x["condition"] == cond), None)
            q = next(x for x in cq if mk in x["model"] and x["condition"] == cond)
            fp, lo, hi = (100 * float(r[k]) for k in ("final_pass", "fpr_ci_low", "fpr_ci_high"))
            delta = "--" if c is None else f"{100 * float(c['fpr_diff']):+.1f}"
            p = "--" if c is None else pval(c["mcnemar_p_holm"])
            lines.append(f"{ml if first else ''} & {names[cond]} & {fp:.1f} ({lo:.1f}--{hi:.1f}) & {delta} & {p} & "
                         f"{float(r['tokens_mean']) / 1000:.0f}k & {float(q['cost_vs_single']):.2f} \\\\")
            first = False
        lines.append(r"\addlinespace")
    lines.append(r"\multicolumn{7}{@{}l}{\textit{Part 1: TripMate, 15 trips $\times$ 2 repeats, budget 1.25$\times$ "
                 r"the pipeline's tokens}} \\")
    tm = [r for r in rows(TP1) if r["status"] == "ok"]
    for mk, exp, ml in (("llama8b", "rq1", "Llama 3.1 8B"), ("llama70b", "rq1", "Llama 3.3 70B"),
                        ("haiku", "rq1", "Claude Haiku 5.5"), ("haiku", "rq1L", "Claude Haiku 5.5\\dag")):
        cells = defaultdict(list)
        for r in tm:
            if r["model_key"] == mk and r["experiment"] == exp:
                cells[r["condition"]].append(r)
        if "single" not in cells:
            continue

        def task_means(d):
            acc = defaultdict(list)
            for r in cells[d]:
                acc[r["task_id"]].append(int(r["valid_plan"]))
            return {t: np.mean(v) for t, v in acc.items()}
        base = task_means("single")
        cost_single = np.mean([float(r["cost_usd"] or 0) for r in cells["single"]])
        first = True
        for d in ("single", "pipeline", "hub"):
            if d not in cells:
                continue
            rs = cells[d]
            k, n = sum(int(r["valid_plan"]) for r in rs), len(rs)
            lo, hi = wilson(k, n)
            if d == "single":
                delta, p = "--", "--"
            else:
                tm_ = task_means(d)
                diffs = [tm_[t] - base[t] for t in sorted(set(tm_) & set(base))]
                delta, p = f"{100 * np.mean(diffs):+.1f}", pval(sign_test(diffs))
            cost = np.mean([float(r["cost_usd"] or 0) for r in rs]) / cost_single if cost_single else float("nan")
            label = {"single": "Single + self-revision", "pipeline": "Pipeline (5 agents)", "hub": "Supervisor hub"}[d]
            lines.append(f"{ml if first else ''} & {label} & {100 * k / n:.1f} ({100 * lo:.1f}--{100 * hi:.1f}) & "
                         f"{delta} & {p} & {np.mean([int(r['tokens_total']) for r in rs]) / 1000:.1f}k & {cost:.2f} \\\\")
            first = False
        lines.append(r"\addlinespace")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def mech_table():
    s = rows(P1 / "design_summary.csv")
    rq5 = rows(P1 / "rq5_summary.csv") if (P1 / "rq5_summary.csv").exists() else []
    tm = [r for r in rows(TP1) if r["status"] == "ok"]

    def cell(model, design, exp_rows=None):
        if exp_rows is not None:
            rs = [r for r in exp_rows if r["condition"] == design and r["tier"] in ("medium", "hard")]
            if not rs:
                return "--", "--"
            return (f"{100 * np.mean([int(r['valid_plan']) for r in rs]):.0f}",
                    f"{np.mean([int(r['tokens_total']) for r in rs]) / 1000:.1f}k")
        r = next((x for x in s if x["model"] == model and x["design"] == design), None)
        if r is None or r["valid_mh"] in ("", "nan") or int(r["runs_mh"] or 0) == 0:
            return "--", "--"
        return f"{100 * float(r['valid_mh']):.0f}", f"{float(r['tokens_mh']) / 1000:.1f}k"

    designs = [("pipeline", "Pipeline"), ("single", "Single 1.25$\\times$"), ("single_2.5x", "Single 2.5$\\times$"),
               ("single_5x", "Single 5$\\times$"), ("single_dbd", "Single, day by day")]
    lines = [r"\begin{table}[t]", r"\centering\small", r"\setlength{\tabcolsep}{3.5pt}",
             r"\caption{\textbf{What closes the gap (TripMate, medium and hard trips).} Valid plans (\%) and mean tokens "
             r"per run; 10 trips $\times$ 2 repeats per cell (RQ1/RQ4), 12 new trips $\times$ 2 repeats (RQ5, caps "
             r"$\times3$). Budget arms give the single agent 2.5$\times$ or 5$\times$ the pipeline's tokens (Haiku: "
             r"5$\times$ only); day by day keeps the 1.25$\times$ rule. \dag\ post hoc, output caps $\times3$.}",
             r"\label{tab:mech}",
             r"\begin{tabular}{@{}l" + "rr" * len(designs) + r"@{}}", r"\toprule",
             " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{lab}}}" for _, lab in designs) + r" \\",
             "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(designs))),
             "Model & " + " & ".join(["valid & tokens"] * len(designs)) + r" \\", r"\midrule",
             r"\multicolumn{" + str(1 + 2 * len(designs)) + r"}{@{}l}{\textit{RQ1 + RQ4: the 15 original trips}} \\"]
    for mk, ml in (("llama8b", "Llama 3.1 8B"), ("haiku", "Claude Haiku 5.5")):
        cells = [x for d, _ in designs for x in cell(mk, d)]
        lines.append(f"{ml} & " + " & ".join(cells) + r" \\")
    rl = [r for r in tm if r["experiment"] == "rq1L"]
    if rl:
        cells = [x for d, _ in designs for x in cell("haiku", d, rl)]
        lines.append(r"Claude Haiku 5.5\dag & " + " & ".join(cells) + r" \\")
    if rq5:
        lines += [r"\addlinespace", r"\multicolumn{" + str(1 + 2 * len(designs)) +
                  r"}{@{}l}{\textit{RQ5: 12 new held-out trips, caps $\times3$}} \\"]
        for mk, ml in (("haiku", "Claude Haiku 5.5"),):
            got = {r["design"]: r for r in rq5 if r["model"] == mk}
            if not got:
                continue
            cells = []
            for d, _ in designs:
                r = got.get(d)
                cells += ([f"{100 * float(r['valid']):.0f}", f"{float(r['tokens']) / 1000:.1f}k"] if r else ["--", "--"])
            lines.append(f"{ml} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def appendix_tables():
    out = []
    names = {"single": "Single + self-refine", "sequential": "Sequential", "supervisor": "Supervisor hub",
             "supervisor_verify": "Supervisor + verifier"}
    # trip length (exploratory)
    d = rows(P2 / "summary_by_days.csv")
    out += [r"\begin{table}[h]", r"\centering\small", r"\caption{\textbf{TravelPlanner final pass by trip length} "
            r"(exploratory, not pre-specified; 60 queries per cell).}", r"\label{tab:days}",
            r"\begin{tabular}{@{}llrrr@{}}", r"\toprule", r"Model & Design & 3 days & 5 days & 7 days \\", r"\midrule"]
    for mk, ml in (("claude-haiku-5-5", "Haiku 5.5"), ("claude-sonnet-5-5", "Sonnet 5.5")):
        for i, c in enumerate(("single", "sequential", "supervisor", "supervisor_verify")):
            vals = []
            for days in ("3", "5", "7"):
                r = next(x for x in d if mk in x["model"] and x["condition"] == c and x["days"] == days)
                vals.append(f"{100 * float(r['final_pass']):.0f}\\%")
            out.append(f"{ml if i == 0 else ''} & {names[c]} & " + " & ".join(vals) + r" \\")
        out.append(r"\addlinespace")
    out[-1] = r"\bottomrule"
    out += [r"\end{tabular}", r"\end{table}", ""]
    # separate caps
    q = rows(ROOT / "part2_travelplanner/results/anytime/quality_by_cap.csv")
    out += [r"\begin{table}[h]", r"\centering\small", r"\caption{\textbf{TravelPlanner at separate token caps} "
            r"(Claude Haiku 5.5, the 36 pilot queries; final pass, mean tokens used).}", r"\label{tab:caps}",
            r"\begin{tabular}{@{}lrrr@{}}", r"\toprule", r"Design & 40k cap & 80k cap & 160k cap \\", r"\midrule"]
    for c in ("single", "sequential", "supervisor", "supervisor_verify"):
        vals = []
        for cap in ("40000", "80000", "160000"):
            r = next((x for x in q if x["condition"] == c and x["cap"] == cap), None)
            vals.append("--" if r is None else
                        f"{100 * float(r['final_pass']):.0f}\\% \\,({float(r['tokens_mean']) / 1000:.0f}k, n={r['n']})")
        out.append(f"{names[c]} & " + " & ".join(vals) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    # variance
    vf = ROOT / "part2_travelplanner/results/variance/variance.csv"
    if vf.exists():
        v = rows(vf)
        out += [r"\begin{table}[h]", r"\centering\small", r"\caption{\textbf{Run-to-run variance} (Claude Haiku 5.5, "
                r"18 queries $\times$ 3 repeats; Claude 5.5 accepts no temperature).}", r"\label{tab:variance}",
                r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
                r"Design & Queries & Same pass/fail in all repeats & Within-query SD of constraint sat. & Token CV \\",
                r"\midrule"]
        for r in v:
            out.append(f"{names.get(r['condition'], r['condition'])} & {r['queries']} & "
                       f"{100 * float(r['final_pass_agreement']):.0f}\\% & {float(r['micro_within_sd_mean']):.3f} & "
                       f"{float(r['token_cv_mean']):.2f} \\\\")
        out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(out)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tab_main.tex").write_text(main_table() + "\n", encoding="utf-8")
    (OUT / "tab_mech.tex").write_text(mech_table() + "\n", encoding="utf-8")
    appendix = appendix_tables()
    (OUT / "tab_appendix.tex").write_text(appendix + "\n", encoding="utf-8")
    # the separate-cap table alone (used in the paper's appendix; the others live in the repository)
    import re as _re
    caps = _re.search(r"\\begin\{table\}\[h\](?:(?!\\end\{table\}).)*?label\{tab:caps\}.*?\\end\{table\}", appendix, _re.S)
    (OUT / "tab_caps.tex").write_text((caps.group(0).replace("\\begin{table}[h]", "\\begin{table}[!h]") if caps else "")
                                      + "\n", encoding="utf-8")
    print((OUT / "tab_main.tex").read_text()[-1800:])
    print((OUT / "tab_mech.tex").read_text())
