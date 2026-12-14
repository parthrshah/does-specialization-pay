"""
analysis/journal_tables.py
==========================
Writes paper/journal/numbers.tex (every in-text number of the journal version as a macro, used as
\\num{key}) and paper/journal/tables/*.tex. Reads results/journal/*.csv and results/part1/*.csv only,
so no number in the manuscript is typed by hand.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import journal_stats as js  # noqa: E402

J = ROOT / "results" / "journal"
P1R = ROOT / "results" / "part1"
TAB = ROOT / "paper" / "journal" / "tables"
NUMF = ROOT / "paper" / "journal" / "numbers.tex"
M: dict = {}


def rows(p):
    return list(csv.DictReader(open(p, newline="", encoding="utf-8")))


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def pct(x, d=0):
    return f"{100 * f(x):.{d}f}"


def sgn(x, d=1):
    v = round(100 * f(x), d)
    if v == 0:
        v = 0.0
    s = f"{v:+.{d}f}"
    return f"${s[0]}${s[1:]}" if s[0] == "+" else f"$-${s[1:]}"


def pval(p):
    p = f(p)
    if p < 0.001:
        return "$<$0.001"
    if p > 0.994:
        return "1.00"
    return f"{p:.3f}"


def ci(lo, hi, d=0, signed=False):
    if signed:
        return f"{sgn(lo, d)} to {sgn(hi, d)}"
    return f"{pct(lo, d)}--{pct(hi, d)}"


def k(x):
    return f"{f(x) / 1000:.1f}k"


CKEY = {"decomposition main effect": "dec", "roles main effect": "roles", "interaction": "int",
        "single_dbd - single": "dbd_single", "pipeline_dbd - pipeline": "pdbd_pipe",
        "pipeline - single": "pipe_single", "pipeline_dbd - single_dbd": "pdbd_dbd",
        "single_dbd - single_emph": "dbd_emph", "single_emph - single": "emph_single",
        "single_restate - single": "rest_single", "single_dbd - single_restate": "dbd_rest"}
ARM_NAME = {"single": "Single agent, one call", "single_emph": "\\quad + EVERY-day line (control)",
            "single_restate": "\\quad + rules restated (control)", "single_dbd": "Single agent, day by day",
            "pipeline": "Team (5 agents), one call", "pipeline_dbd": "Team (5 agents), day by day"}


def peq(p):
    """'$p=0.012$' or '$p<0.001$' for use in running text."""
    v = float(p)
    return "$p<0.001$" if v < 0.0005 else f"$p={v:.3f}$" if v < 0.9995 else "$p=1.00$"


def contrast_macros(prefix, r):
    M[prefix] = sgn(r["diff"])
    M[prefix + "_0"] = sgn(r["diff"], 0)
    M[prefix + "_ci"] = ci(r["lo"], r["hi"], 1, True)
    M[prefix + "_ci0"] = ci(r["lo"], r["hi"], 0, True)
    M[prefix + "_ci90"] = ci(r["lo90"], r["hi90"], 1, True)
    M[prefix + "_wl"] = f"{r['better']}--{r['worse']}"
    M[prefix + "_b"], M[prefix + "_w"], M[prefix + "_t"] = r["better"], r["worse"], r["ties"]
    M[prefix + "_p"], M[prefix + "_pe"] = pval(r["p"]), peq(r["p"])
    if r.get("perm_p") not in (None, ""):
        M[prefix + "_perm"], M[prefix + "_perme"] = pval(r["perm_p"]), peq(r["perm_p"])
    if r.get("holm") not in (None, ""):
        M[prefix + "_holm"], M[prefix + "_holme"] = pval(r["holm"]), peq(r["holm"])
    if r.get("p_one_sided") not in (None, ""):
        M[prefix + "_p1"], M[prefix + "_p1e"] = pval(r["p_one_sided"]), peq(r["p_one_sided"])


def numbers():
    num = json.loads((J / "numbers.json").read_text())
    arms = rows(J / "factorial_arms.csv")
    for r in arms:
        key = f"f_{r['set']}_{r['grader']}_{r['arm']}"
        M[key] = pct(r["valid"])
        M[key + "_ci"] = ci(r["lo"], r["hi"])
        if r["grader"] == "g0":
            M[f"ft_{r['set']}_{r['arm']}"] = k(r["tokens"])
            M[f"fc_{r['set']}_{r['arm']}"] = f"{f(r['calls']):.1f}"
            M[f"fn_{r['set']}_{r['arm']}"] = r["runs"]
            M[f"ftr_{r['set']}_{r['arm']}"] = r["truncated"]
    for r in rows(J / "factorial_contrasts.csv"):
        contrast_macros(f"c_{r['set']}_{r['grader']}_{CKEY[r['contrast']]}", r)
    # token ratio day-by-day vs pipeline on the long trips
    for s in ("rq6", "rq6b", "pooled"):
        a = {r["arm"]: f(r["tokens"]) for r in arms if r["set"] == s and r["grader"] == "g0"}
        if a:
            M[f"ratio_{s}_dbd_pipe"] = f"{a['single_dbd'] / a['pipeline']:.2f}"
            M[f"ratio_{s}_pdbd_pipe"] = f"{a['pipeline_dbd'] / a['pipeline']:.2f}"
    ch_all = rows(J / "chunk_arms.csv")
    PRE = {"orig": "k", "rep": "kr", "pooled": "kp"}
    for r in ch_all:
        a, pre = r["arm"], PRE[r["scope"]]
        for g in ("g0", "g1", "g2", "g3", "ordinary", "last"):
            M[f"{pre}_{a}_{g}"] = pct(r[g], 1 if g in ("ordinary",) else 0)
        for g in ("g0", "g1"):
            M[f"{pre}_{a}_{g}_ci"] = ci(r[g + "_lo"], r[g + "_hi"])
        M[f"{pre}_{a}_tok"], M[f"{pre}_{a}_calls"] = k(r["tokens"]), f"{f(r['calls']):.1f}"
        M[f"{pre}_{a}_cents"] = f"{100 * f(r['cost']):.2f}"
        M[f"{pre}_{a}_trunc"], M[f"{pre}_{a}_runs"] = r["truncated"], r["runs"]
    for r in rows(J / "chunk_contrasts.csv"):
        a, b = r["contrast"].split(" - ")
        contrast_macros(f"{PRE[r['scope']]}c_{r['grader']}_{a.replace('single_', '')}_"
                        f"{b.replace('single_', '') if b != 'single' else 'one'}", r)
    for scope, pre in PRE.items():
        base = {r["arm"]: r for r in ch_all if r["scope"] == scope}
        if "single" in base and "single_kall" in base:
            for g in ("g0", "g1"):
                M[f"{pre}_share_call_{g}"] = f"{100 * (f(base['single_kall'][g]) - f(base['single'][g])) / (f(base['single_dbd'][g]) - f(base['single'][g])):.0f}"
            M[f"{pre}_tokratio_kall_single"] = f"{f(base['single_kall']['tokens']) / f(base['single']['tokens']):.2f}"
            M[f"{pre}_tokratio_k1_dbd"] = f"{f(base['single_k1']['tokens']) / f(base['single_dbd']['tokens']):.2f}"
        if "single_conv" in base:
            M[f"{pre}_tokratio_conv_dbd"] = f"{f(base['single_conv']['tokens']) / f(base['single_dbd']['tokens']):.2f}"
    ch = [r for r in ch_all if r["scope"] == "orig"]
    for r in rows(J / "sonnet.csv"):
        a = "one" if r["arm"] == "single" else "dbd"
        for g in ("g0", "g1", "g2", "g3"):
            M[f"s_{a}_{g}"] = f"{r[g + '_k']}/{r['runs']}"
            M[f"s_{a}_{g}_pct"] = pct(r[g])
        M[f"s_{a}_ord"], M[f"s_{a}_ord_ci"] = pct(r["ordinary"], 1), ci(r["ord_lo"], r["ord_hi"])
        M[f"s_{a}_last"] = f"{r['last_ok']}/{r['last_n']}"
        M[f"s_{a}_last_pct"] = pct(f(r["last_ok"]) / f(r["last_n"]))
        M[f"s_{a}_tok"], M[f"s_{a}_calls"] = k(r["tokens"]), f"{f(r['calls']):.1f}"
        M[f"s_{a}_usd"] = f"{f(r['cost']):.2f}"
        M[f"s_{a}_trunc"] = r["truncated"]
    for r in rows(J / "retention_summary.csv"):
        key = f"r_{r['model']}_{'s' if r['scope'].startswith('short') else 'l'}_{r['family']}"
        M[key + "_ord"], M[key + "_last"] = pct(r["ordinary"], 1), pct(r["last"], 1)
        M[key + "_ord0"], M[key + "_last0"] = pct(r["ordinary"]), pct(r["last"])
        M[key + "_ordci"], M[key + "_lastci"] = ci(r["ord_lo"], r["ord_hi"]), ci(r["last_lo"], r["last_hi"])
        M[key + "_plans"], M[key + "_lastn"] = r["plans"], r["last_n"]
        M[key + "_a"], M[key + "_b"] = f"{f(r['miss_after_ok']):.3f}", f"{f(r['miss_after_miss']):.3f}"
        M[key + "_an"], M[key + "_bn"] = r["n_after_ok"], r["n_after_miss"]
    for r in rows(J / "retention_predictions.csv"):
        key = f"p_{'a' if '7-9' in r['test'] else 'b'}_{r['family']}"
        M[key + "_pred"], M[key + "_predci"] = pct(r["pred_markov"]), ci(r["pred_lo"], r["pred_hi"])
        M[key + "_indep"], M[key + "_obs"] = pct(r["pred_indep"]), pct(r["observed"])
        M[key + "_obsci"], M[key + "_n"], M[key + "_fit"] = ci(r["obs_lo"], r["obs_hi"]), r["test_plans"], r["fit_plans"]
        for par in ("pi1", "stay", "last_given_ok"):
            M[key + "_" + par] = f"{f(r['par_' + par]):.3f}"
    pr = rows(J / "retention_predictions.csv")
    if pr:
        M["p_mae_markov"] = f"{100 * sum(abs(f(r['pred_markov']) - f(r['observed'])) for r in pr) / len(pr):.1f}"
        M["p_mae_indep"] = f"{100 * sum(abs(f(r['pred_indep']) - f(r['observed'])) for r in pr) / len(pr):.1f}"
        M["p_inside"] = str(sum(1 for r in pr if f(r["obs_lo"]) <= f(r["pred_markov"]) <= f(r["obs_hi"])))
        M["p_n"] = str(len(pr))
    for r in rows(J / "dose_fit.csv"):
        key = f"d_{r['grader']}_{'haiku' if r['sample'].startswith('Claude') else 'all'}"
        M[key + "_slope"] = sgn(r["slope_per_day"])
        M[key + "_ci"] = ci(r["slope_lo"], r["slope_hi"], 1, True)
        M[key + "_trips"], M[key + "_rho"] = r["trips"], f"{f(r['spearman']):.2f}"
        for b in ("2-3", "4-6", "7-9", "10-14"):
            M[f"{key}_bin{b.replace('-', 'to')}"] = sgn(r[f"bin_{b}"], 0)
            M[f"{key}_n{b.replace('-', 'to')}"] = r[f"n_{b}"]
    # error propagation numbers (course-report analysis, results/part1/rq3_propagation.csv)
    q = rows(P1R / "rq3_propagation.csv")

    def prop(models, exp, verify):
        sel = [r for r in q if r["model"] in models and r["experiment"] == exp and str(r["verify"]) == str(verify)]
        return f"{sum(int(r['reached']) for r in sel)}/{sum(int(r['runs']) for r in sel)}"
    M["ck_open"] = prop(("haiku",), "rq3", 1)
    M["ck_closed_haiku"] = prop(("haiku",), "rq3L", 1)
    M["ck_closed_llama"] = prop(("llama70b", "llama8b"), "rq3v2", 1)
    M["ck_closed_llama_orig"] = prop(("llama70b", "llama8b"), "rq3", 1)
    for mk in ("llama70b", "llama8b", "haiku"):
        M[f"ck_none_{mk}"] = prop((mk,), "rq3", 0)
        sel = [r for r in q if r["model"] == mk and r["experiment"] == "rq3" and str(r["verify"]) == "0"]
        M[f"ck_none_{mk}_pct"] = pct(sum(int(r["reached"]) for r in sel) / sum(int(r["runs"]) for r in sel))
    M["ck_none_haiku_x3"] = prop(("haiku",), "rq3L", 0)
    # diagram numbers
    M["an_single_ord"], M["an_single_last"] = M["r_haiku_l_single_ord0"], M["r_haiku_l_single_last0"]
    M["an_dbd_ord"], M["an_dbd_last"] = M["r_haiku_l_chunked_ord0"], M["r_haiku_l_chunked_last0"]
    M["an_son_ord"] = M.get("r_sonnet_l_single_ord0", "?")
    M["an_son_last"] = M.get("r_sonnet_l_single_last0", "?")
    # counts and costs
    M["n_part1"] = f"{num['runs_total_part1']:,}"
    M["n_total"] = f"{num['runs_total_part1'] + 2439:,}"
    M["usd_part1"] = f"{num['cost_part1_total']:.2f}"
    NEW = ("rq6b", "rq7", "rq8", "rq9", "rq8b", "rq9b", "rq10", "rq11")
    for s in NEW:
        M[f"n_{s}"], M[f"usd_{s}"] = str(num.get(f"runs_{s}", 0)), f"{num.get(f'cost_{s}', 0):.2f}"
    M["usd_new"] = f"{sum(num.get(f'cost_{s}', 0) for s in NEW):.2f}"
    M["n_new"] = str(sum(num.get(f"runs_{s}", 0) for s in NEW))
    M["usd_amd8"] = f"{sum(num.get(f'cost_{s}', 0) for s in ('rq8b', 'rq9b', 'rq10', 'rq11')):.2f}"
    # runs above the 1.25x token rule
    runs = rows(J / "runs.csv")
    pipe6 = [f(r["tokens"]) for r in runs if r["set"] == "rq6" and r["design"] == "pipeline"]
    pipe_mean = sum(pipe6) / len(pipe6)
    M["pipe6_tok"] = k(pipe_mean)
    for a in ("single", "single_emph", "single_restate", "single_dbd", "single_k1", "single_k5", "single_k7",
              "single_kall", "single_conv", "pipeline_dbd"):
        rs = [r for r in runs if r["set"] in ("rq6", "rq8", "rq9") and r["design"] == a]
        if not rs:
            continue
        over = sum(1 for r in rs if r["budget"] not in ("", None) and f(r["tokens"]) > f(r["budget"]))
        M[f"ob_{a}"] = f"{over} of {len(rs)}"
        M[f"obn_{a}"] = str(over)
        M[f"tr_{a}"] = f"{(sum(f(r['tokens']) for r in rs) / len(rs)) / pipe_mean:.2f}"
    b6 = [f(r["budget"]) for r in runs if r["set"] == "rq6" and r["design"] == "single" and r["budget"] not in ("", None)]
    M["budget6_tok"] = k(sum(b6) / len(b6)) if b6 else "?"
    # reported grader vs the departure-exempt strict grader on the long trips
    lr = [r for r in runs if r["set"] in ("rq6", "rq6b", "rq8", "rq9", "rq8b", "rq9b", "rq11")]
    same = sum(1 for r in lr if r["g0"] == r["g3"])
    M["agree_g0_g3_long"], M["agree_g0_g3_long_n"] = f"{100 * same / len(lr):.1f}", f"{same} of {len(lr)}"
    same1 = sum(1 for r in lr if r["g0"] == r["g1"])
    M["agree_g0_g1_long"] = f"{100 * same1 / len(lr):.1f}"
    allr = rows(J / "runs.csv")
    ch1 = sum(1 for r in allr if r["g0"] != r["g1"])
    M["n_changed_g1"], M["pct_changed_g1"] = f"{ch1:,}", f"{100 * ch1 / len(allr):.1f}"
    for r in rows(J / "judge_lastday.csv"):
        M[f"jl_{r['pattern']}_n"] = r["plans"]
        M[f"jl_{r['pattern']}_true"], M[f"jl_{r['pattern']}_false"] = r["judge_daily_rule_met"], r["judge_daily_rule_unmet"]
    for r in rows(J / "rq2_rounds.csv"):
        M[f"rq2_{r['max_rounds']}_valid"] = f"{r['valid']} of {r['runs']}"
        M[f"rq2_{r['max_rounds']}_tok"] = k(r["tokens"])
    # failure types on the 24 long trips (Haiku): which check fails
    for a in ("single", "single_emph", "single_restate", "pipeline", "single_dbd", "pipeline_dbd"):
        rs = [r for r in allr if r["set"] in ("rq6", "rq6b") and r["design"] == a]
        for g, col in (("g0", "fail_g0"), ("g1", "fail_g1")):
            bad = [r for r in rs if r[g] == "0"]
            M[f"ftp_{a}_{g}_fail"] = str(len(bad))
            M[f"ftp_{a}_{g}_daily"] = str(sum(1 for r in bad if "daily:" in r[col]))
            M[f"ftp_{a}_{g}_days"] = str(sum(1 for r in bad if "days" in [x for x in r[col].split(";")]))
            M[f"ftp_{a}_{g}_runs"] = str(len(rs))
    rs = [r for r in allr if r["set"] == "rq11"]
    bad = [r for r in rs if r["g1"] == "0"]
    M["ftl_g1_fail"], M["ftl_runs"] = str(len(bad)), str(len(rs))
    M["ftl_g1_days"] = str(sum(1 for r in bad if "days" in r["fail_g1"].split(";")))
    M["ftl_g1_daily"] = str(sum(1 for r in bad if "daily:" in r["fail_g1"]))
    son = [r for r in allr if r["model"] == "sonnet_x3" and r["set"] in ("rq7", "rq10")]
    def _mt(design, pred=lambda r: True):
        v = [f(r["tokens"]) for r in son if r["design"] == design and pred(r)]
        return sum(v) / len(v) if v else float("nan")
    o12 = lambda r: int(r["task_id"][1:]) <= 12  # noqa: E731
    if son:
        M["sk_tokratio_kall_single"] = f"{_mt('single_kall', o12) / _mt('single', o12):.2f}"
        M["sf_days_fail_pdbd"] = str(sum(1 for r in son if r["design"] == "pipeline_dbd" and r["g0"] == "0"))
    # RQ11: departure-day sentence
    for r in rows(J / "lastday_arms.csv"):
        a = r["arm"].replace("single_", "") if r["arm"] != "single" else "one"
        for g in ("g0", "g1", "g3"):
            M[f"ld_{a}_{g}"], M[f"ld_{a}_{g}_ci"] = pct(r[g]), ci(r[g + "_lo"], r[g + "_hi"])
        M[f"ld_{a}_ord"], M[f"ld_{a}_last"] = pct(r["ordinary"], 1), pct(r["last"], 1)
        M[f"ld_{a}_ord_0"], M[f"ld_{a}_last_0"] = pct(r["ordinary"]), pct(r["last"])
        M[f"ld_{a}_ord_ci"], M[f"ld_{a}_last_ci"] = ci(r["ord_lo"], r["ord_hi"]), ci(r["last_lo"], r["last_hi"])
        M[f"ld_{a}_tok"], M[f"ld_{a}_runs"], M[f"ld_{a}_lastn"] = k(r["tokens"]), r["runs"], r["last_n"]
    for r in rows(J / "lastday_contrasts.csv"):
        a, b = [x.replace("single_", "") if x != "single" else "one" for x in r["contrast"].split(" - ")]
        contrast_macros(f"ldc_{r['grader']}_{a}_{b}", r)
    # RQ10: Sonnet factorial
    SK = {"decomposition main effect": "dec", "roles main effect": "roles", "interaction": "int",
          "single_dbd - single": "dbd_single", "pipeline_dbd - pipeline": "pdbd_pipe", "pipeline - single": "pipe_single",
          "pipeline_dbd - single_dbd": "pdbd_dbd", "single_kall - single": "kall_single",
          "single_dbd - single_kall": "dbd_kall"}
    for r in rows(J / "sonnet_arms.csv"):
        key = f"sf_{r['scope']}_{r['grader']}_{r['arm']}"
        M[key], M[key + "_k"], M[key + "_ci"] = pct(r["valid"]), f"{r['k']}/{r['runs']}", ci(r["lo"], r["hi"])
        if r["grader"] == "g0":
            base_ = f"sf_{r['scope']}_{r['arm']}"
            M[base_ + "_tok"], M[base_ + "_usd"], M[base_ + "_runs"] = k(r["tokens"]), f"{f(r['cost']):.2f}", r["runs"]
            M[base_ + "_calls"], M[base_ + "_trunc"] = f"{f(r['calls']):.1f}", r["truncated"]
            if r.get("last_n") not in (None, "", "0"):
                M[base_ + "_ord"] = pct(r["ordinary"], 1)
                M[base_ + "_last"] = f"{r['last_ok']}/{r['last_n']}"
                M[base_ + "_last_pct"] = pct(f(r["last_ok"]) / f(r["last_n"]))
    for r in rows(J / "sonnet_contrasts.csv"):
        contrast_macros(f"sc_{r['scope']}_{r['grader']}_{SK[r['contrast']]}", r)
    # what a missed day looks like
    for r in rows(J / "lastday_anatomy.csv"):
        key = f"am_{r['group']}_{r['family']}_{'last' if r['day'] == 'last' else 'ord'}"
        M[key + "_days"], M[key + "_miss"], M[key + "_meal"] = r["days"], r["missing_rule"], r["missing_with_meal"]
        M[key + "_pct"] = pct(r["share_with_meal"]) if r["missing_rule"] != "0" else "--"
        M[key + "_wmiss"] = f"{f(r['median_words_missing']):.0f}" if r["missing_rule"] != "0" else "--"
        M[key + "_wok"] = f"{f(r['median_words_ok']):.0f}"
    M["n_days"], M["n_dayplans"] = f"{num['day_observations']:,}", f"{num['plans_with_daily_rule']:,}"
    M["mismatch"] = str(num["grade_mismatch_vs_recorded"])


# ------------------------------------------------------------------ tables
def w(name, lines):
    """Write a table; every tabular is shrunk to the text width if (and only if) it is wider."""
    TAB.mkdir(parents=True, exist_ok=True)
    out = []
    for ln in lines:
        if ln.startswith(r"\begin{tabular}"):
            out.append(r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%")
            out.append(ln)
        elif ln.startswith(r"\end{tabular}"):
            out.append(ln + "}")
        else:
            out.append(ln)
    (TAB / name).write_text("\n".join(out) + "\n", encoding="utf-8")


def tab_factorial():
    arms = rows(J / "factorial_arms.csv")
    get = lambda s, g, a: next((r for r in arms if r["set"] == s and r["grader"] == g and r["arm"] == a), None)  # noqa: E731
    L = [r"\begin{table}[t]", r"\centering\small", r"\setlength{\tabcolsep}{4pt}",
         r"\caption{\textbf{Roles $\times$ decomposition on long trips: original experiment (RQ6), direct replication "
         r"on 12 new trips (RQ6b) and pooled.} Valid plans in \% with Wilson 95\% intervals (36 runs per arm and "
         r"experiment; Claude Haiku~5.5, output caps $\times3$). Reported grader unless marked strict.}",
         r"\label{tab:factorial}", r"\begin{tabular}{@{}lccccrr@{}}", r"\toprule",
         r"Arm & RQ6 & RQ6b & Pooled & Pooled, strict & Tokens & Calls \\", r"\midrule"]
    for a in ("single", "single_emph", "single_restate", "single_dbd", "pipeline", "pipeline_dbd"):
        cells = []
        for s, g in (("rq6", "g0"), ("rq6b", "g0"), ("pooled", "g0"), ("pooled", "g1")):
            r = get(s, g, a)
            cells.append(f"{pct(r['valid'])} ({ci(r['lo'], r['hi'])})" if r else "--")
        r = get("pooled", "g0", a) or get("rq6", "g0", a)
        L.append(f"{ARM_NAME[a]} & " + " & ".join(cells) + f" & {k(r['tokens'])} & {f(r['calls']):.1f} \\\\")
        if a in ("single_restate", "single_dbd"):
            L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    w("tab_factorial.tex", L)

    cons = rows(J / "factorial_contrasts.csv")
    cget = lambda s, name, g="g0": next((r for r in cons if r["set"] == s and r["grader"] == g and r["contrast"] == name), None)  # noqa: E731
    names = [("decomposition main effect", "Decomposition main effect (H6a / R6a)"),
             ("roles main effect", "Roles main effect (H6b / R6b)"),
             ("interaction", "Interaction (H6c)"),
             ("pipeline_dbd - single_dbd", "Team $-$ single, both day by day (R6c)"),
             ("single_dbd - single", "Day by day $-$ one call, single agent"),
             ("pipeline_dbd - pipeline", "Day by day $-$ one call, team"),
             ("pipeline - single", "Team $-$ single, both one call"),
             ("single_emph - single", "EVERY-day line $-$ plain one call"),
             ("single_restate - single", "Rules restated $-$ plain one call"),
             ("single_dbd - single_emph", "Day by day $-$ EVERY-day line"),
             ("single_dbd - single_restate", "Day by day $-$ rules restated")]
    L = [r"\begin{table}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\caption{\textbf{Factorial contrasts} (points; unit: trip; paired bootstrap 95\% CI; trips better--worse; "
         r"exact sign test). The first three rows of each experiment form its confirmatory family (Holm-adjusted "
         r"$p$ in parentheses). In RQ6b the fourth row replaces the interaction as the third confirmatory test and "
         r"is one-sided, as fixed in Amendment~6.}",
         r"\label{tab:contrasts}", r"\begin{tabular}{@{}lrcrrcrrc@{}}", r"\toprule",
         r" & \multicolumn{3}{c}{\textbf{RQ6} (12 trips)} & \multicolumn{3}{c}{\textbf{RQ6b} (12 new trips)} & "
         r"\multicolumn{2}{c}{\textbf{Pooled} (24 trips)} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-9}",
         r"Contrast & $\Delta$ [95\% CI] & W--L & $p$ & $\Delta$ [95\% CI] & W--L & $p$ & $\Delta$ [95\% CI] & W--L \\",
         r"\midrule"]

    def cell(r, with_p=True, holm_ok=True):
        if not r:
            return ["--", "--", "--"] if with_p else ["--", "--"]
        d = f"{sgn(r['diff'], 0)} [{sgn(r['lo'], 0)}, {sgn(r['hi'], 0)}]"
        out = [d, f"{r['better']}--{r['worse']}"]
        if with_p:
            p = pval(r.get("p_one_sided") or r["p"]) if r.get("p_one_sided") not in (None, "") else pval(r["p"])
            if holm_ok and r.get("holm") not in (None, ""):
                p += f" ({pval(r['holm'])})"
            out.append(p)
        return out
    for i, (name, label) in enumerate(names):
        r6, rb, rp = cget("rq6", name), cget("rq6b", name), cget("pooled", name)
        c6 = cell(r6)
        cb = cell(rb)
        cp = cell(rp, with_p=False)
        L.append(f"{label} & " + " & ".join(c6 + cb + cp) + r" \\")
        if i in (3, 6):
            L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    w("tab_contrasts.tex", L)


def tab_retention():
    s = rows(J / "retention_summary.csv")
    groups = [("Llama 3.1 8B, 7--9 days", "llama8b", "short", ["single", "team", "chunked"]),
              ("Llama 3.3 70B, 7--9 days", "llama70b", "short", ["single", "team"]),
              ("Claude Haiku 5.5, 7--9 days", "haiku", "short", ["single", "team", "chunked"]),
              ("Claude Haiku 5.5, 10--14 days", "haiku", "long", ["single", "emph", "restate", "team", "chunked"]),
              ("Claude Sonnet 5.5, 10--14 days", "sonnet", "long", ["single", "team", "chunked"])]
    fam = {"single": "Single agent, one call", "team": "Team, one call", "emph": "Single + EVERY-day line",
           "restate": "Single + rules restated", "chunked": "Day by day (3 days per call)"}
    L = [r"\begin{table}[t]", r"\centering\small", r"\setlength{\tabcolsep}{4pt}",
         r"\caption{\textbf{Where the daily rule is lost.} Share of written days that state the trip's daily food "
         r"rule, for ordinary days and for the last (departure) day, with 95\% bootstrap intervals over trips; and the "
         r"probability that an ordinary day misses the rule given that the previous day in the same call stated it "
         r"($a$) or missed it ($b$). Exploratory analysis of every saved plan whose trip has a daily rule.}",
         r"\label{tab:retention}", r"\begin{tabular}{@{}llrccrr@{}}", r"\toprule",
         r"Model, trip length & Design & Plans & Ordinary days (\%) & Last day (\%) & $a$ & $b$ \\", r"\midrule"]
    for title, m, scope, fams in groups:
        first = True
        for fa in fams:
            r = next((x for x in s if x["model"] == m and x["scope"].startswith(scope) and x["family"] == fa), None)
            if not r:
                continue
            b = f"{f(r['miss_after_miss']):.2f}" if int(r["n_after_miss"]) >= 5 else "--"
            L.append(f"{title if first else ''} & {fam[fa]} & {r['plans']} & {pct(r['ordinary'], 1)} ({ci(r['ord_lo'], r['ord_hi'])}) & "
                     f"{pct(r['last'], 1)} ({ci(r['last_lo'], r['last_hi'])}) & {f(r['miss_after_ok']):.2f} & {b} \\\\")
            first = False
        L.append(r"\addlinespace")
    L[-1] = r"\bottomrule"
    L += [r"\end{tabular}", r"\end{table}"]
    w("tab_retention.tex", L)


def tab_chunks():
    allc = rows(J / "chunk_arms.csv")
    scope = "pooled" if any(r["scope"] == "pooled" for r in allc) else "orig"
    ch = [r for r in allc if r["scope"] == scope]
    n_tr = ch[0]["trips"] if ch else "12"
    L = [r"\begin{table}[t]", r"\centering\small", r"\setlength{\tabcolsep}{4pt}",
         r"\caption{\textbf{How small must the writing unit be, and is the context reset needed? (RQ8, RQ9 and their "
         r"replications).} Single agent on the " + str(n_tr) + r" long trips (Claude Haiku~5.5, 3 repeats per trip and "
         r"arm). Every day-by-day arm starts with one skeleton call. In the one-conversation arm all calls form one "
         r"conversation, so the tool data and every earlier day stay in context. Valid plans with Wilson 95\% intervals; "
         r"day-level compliance as in Table~\ref{tab:retention}.}",
         r"\label{tab:chunks}", r"\begin{tabular}{@{}lrrrccrr@{}}", r"\toprule",
         r"Days written per call & Runs & Calls & Tokens & Valid, reported (\%) & Valid, strict (\%) & Ordinary days & Last day \\",
         r"\midrule"]
    order = ["single_k1", "single_dbd", "single_k5", "single_k7", "single_kall", "single_conv", "single"]
    lab = {"single_k1": "1", "single_dbd": "3", "single_k5": "5", "single_k7": "7",
           "single_kall": "all days in one call", "single": "whole plan in one call (+ revision)",
           "single_conv": "3, one conversation, no reset"}
    for a in order:
        r = next((x for x in ch if x["arm"] == a), None)
        if not r:
            continue
        if a in ("single", "single_conv"):
            L.append(r"\addlinespace")
        L.append(f"{lab[a]} & {r['runs']} & {f(r['calls']):.1f} & {k(r['tokens'])} & {pct(r['g0'])} ({ci(r['g0_lo'], r['g0_hi'])}) & "
                 f"{pct(r['g1'])} ({ci(r['g1_lo'], r['g1_hi'])}) & {pct(r['ordinary'], 1)}\\% & {pct(r['last'])}\\% \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    w("tab_chunks.tex", L)


def tab_sonnet():
    arms = rows(J / "sonnet_arms.csv")
    cons = rows(J / "sonnet_contrasts.csv")
    if not arms:
        return
    name = {"single": "Single agent, one call", "single_dbd": "Single agent, day by day",
            "pipeline": "Team (5 agents), one call", "pipeline_dbd": "Team (5 agents), day by day",
            "single_kall": "Single agent, skeleton then all days"}
    L = [r"\begin{table}[t]", r"\centering\small", r"\setlength{\tabcolsep}{4pt}",
         r"\caption{\textbf{Roles $\times$ decomposition on Claude Sonnet~5.5 (RQ10; 24 long trips, one run per trip and "
         r"arm).} Top: valid plans as count and \% (Wilson 95\% interval). The single-agent rows for trips L01--L12 are "
         r"the RQ7 runs; the all-days arm ran on L01--L12 only. Last day: plans whose last day states the daily rule. "
         r"Bottom: contrasts over the 24 trips in points with paired bootstrap 95\% intervals, trips better--worse and "
         r"the exact sign test (Holm-adjusted $p$ in parentheses for the confirmatory family S10a--S10c).}",
         r"\label{tab:sonnet}", r"\begin{tabular}{@{}lrllrrr@{}}", r"\toprule",
         r"Design & Runs & Valid, reported & Valid, strict & Last day & Tokens & USD \\", r"\midrule"]
    for a in ("single", "single_dbd", "pipeline", "pipeline_dbd", "single_kall"):
        sc = "all" if a != "single_kall" else "orig"
        r0 = next((x for x in arms if x["scope"] == sc and x["grader"] == "g0" and x["arm"] == a), None)
        r1 = next((x for x in arms if x["scope"] == sc and x["grader"] == "g1" and x["arm"] == a), None)
        if not r0:
            continue
        if a == "single_kall":
            L.append(r"\addlinespace")
        last = f"{r0['last_ok']}/{r0['last_n']}" if r0.get("last_n") not in (None, "", "0") else "--"
        L.append(f"{name[a]} & {r0['runs']} & {r0['k']}\\enspace {pct(r0['valid'])}\\% ({ci(r0['lo'], r0['hi'])}) & "
                 f"{r1['k']}\\enspace {pct(r1['valid'])}\\% ({ci(r1['lo'], r1['hi'])}) & {last} & {k(r0['tokens'])} & "
                 f"{f(r0['cost']):.2f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"", r"\vspace{5pt}",
          r"\begin{tabular}{@{}llcllcl@{}}", r"\toprule",
          r" & \multicolumn{3}{c}{\textbf{Reported grader}} & \multicolumn{3}{c}{\textbf{Strict grader}} \\",
          r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
          r"Contrast & $\Delta$ [95\% CI] & W--L & $p$ & $\Delta$ [95\% CI] & W--L & $p$ \\", r"\midrule"]
    lab = [("decomposition main effect", "S10a\\enspace Decomposition main effect"),
           ("roles main effect", "S10b\\enspace Roles main effect"),
           ("pipeline_dbd - single_dbd", "S10c\\enspace Team $-$ single, both day by day"),
           ("interaction", "Interaction (exploratory)")]
    for key, text in lab:
        cells = []
        for g in ("g0", "g1"):
            c = next((x for x in cons if x["scope"] == "all" and x["grader"] == g and x["contrast"] == key), None)
            hp = f" ({pval(c['holm'])})" if c.get("holm") not in (None, "") else ""
            cells += [f"{sgn(c['diff'])} [{sgn(c['lo'], 0)}, {sgn(c['hi'], 0)}]", f"{c['better']}--{c['worse']}",
                      f"{pval(c['p'])}{hp}"]
        L.append(f"{text} & " + " & ".join(cells) + " \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    w("tab_sonnet.tex", L)


def tab_lastday():
    arms = rows(J / "lastday_arms.csv")
    if not arms:
        return
    name = {"single": "Whole plan in one call", "single_emph": "\\quad + EVERY-day line",
            "single_lastday": "\\quad + departure-day sentence (RQ11)", "single_dbd": "Day by day (3 days per call)"}
    L = [r"\begin{table}[t]", r"\centering\small", r"\setlength{\tabcolsep}{4.5pt}",
         r"\caption{\textbf{One sentence for the departure day (RQ11).} Claude Haiku~5.5, 24 long trips, 3 repeats. "
         r"Share of days that state the daily rule (95\% bootstrap interval over trips) and valid plans (Wilson 95\% "
         r"interval) under three graders.}",
         r"\label{tab:lastday}", r"\begin{tabular}{@{}lrccccc@{}}", r"\toprule",
         r" & & \multicolumn{2}{c}{\textbf{Days stating the rule (\%)}} & \multicolumn{3}{c}{\textbf{Valid plans (\%)}} \\",
         r"\cmidrule(lr){3-4}\cmidrule(l){5-7}",
         r"Design & Runs & ordinary & last & reported & strict & departure exempt \\", r"\midrule"]
    for a in ("single", "single_emph", "single_lastday", "single_dbd"):
        r = next((x for x in arms if x["arm"] == a), None)
        if not r:
            continue
        L.append(f"{name[a]} & {r['runs']} & {pct(r['ordinary'], 1)} ({ci(r['ord_lo'], r['ord_hi'])}) & "
                 f"{pct(r['last'], 1)} ({ci(r['last_lo'], r['last_hi'])}) & {pct(r['g0'])} ({ci(r['g0_lo'], r['g0_hi'])}) & "
                 f"{pct(r['g1'])} ({ci(r['g1_lo'], r['g1_hi'])}) & {pct(r['g3'])} ({ci(r['g3_lo'], r['g3_hi'])}) \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    w("tab_lastday.tex", L)


def tab_experiments():
    runs = rows(J / "runs.csv")
    n = defaultdict(int)
    for r in runs:
        n[r["set"]] += 1
    c = lambda *sets: f"{sum(n[s_] for s_ in sets):,}"  # noqa: E731
    R = [("RQ1", "Team against single agent at matched compute",
          "TravelPlanner: single, sequential, supervisor, supervisor + LLM verifier", "Haiku, Sonnet", "180 queries", "1,440"),
         ("", "", "TripMate: single, pipeline, hub", "Llama 8B, 70B; Haiku; Haiku\\dag", "15 $\\times$ 2", c("rq1", "rq1L")),
         ("RQ2", "Supervisor review rounds (appendix)", "hub with 1, 2 or 3 rounds", "Llama 70B", "5 hard $\\times$ 2", c("rq2")),
         ("RQ3", "Does one planted false fact reach the plan?", "pipeline, check points off or on", "Llama 8B, 70B; Haiku; Haiku\\dag",
          "15 $\\times$ 1--2", c("rq3", "rq3v2", "rq3L")),
         ("RQ4", "Budget, decomposition or model?", "single at 2.5$\\times$, 5$\\times$; single day by day", "Llama 8B; Haiku",
          "15 $\\times$ 2", c("rq4")),
         ("RQ5", "Held-out trips", "single, single day by day, pipeline", "Haiku\\dag", "12 new $\\times$ 2", c("rq5")),
         ("RQ6", "Roles $\\times$ output decomposition", "2$\\times$2 factorial + two one-call controls", "Haiku\\dag", "12 long $\\times$ 3", c("rq6")),
         ("RQ6b", "Replication of RQ6", "same six arms", "Haiku\\dag", "12 new long $\\times$ 3", c("rq6b")),
         ("RQ7", "Decomposition on a stronger model", "single, single day by day", "Sonnet\\dag", "12 long $\\times$ 1", c("rq7")),
         ("RQ8, RQ8b", "Size of the writing unit", "1, 5, 7 or all days per call", "Haiku\\dag", "24 long $\\times$ 3", c("rq8", "rq8b")),
         ("RQ9, RQ9b", "Is the context reset needed?", "day by day in one conversation", "Haiku\\dag", "24 long $\\times$ 3", c("rq9", "rq9b")),
         ("RQ10", "Factorial on a stronger model", "team arms on 24 trips; single arms on 12 new trips; all-days arm on 12", "Sonnet\\dag",
          "24 long $\\times$ 1", c("rq10")),
         ("RQ11", "Is the last-day miss under-specification?", "one call + departure-day sentence", "Haiku\\dag", "24 long $\\times$ 3", c("rq11"))]
    L = [r"\begin{table}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
         r"\caption{\textbf{Experiments.} All TripMate experiments use the token rule of Section~\ref{sec:compute}. \dag\ "
         r"output caps $\times3$. Run counts are logged, completed runs; TravelPlanner has 2,439 scored episodes in "
         r"total (the 1,440 of RQ1 plus pilots, separate-cap runs, the planted-error study and a variance check). "
         r"Two cells that cover only part of the trips are released but used in no test (12 RQ4 runs with Llama~3.3~70B, "
         r"30 RQ5 runs with Llama~3.1~8B); they are included in the counts of their rows.}",
         r"\label{tab:experiments}",
         r"\begin{tabular}{@{}lp{0.235\linewidth}p{0.30\linewidth}p{0.15\linewidth}lr@{}}", r"\toprule",
         r"ID & Question & Arms or manipulation & Models & Trips $\times$ repeats & Runs \\", r"\midrule"]
    for row in R:
        L.append(" & ".join(row) + r" \\")
    L += [r"\midrule", f"\\multicolumn{{5}}{{@{{}}l}}{{TripMate runs in total}} & {len(runs):,} \\\\",
          r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    w("tab_experiments.tex", L)


def tab_robust():
    runs = rows(J / "runs.csv")
    for r in runs:
        for g in js.GRADERS:
            r[g] = int(r[g])
    MH = ("medium", "hard")
    tm = lambda sets, model, design, g, tiers=None: js.trip_means(runs, sets, model, design, g, tiers)  # noqa: E731
    long_sets = {"rq6", "rq6b"}
    k8, k9 = {"rq8", "rq8b"}, {"rq9", "rq9b"}
    specs = [
        ("RQ1: team $-$ single, Llama 8B + 70B",
         lambda g: js.paired(tm({"rq1"}, "llama8b", "pipeline", g), tm({"rq1"}, "llama8b", "single", g))
         + js.paired(tm({"rq1"}, "llama70b", "pipeline", g), tm({"rq1"}, "llama70b", "single", g))),
        ("RQ4: day by day $-$ one call, 8B + Haiku",
         lambda g: js.paired(tm({"rq4"}, "llama8b", "single_dbd", g, MH), tm({"rq1"}, "llama8b", "single", g, MH))
         + js.paired(tm({"rq4"}, "haiku", "single_dbd", g, MH), tm({"rq1"}, "haiku", "single", g, MH))),
        ("RQ5: day by day $-$ one call, held-out trips",
         lambda g: js.paired(tm({"rq5"}, "haiku_x3", "single_dbd", g), tm({"rq5"}, "haiku_x3", "single", g))),
        ("Long: day by day $-$ one call, single agent",
         lambda g: js.paired(tm(long_sets, "haiku_x3", "single_dbd", g), tm(long_sets, "haiku_x3", "single", g))),
        ("Long: day by day $-$ one call, team",
         lambda g: js.paired(tm(long_sets, "haiku_x3", "pipeline_dbd", g), tm(long_sets, "haiku_x3", "pipeline", g))),
        ("Long: team $-$ single, both one call",
         lambda g: js.paired(tm(long_sets, "haiku_x3", "pipeline", g), tm(long_sets, "haiku_x3", "single", g))),
        ("Long: team $-$ single, both day by day",
         lambda g: js.paired(tm(long_sets, "haiku_x3", "pipeline_dbd", g), tm(long_sets, "haiku_x3", "single_dbd", g))),
        ("Long: all days in one call $-$ whole plan",
         lambda g: js.paired(tm(k8, "haiku_x3", "single_kall", g), tm(long_sets, "haiku_x3", "single", g))),
        ("Long: 3 days per call $-$ all days in one call",
         lambda g: js.paired(tm(long_sets, "haiku_x3", "single_dbd", g), tm(k8, "haiku_x3", "single_kall", g))),
        ("Long: with reset $-$ one conversation",
         lambda g: js.paired(tm(long_sets, "haiku_x3", "single_dbd", g), tm(k9, "haiku_x3", "single_conv", g))),
        ("Long: departure-day sentence $-$ one call",
         lambda g: js.paired(tm({"rq11"}, "haiku_x3", "single_lastday", g), tm(long_sets, "haiku_x3", "single", g))),
        ("Long: day by day $-$ departure-day sentence",
         lambda g: js.paired(tm(long_sets, "haiku_x3", "single_dbd", g), tm({"rq11"}, "haiku_x3", "single_lastday", g))),
    ]
    L = [r"\begin{table}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{4pt}",
         r"\caption{\textbf{Key contrasts under four graders.} \emph{Reported}: the grader fixed before the "
         r"experiments. \emph{Strict}: a day ends at the next section heading and must have content. "
         r"\emph{Structural}: strict, with the day count taken from the day headings only. \emph{Departure exempt}: "
         r"strict, but the last day need not state the daily rule. Points with paired bootstrap 95\% intervals over "
         r"trips (trip $\times$ model pairs where two models are pooled); ``Long'' rows: Claude Haiku~5.5 on the 24 long "
         r"trips. Exact sign test: $^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$; exact $p$-values are in "
         r"\texttt{results/journal/robustness\_four\_graders.csv}.}",
         r"\label{tab:robustj}", r"\begin{tabular}{@{}lllll@{}}", r"\toprule",
         r"Contrast & \textbf{Reported} & \textbf{Strict} & \textbf{Structural} & \textbf{Departure exempt} \\",
         r"\midrule"]
    out = []
    rowlines = []
    for i, (label, fn) in enumerate(specs):
        cells = []
        for g in js.GRADERS:
            d = fn(g)
            if len(d) < 5:
                cells += ["--"]
                continue
            c = js.contrast(label, d)
            star = "$^{***}$" if c["p"] < 0.001 else "$^{**}$" if c["p"] < 0.01 else "$^{*}$" if c["p"] < 0.05 else ""
            cells += [f"{sgn(c['diff'], 0)}\\,{{\\scriptsize[{sgn(c['lo'], 0)}, {sgn(c['hi'], 0)}]}}{star}"]
            out.append({"contrast": label, "grader": g, **{kk: c[kk] for kk in ("trips", "diff", "lo", "hi", "better", "worse", "ties", "p", "perm_p")}})
            contrast_macros(f"rb_{i}_{g}", c)
        L.append(f"{label} & " + " & ".join(cells) + r" \\")
        rowlines.append(f"{label} & " + " & ".join(cells) + r" \\")
        if i in (2, 6, 9):
            L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    w("tab_robustj.tex", L)
    # compact variant for the 12-page course report: the contrasts its text relies on
    C = [r"\begin{table}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{4pt}",
         r"\caption{\textbf{No conclusion changes under four graders.} Points with paired bootstrap 95\% "
         r"intervals over trips (trip--model pairs where two models are pooled). \emph{Reported}: fixed before the "
         r"experiments; \emph{Strict}: a day ends at the next "
         r"heading and must have content; \emph{Structural}: day count from the headings; \emph{Departure exempt}: "
         r"the last day need not state the rule. ``Long'': Claude Haiku~5.5, 24 long trips. Sign test: "
         r"$^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$.}",
         r"\label{tab:robustj}", r"\begin{tabular}{@{}lllll@{}}", r"\toprule",
         r"Contrast & \textbf{Reported} & \textbf{Strict} & \textbf{Structural} & \textbf{Departure exempt} \\",
         r"\midrule"]
    for k, i in enumerate((0, 1, 3, 4, 5, 7, 9, 10)):
        C.append(rowlines[i])
        if k in (1, 4):
            C.append(r"\addlinespace")
    C += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    w("tab_robust_course.tex", C)
    js.OUT.mkdir(parents=True, exist_ok=True)
    js.write("robustness_four_graders.csv", out)


def tab_cost():
    c = [r for r in rows(J / "cost_tripmate.csv") if r["experiment"].startswith("TripMate long trips")]
    name = {"single": "Whole plan in one call (+ revision)", "single_emph": "\\quad + EVERY-day line",
            "single_restate": "\\quad + rules restated", "single_kall": "Skeleton, then all days in one call",
            "single_k7": "Skeleton, then 7 days per call", "single_k5": "Skeleton, then 5 days per call",
            "single_dbd": "Skeleton, then 3 days per call", "single_k1": "Skeleton, then 1 day per call",
            "pipeline": "Team (5 agents), one call", "pipeline_dbd": "Team (5 agents), 3 days per call",
            "single_lastday": "\\quad + departure-day sentence",
            "single_conv": "Skeleton, then 3 days per turn, one conversation"}
    L = [r"\begin{table}[t]", r"\centering\small", r"\setlength{\tabcolsep}{4pt}",
         r"\caption{\textbf{Cost and quality on the 24 long trips} (Claude Haiku~5.5). Cost per valid plan divides the "
         r"mean cost of a run by the valid-plan rate under the strict grader. Dollar costs include prompt caching, "
         r"which is why the one-conversation arm costs little more than its token count suggests.}",
         r"\label{tab:cost}", r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
         r"Design & Runs & Calls & Tokens & Valid, strict (\%) & Cents per plan & Cents per valid plan \\", r"\midrule"]
    for a in ("single", "single_emph", "single_restate", "single_lastday", "single_kall", "single_k7", "single_k5",
              "single_dbd", "single_k1", "single_conv", "pipeline", "pipeline_dbd"):
        r = next((x for x in c if x["arm"] == a), None)
        if not r:
            continue
        v = f(r["valid_g1"])
        per = f"{100 * f(r['cost_usd']) / v:.2f}" if v > 0 else "--"
        L.append(f"{name[a]} & {r['runs']} & {f(r['calls']):.1f} & {k(r['tokens'])} & {pct(v)} & "
                 f"{100 * f(r['cost_usd']):.2f} & {per} \\\\")
        M[f"cost_{a}_cents"] = f"{100 * f(r['cost_usd']):.2f}"
        M[f"cost_{a}_pervalid"] = per
        if a in ("single_lastday", "single_conv"):
            L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    w("tab_cost.tex", L)


def tab_judge():
    a = rows(P1R / "judge_agreement.csv")
    name = {"days": "Number of days", "cities": "Every city", "budget": "Within budget", "hotel": "Hotel named",
            "mention": "Required feature present", "daily": "Daily rule on every day", "PLAN (all checks)": "Whole plan"}
    L = [r"\begin{table}[t]", r"\centering\small", r"\setlength{\tabcolsep}{4pt}",
         r"\caption{\textbf{Agreement between the deterministic grader and an independent LLM judge} (Claude "
         r"Sonnet~5.5; stratified sample of 200 plans, 195 parsable verdicts). Raw agreement, Cohen's $\kappa$ and "
         r"prevalence-adjusted $\kappa$ (PABAK). $\kappa$ is undefined or uninformative when a check almost always passes.}",
         r"\label{tab:judge}", r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
         r" & & \multicolumn{1}{c}{Judge} & \multicolumn{3}{c}{\textbf{Reported grader}} & \multicolumn{3}{c}{\textbf{Strict grader}} \\",
         r"\cmidrule(lr){4-6}\cmidrule(l){7-9}",
         r"Check & $n$ & pass (\%) & Agree (\%) & $\kappa$ & PABAK & Agree (\%) & $\kappa$ & PABAK \\", r"\midrule"]
    for key in ("days", "cities", "budget", "hotel", "mention", "daily", "PLAN (all checks)"):
        le = next(r for r in a if r["check"] == key and r["grader"] == "lenient")
        st = next(r for r in a if r["check"] == key and r["grader"] == "strict")
        kap = lambda r: "--" if r["kappa"] in ("", "nan") or f(r["grader_pass"]) > 0.995 else f"{f(r['kappa']):.2f}"  # noqa: E731
        if key == "PLAN (all checks)":
            L.append(r"\addlinespace")
        L.append(f"{name[key]} & {le['n']} & {pct(le['judge_pass'])} & {pct(le['agreement'], 1)} & {kap(le)} & "
                 f"{f(le['pabak']):.2f} & {pct(st['agreement'], 1)} & {kap(st)} & {f(st['pabak']):.2f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    w("tab_judge.tex", L)


def tab_tasks():
    P1 = ROOT / "part1_tripmate" / "experiments"
    sets = [("tasks.json", "Benchmark (RQ1--RQ4)"), ("tasks_replication.json", "Held-out (RQ5)"),
            ("tasks_long.json", "Long (RQ6--RQ8)"), ("tasks_long_rep.json", "Long, replication (RQ6b)")]
    L = [r"\begin{table}[t]", r"\centering\scriptsize", r"\setlength{\tabcolsep}{3pt}",
         r"\caption{\textbf{The 51 TripMate trips.} Every request follows one template: origin, cities, dates, budget, "
         r"then up to three requirements (hotel, transport between cities, food on every day).}",
         r"\label{tab:tasks}", r"\begin{tabular}{@{}llrlrl@{}}", r"\toprule",
         r"Set & Id & Days & Cities & Budget & Requirements checked \\", r"\midrule"]
    for fname, label in sets:
        p = P1 / fname
        if not p.exists():
            continue
        first = True
        for t in json.loads(p.read_text(encoding="utf-8")):
            req = ", ".join(t.get("must_mention", [])) or "--"
            L.append(f"{label if first else ''} & {t['id']} & {t['days']} & {', '.join(t['cities'])} & "
                     f"\\${int(t['budget_usd']):,} & {req} \\\\")
            first = False
        L.append(r"\addlinespace")
    L[-1] = r"\bottomrule"
    L += [r"\end{tabular}", r"\end{table}"]
    w("tab_tasks.tex", L)


def extra():
    """Restated-rules recall vs application and the checkpoint fuzz (written by journal_stats.py)."""
    rr = rows(J / "restate_recall.csv")
    tot = defaultdict(lambda: [0, 0])
    for r in rr:
        key = ("last" if r["day"] == "last" else "ord", {"names the food rule": "rec", "omits the food rule": "norec",
                                                         "missing": "noline"}[r["rule_line"]])
        M[f"rs_{key[0]}_{key[1]}_n"] = r["days"]
        M[f"rs_{key[0]}_{key[1]}_app"] = r["applied"]
        M[f"rs_{key[0]}_{key[1]}_pct"] = pct(r["share_applied"])
        tot[key[0]][0] += int(r["days"])
        tot[key[0]][1] += int(r["applied"])
        tot[(key[0], "any")][0] += int(r["days"])
    for d in ("ord", "last"):
        n = tot[d][0]
        rec = sum(int(r["days"]) for r in rr if ("last" if r["day"] == "last" else "ord") == d
                  and r["rule_line"] == "names the food rule")
        M[f"rs_{d}_n"] = str(n)
        M[f"rs_{d}_recall_pct"] = pct(rec / n) if n else "--"
        M[f"rs_{d}_recall_n"] = str(rec)
    L = [r"\begin{table}[t]", r"\centering\small",
         r"\caption{\textbf{Recalling a rule is not applying it.} `Rules restated' control (Claude Haiku~5.5, 24 long "
         r"trips, 72 plans): every day opens with a `Rules for today:' line, which is removed before grading. "
         r"\emph{Recalled}: the line names the daily food rule. \emph{Applied}: the day's own text names it.}",
         r"\label{tab:recall}", r"\begin{tabular}{@{}llrrr@{}}", r"\toprule",
         r"Day & `Rules for today' line & Days & Applied & Share applied \\", r"\midrule"]
    for d, dl in (("ordinary", "Ordinary days"), ("last", "Last day")):
        first = True
        for rl in ("names the food rule", "omits the food rule", "missing"):
            r = next((x for x in rr if x["day"] == d and x["rule_line"] == rl), None)
            if not r or int(r["days"]) == 0:
                continue
            L.append(f"{dl if first else ''} & {rl} & {r['days']} & {r['applied']} & {pct(r['share_applied'])}\\% \\\\")
            first = False
        if d == "ordinary":
            L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    w("tab_recall.tex", L)

    fz = rows(J / "failclosed_fuzz.csv")
    for r in fz:
        key = f"fz_{r['checkpoint']}_{'closed' if r['mode'].startswith('fail closed') else 'open'}"
        M[key + "_n"], M[key + "_leak"], M[key + "_pct"] = r["truncated_outputs"], r["planted_fact_passed"], pct(r["share"])
        M[key + "_intact_n"], M[key + "_intact_leak"] = r["intact_outputs"], r["intact_passed"]
    L = [r"\begin{table}[t]", r"\centering\small",
         r"\caption{\textbf{Fail-open versus fail-closed checkpoints (deterministic test, no model calls).} A specialist "
         r"output is cut off at 19 points (5\% to 95\% of its length) for every benchmark trip, the planted fact is "
         r"inserted by the same code as in RQ3, and the checkpoint is run in the mode used in the experiments (an output "
         r"that cannot be parsed is passed on) and in a fail-closed mode (it is withheld or replaced by the tool data).}",
         r"\label{tab:failclosed}", r"\begin{tabular}{@{}llrrr@{}}", r"\toprule",
         r"Checkpoint & Mode & Cut-off outputs & Planted fact passed on & Intact outputs: passed on \\", r"\midrule"]
    for r in fz:
        L.append(f"{r['checkpoint'].capitalize()} & {r['mode']} & {r['truncated_outputs']} & {r['planted_fact_passed']} "
                 f"({pct(r['share'])}\\%) & {r['intact_passed']} of {r['intact_outputs']} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    w("tab_failclosed.tex", L)


def tab_anatomy():
    a = rows(J / "lastday_anatomy.csv")
    lab = {"haiku_long": "Claude Haiku 5.5, 10--14 days", "haiku_short": "Claude Haiku 5.5, 7--9 days",
           "llama_short": "Llama 3.1 8B + 3.3 70B, 7--9 days", "sonnet_long": "Claude Sonnet 5.5, 10--14 days"}
    fam = {"single": "Single, one call", "emph": "\\quad + EVERY-day line", "restate": "\\quad + rules restated",
           "team": "Team, one call"}
    L = [r"\begin{table}[t]", r"\centering\small", r"\setlength{\tabcolsep}{4pt}",
         r"\caption{\textbf{Two kinds of missed day.} Days of one-call plans that do not state the daily food rule, "
         r"split by whether the day names any meal (a fixed list of meal words, Appendix~\ref{app:anatomy}). On ordinary "
         r"days the rule is usually missing next to a meal that is named; on the last day there is usually no meal at "
         r"all. Words: median length of the day's text.}",
         r"\label{tab:anatomy}", r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
         r" & & \multicolumn{2}{c}{\textbf{Days missing the rule}} & \textbf{Of these,} & "
         r"\multicolumn{2}{c}{\textbf{Median words}} \\",
         r"\cmidrule(lr){3-4}\cmidrule(l){6-7}",
         r"Design & Day & $n$ / days & share & \textbf{a meal is named} & missing & stating \\", r"\midrule"]
    for g in ("haiku_long", "haiku_short", "llama_short", "sonnet_long"):
        sub = [r for r in a if r["group"] == g]
        if not sub:
            continue
        L.append(r"\multicolumn{7}{@{}l}{\emph{" + lab[g] + r"}} \\")
        for fm in ("single", "emph", "restate", "team"):
            for d in ("ordinary", "last"):
                r = next((x for x in sub if x["family"] == fm and x["day"] == d), None)
                if not r:
                    continue
                n, m = int(r["days"]), int(r["missing_rule"])
                meal = f"{r['missing_with_meal']} ({pct(r['share_with_meal'])}\\%)" if m else "--"
                wm = f"{f(r['median_words_missing']):.0f}" if m else "--"
                L.append(f"{fam[fm] if d == 'ordinary' else ''} & {'ordinary' if d == 'ordinary' else 'last'} & "
                         f"{m} / {n} & {100 * m / n:.0f}\\% & {meal} & {wm} & {f(r['median_words_ok']):.0f} \\\\")
        L.append(r"\addlinespace")
    L = L[:-1] + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    w("tab_anatomy.tex", L)


def main():
    numbers()
    extra()
    tab_anatomy()
    tab_sonnet()
    tab_lastday()
    tab_experiments()
    tab_factorial()
    tab_retention()
    tab_chunks()
    tab_robust()
    tab_cost()
    tab_judge()
    tab_tasks()
    NUMF.parent.mkdir(parents=True, exist_ok=True)
    body = ["% generated by analysis/journal_tables.py; do not edit",
            r"\newcommand{\num}[1]{\ifcsname jn@#1\endcsname\csname jn@#1\endcsname\else\textbf{??#1??}\fi}"]
    for key in sorted(M):
        body.append(f"\\expandafter\\def\\csname jn@{key}\\endcsname{{{M[key]}}}")
    NUMF.write_text("\n".join(body) + "\n", encoding="utf-8")
    (J / "numbers_macros.json").write_text(json.dumps(M, indent=0, sort_keys=True), encoding="utf-8")
    print(len(M), "macros")


if __name__ == "__main__":
    main()
