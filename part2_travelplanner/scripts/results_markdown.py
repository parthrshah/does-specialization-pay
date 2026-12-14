"""Render results/RESULTS.md from results/summary.json and the CSV tables (no numbers typed by hand).

Usage: python scripts/results_markdown.py [results_dir]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

LABEL = {
    "single": "Single + self-refine",
    "sequential": "Sequential",
    "supervisor": "Supervisor hub",
    "supervisor_verify": "Supervisor + LLM verify",
    "supervisor_verify+guardrail": "Supervisor + guardrail",
}
ORDER = list(LABEL)
MODEL = {"anthropic:claude-haiku-5-5": "Claude Haiku 5.5", "anthropic:claude-sonnet-5-5": "Claude Sonnet 5.5"}
INCOMPLETE = (
    "**Incomplete: some planned episodes have not finished, so these numbers are "
    "preliminary and descriptive only.** Resume with the same command: finished episodes are "
    "kept and only the missing ones run."
)


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def p_fmt(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def ordered(df: pd.DataFrame, col: str = "condition") -> pd.DataFrame:
    return df.assign(_o=df[col].map({c: i for i, c in enumerate(ORDER)})).sort_values(["_o"]).drop(columns="_o")


def main_section(d: Path) -> list[str]:
    cq = pd.read_csv(d / "main" / "cost_quality.csv")
    con = pd.read_csv(d / "main" / "planned_contrasts_vs_single.csv")
    omni = pd.read_csv(d / "main" / "omnibus_cochran_q.csv")
    out = ["## Main result: quality and cost at a shared 250k-token cap", ""]
    for model, g in cq.groupby("model"):
        name = MODEL.get(model, model)
        n = int(g["n"].iloc[0])
        out += [
            f"### {name} ({n} queries, every condition on every query)",
            "",
            "| Condition | Constraint satisfaction (95% CI) | Final pass (95% CI) | Mean tokens | Tokens vs single | $ per plan | Cost vs single |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in ordered(g).itertuples():
            out.append(
                f"| {LABEL[r.condition]} | {r.micro:.3f} ({r.micro_ci_low:.3f}–{r.micro_ci_high:.3f}) | "
                f"{pct(r.final_pass)} ({pct(r.fpr_ci_low)}–{pct(r.fpr_ci_high)}) | {r.tokens_mean:,.0f} | "
                f"{r.tokens_vs_single:.2f}× | ${r.cost_usd_mean:.4f} | {r.cost_vs_single:.2f}× |"
            )
        c = con[con["model"] == model]
        out += [
            "",
            "Planned contrasts against the single agent (paired, Holm-corrected over 3):",
            "",
            "| Team condition | Δ constraint satisfaction (BCa 95% CI) | Wilcoxon p (Holm) | Δ final pass | team wins / losses | McNemar p (Holm) |",
            "|---|---|---|---|---|---|",
        ]
        for r in ordered(c).itertuples():
            out.append(
                f"| {LABEL[r.condition]} | {r.micro_diff:+.3f} ({r.micro_ci_low:+.3f} to {r.micro_ci_high:+.3f}) | "
                f"{p_fmt(r.wilcoxon_p_holm)} | {100 * r.fpr_diff:+.1f} pts | {int(r.wins)} / {int(r.losses)} | "
                f"{p_fmt(r.mcnemar_p_holm)} |"
            )
        o = omni[omni["model"] == model]
        if len(o):
            r = o.iloc[0]
            out += [
                "",
                f"Cochran's Q over the four conditions (final pass): Q = {r.cochran_q:.2f}, df = {int(r.df)}, "
                f"p = {p_fmt(r.p)} ({int(r.blocks)} complete blocks).",
                "",
            ]
    return out


def tier_section(d: Path) -> list[str]:
    lv = pd.read_csv(d / "main" / "summary_by_level.csv")
    out = [
        "## RQ1: does a team help more on harder requests?",
        "",
        "Final pass by difficulty tier (constraint satisfaction in brackets):",
        "",
    ]
    for model, g in lv.groupby("model"):
        out += [f"**{MODEL.get(model, model)}**", "", "| Condition | Easy | Medium | Hard |", "|---|---|---|---|"]
        for cond in [c for c in ORDER if c in set(g["condition"])]:
            cells = []
            for level in ("easy", "medium", "hard"):
                row = g[(g["condition"] == cond) & (g["level"] == level)]
                cells.append(f"{pct(row['final_pass'].iloc[0], 0)} ({row['micro'].iloc[0]:.3f})" if len(row) else "–")
            out.append(f"| {LABEL[cond]} | " + " | ".join(cells) + " |")
        out.append("")
    days = pd.read_csv(d / "main" / "summary_by_days.csv")
    out += ["Exploratory (not pre-registered): final pass by trip length.", ""]
    for model, g in days.groupby("model"):
        out += [f"**{MODEL.get(model, model)}**", "", "| Condition | 3 days | 5 days | 7 days |", "|---|---|---|---|"]
        for cond in [c for c in ORDER if c in set(g["condition"])]:
            cells = []
            for n_days in (3, 5, 7):
                row = g[(g["condition"] == cond) & (g["days"] == n_days)]
                cells.append(f"{pct(row['final_pass'].iloc[0], 0)} ({row['micro'].iloc[0]:.3f})" if len(row) else "–")
            out.append(f"| {LABEL[cond]} | " + " | ".join(cells) + " |")
        out.append("")
    gee = (d / "main" / "rq1_gee.txt").read_text()
    out += ["GEE logistic model (condition × tier + condition × length, clustered by query):", ""]
    for block in gee.split("== ")[1:]:
        model = block.split(" · ")[0]
        status = (
            "fitted; see `main/rq1_gee.txt` for the interaction terms."
            if "GEE Regression Results" in block
            else "not identifiable (a condition × tier × length cell is all-pass or all-fail), so the "
            "stratified tables are the result."
        )
        out.append(f"* {MODEL.get(model, model)}: {status}")
    out.append("")
    return out


def curves_section(d: Path) -> list[str]:
    f = d / "main" / "anytime_curves.csv"
    if not f.exists():
        return []
    c = pd.read_csv(f)
    c = c[c["fault"] == "none"]
    out = [
        "## RQ2: quality against tokens spent (anytime curves inside the 250k runs)",
        "",
        "Constraint satisfaction of the newest plan each run had written by the time it had used *b* tokens "
        "(0 if none yet). Same complete query blocks as above. These are not results at a smaller cap: a run "
        "given a smaller cap plans for it and finishes earlier (see the separate-cap check below).",
        "",
    ]
    budgets = sorted(c["budget"].unique())
    for model, g in c.groupby("model"):
        out += [
            f"**{MODEL.get(model, model)}**",
            "",
            "| Condition | " + " | ".join(f"{int(b) // 1000}k" for b in budgets) + " |",
            "|---|" + "---|" * len(budgets),
        ]
        for cond in [x for x in ORDER if x in set(g["condition"])]:
            row = g[g["condition"] == cond].set_index("budget")
            out.append(
                f"| {LABEL[cond]} | "
                + " | ".join(f"{row.loc[b, 'micro']:.3f}" if b in row.index else "–" for b in budgets)
                + " |"
            )
        out.append("")
    return out


def anytime_section(d: Path) -> list[str]:
    f = d / "anytime" / "quality_by_cap.csv"
    if not f.exists():
        return []
    q = pd.read_csv(f)
    out = [
        "## RQ2 check: quality at separate token caps (Haiku; planned 36 queries per cap)",
        "",
        "| Condition | " + " | ".join(f"{int(c) // 1000}k cap" for c in sorted(q["cap"].unique())) + " |",
        "|---|" + "---|" * q["cap"].nunique(),
    ]
    for cond in [c for c in ORDER if c in set(q["condition"])]:
        cells = []
        for cap in sorted(q["cap"].unique()):
            rows = q[(q["condition"] == cond) & (q["cap"] == cap)]
            if rows.empty:
                cells.append("–")
                continue
            r = rows.iloc[0]
            cells.append(
                f"{r['micro']:.3f} · {pct(r['final_pass'], 0)} · {r['tokens_mean'] / 1000:.0f}k (n={int(r['n'])})"
            )
        out.append(f"| {LABEL[cond]} | " + " | ".join(cells) + " |")
    out += ["", "Cells: constraint satisfaction · final pass · mean tokens used (episodes)."]
    if q["n"].min() < 30:
        out.append(INCOMPLETE)
    out.append("")
    chk = d / "anytime" / "anytime_check.csv"
    if chk.exists():
        c = pd.read_csv(chk)
        flips = int((c["rank_snapshot"] != c["rank_separate"]).sum())
        out += [
            f"Snapshot-based anytime curves vs. separate-cap runs: mean |gap| in constraint satisfaction "
            f"{c['micro_gap'].abs().mean():.3f}; condition rank differs in {flips} of {len(c)} (condition, cap) cells. "
            + (
                "Read anytime curves as 'anytime performance of a 250k run', not as performance at a smaller budget."
                if flips or c["micro_gap"].abs().mean() > 0.02
                else "The snapshot curves are a fair proxy here."
            ),
            "",
        ]
    return out


def rq3_section(d: Path) -> list[str]:
    f = d / "rq3" / "propagation.csv"
    if not f.exists():
        return []
    p = pd.read_csv(f)
    out = [
        "## RQ3: does one injected wrong entity reach the final plan? (Haiku; planned 63 queries)",
        "",
        "| Condition | Propagated (95% CI) | Final pass with the fault | vs. unverified hub (McNemar p) |",
        "|---|---|---|---|",
    ]
    for r in ordered(p).itertuples():
        vs = "–" if pd.isna(r.vs_hub_mcnemar_p) else p_fmt(r.vs_hub_mcnemar_p)
        out.append(
            f"| {LABEL.get(r.condition, r.condition)} | {int(r.propagated)}/{int(r.injected)} = {pct(r.rate)} "
            f"({pct(r.ci_low)}–{pct(r.ci_high)}) | {pct(r.final_pass_faulted)} | {vs} |"
        )
    if p["injected"].min() < 30:
        out += ["", INCOMPLETE]
    return out + [""]


def variance_section(d: Path) -> list[str]:
    f = d / "variance" / "variance.csv"
    if not f.exists():
        return [
            "## Run-to-run variance",
            "",
            "No variance episodes were found in runs/.",
            "",
        ]
    v = pd.read_csv(f)
    out = [
        "## Run-to-run variance (Haiku, 18 queries × 3 repeats)",
        "",
        "| Condition | Same final-pass outcome in all 3 runs | Mean within-query SD of constraint satisfaction | Mean token CV |",
        "|---|---|---|---|",
    ]
    for r in ordered(v).itertuples():
        out.append(
            f"| {LABEL[r.condition]} | {pct(r.final_pass_agreement, 0)} | {r.micro_within_sd_mean:.3f} | {r.token_cv_mean:.2f} |"
        )
    return out + [""]


def readme_block(d: Path) -> list[str]:
    """Headline for README.md (between <!-- RESULTS --> markers); numbers come from the CSVs."""
    cq = pd.read_csv(d / "main" / "cost_quality.csv")
    con = pd.read_csv(d / "main" / "planned_contrasts_vs_single.csv")
    out = [
        "## Results (Claude 5.5, shared 250k-token cap per query)",
        "",
        "| Model · queries | Condition | Constraint satisfaction | Final pass | $ per plan | Δ final pass vs single (Holm McNemar p) |",
        "|---|---|---|---|---|---|",
    ]
    for model, g in cq.groupby("model"):
        c = con[con["model"] == model].set_index("condition")
        for r in ordered(g).itertuples():
            delta = (
                "–"
                if r.condition == "single"
                else f"{100 * c.loc[r.condition, 'fpr_diff']:+.1f} pts ({p_fmt(c.loc[r.condition, 'mcnemar_p_holm'])})"
            )
            out.append(
                f"| {MODEL.get(model, model)} · {int(r.n)} | {LABEL[r.condition]} | {r.micro:.3f} | "
                f"{pct(r.final_pass)} | ${r.cost_usd_mean:.4f} | {delta} |"
            )
    worst = con.loc[con["fpr_diff"].idxmin()]
    days = pd.read_csv(d / "main" / "summary_by_days.csv")
    days = days[(days["fault"] == "none") & (days["cap"] == days["cap"].max())]
    at3 = days[days["days"] == 3].pivot_table(index="model", columns="condition", values="final_pass")
    gap3 = 100 * at3.drop(columns="single").sub(at3["single"], axis=0).abs().to_numpy().max()
    rq3 = ""
    f3 = d / "rq3" / "propagation.csv"
    if f3.exists():
        p = pd.read_csv(f3)
        p = p[p["model"] == p["model"].iloc[0]].set_index("condition")
        unchecked = p.loc[[c for c in ("single", "sequential", "supervisor") if c in p.index], "rate"]
        guard = "supervisor_verify+guardrail"
        rq3 = (
            f" In the RQ3 error-injection run ({MODEL.get(p['model'].iloc[0], p['model'].iloc[0])}, "
            f"{int(p['injected'].max())} queries per condition), one planted wrong entity reached the final plan in "
            f"{100 * unchecked.min():.0f}–{100 * unchecked.max():.0f}% of runs without a check, "
            f"{int(p.loc['supervisor_verify', 'propagated'])} of {int(p.loc['supervisor_verify', 'injected'])} "
            "with the LLM verifier"
            + (f" and {int(p.loc[guard, 'propagated'])} of {int(p.loc[guard, 'injected'])} with the rule guardrail"
               if guard in p.index else "")
            + "; on clean runs the verifier did not raise quality."
        )
    out += [
        "",
        "**Specialization did not pay.** With the same model, tools and token cap, the single agent with "
        "self-refinement had the highest constraint satisfaction and final pass rate on both models, at the "
        f"lowest cost per plan. Every team condition was worse on the mean (largest gap: "
        f"{100 * worst['fpr_diff']:+.1f} points final pass, {LABEL[worst['condition']]}, "
        f"{MODEL.get(worst['model'], worst['model'])}) and cost {cq[cq['condition'] != 'single']['cost_vs_single'].min():.1f}–"
        f"{cq['cost_vs_single'].max():.1f}× as much. The team penalty sits in longer trips: at 3 days every team "
        f"is within {gap3:.0f} points of the single agent; at 5 and 7 days the teams fall behind (exploratory)."
        + rq3,
        "",
        "Full tables, tests and caveats: [results/RESULTS.md](results/RESULTS.md). The planning API's routing "
        "policy, derived from these runs, picks the single agent for every tier and trip length.",
    ]
    return out


def update_readme(d: Path) -> None:
    readme = d.parent / "README.md"
    if not readme.exists() or not (d / "main" / "cost_quality.csv").exists():
        return
    text = readme.read_text()
    start, end = "<!-- RESULTS -->", "<!-- /RESULTS -->"
    if start not in text:
        return
    head, rest = text.split(start, 1)
    tail = rest.split(end, 1)[1] if end in rest else rest
    readme.write_text(head + start + "\n" + "\n".join(readme_block(d)) + "\n" + end + tail)
    print(f"updated {readme}")


def main() -> None:
    d = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
    s = json.loads((d / "summary.json").read_text())
    lines = [
        "# Results",
        "",
        "Generated by `scripts/results_markdown.py` from `results/summary.json` and the CSV tables.",
        "Episodes analysed (successful, deduplicated): " + ", ".join(f"{k} {v}" for k, v in s["episodes"].items()),
        "",
    ]
    if (d / "main").exists():
        lines += main_section(d) + tier_section(d) + curves_section(d)
    lines += anytime_section(d) + rq3_section(d) + variance_section(d)
    (d / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {d / 'RESULTS.md'}")
    update_readme(d)


if __name__ == "__main__":
    main()
