"""
experiments/analyze.py
======================
Turns results.csv into summary tables and 4 poster-ready charts.

Usage:
    python experiments/analyze.py              # real results (grades as recorded)
    python experiments/analyze.py --regraded   # real results, corrected grades (after regrade.py)
    python experiments/analyze.py --pilot      # pilot results
    python experiments/analyze.py --mock       # mock results (for testing)

Output (experiments/results/analysis/, analysis_regraded/, analysis_mock/ ...):
    summary.md                   all tables in one readable file
    rq1_by_tier.csv              plan quality per model / condition / tier
    compute_by_condition.csv     tokens, calls, cost per condition (equal-compute check)
    rq2_rounds.csv               quality and cost vs. review rounds
    rq3_verification.csv         error propagation with verification off vs. on
    fig_rq1_quality.png          H1: quality vs. difficulty, per condition
    fig_compute.png              tokens per condition (shows compute is matched)
    fig_rq2_rounds.png           H2: quality and cost vs. rounds
    fig_rq3_verification.png     H3: errors reaching the final plan, off vs. on
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")            # no window needed, just save PNG files
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments import config  # noqa: E402

TIER_ORDER = ["easy", "medium", "hard"]
COND_ORDER = ["single", "pipeline", "hub"]
COLORS = {"single": "#B84A32", "pipeline": "#1F7A72", "hub": "#755882"}


def load(path: Path) -> pd.DataFrame:
    if not path.exists():
        sys.exit(f"No results file found at {path}. Run experiments/run_experiments.py first.")
    df = pd.read_csv(path)
    # A run may appear twice if it failed and was retried: keep the last OK row per run
    df = df[df["status"] == "ok"].drop_duplicates("run_id", keep="last").copy()
    for col in ["valid_plan", "constraint_pass_rate", "tokens_total", "llm_calls", "cost_usd",
                "latency_s", "verify_steps", "checks_failed", "issues_found", "rounds_used", "budget_hit"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["error_in_final"] = pd.to_numeric(df["error_in_final"], errors="coerce")
    return df


"""Markdown table without needing the 'tabulate' package."""
def md_table(df: pd.DataFrame) -> str:
    df = df.reset_index()
    lines = ["| " + " | ".join(map(str, df.columns)) + " |",
             "|" + "---|" * len(df.columns)]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in row) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--regraded", action="store_true",
                        help="read results_regraded.csv (corrected grades from regrade.py)")
    args = parser.parse_args()

    name = ("results" + ("_mock" if args.mock else "") + ("_pilot" if args.pilot else "")
            + ("_regraded" if args.regraded else ""))
    df = load(config.RESULTS_DIR / f"{name}.csv")
    out = config.RESULTS_DIR / name.replace("results", "analysis")
    out.mkdir(parents=True, exist_ok=True)
    report = [f"# Results summary ({name}.csv)\n", f"Successful runs analysed: **{len(df)}**\n"]

    # ---- RQ1
    rq1 = df[df["experiment"] == "rq1"]
    if not rq1.empty:
        by_tier = (rq1.groupby(["model_key", "condition", "tier"])
                   .agg(runs=("run_id", "count"), valid_rate=("valid_plan", "mean"),
                        constraint_pass=("constraint_pass_rate", "mean"), tokens=("tokens_total", "mean"))
                   .round(3))
        by_tier.to_csv(out / "rq1_by_tier.csv")
        report += ["## RQ1: plan quality by difficulty (equal compute)\n", md_table(by_tier), ""]

        compute = (rq1.groupby(["model_key", "condition"])
                   .agg(runs=("run_id", "count"), tokens=("tokens_total", "mean"), llm_calls=("llm_calls", "mean"),
                        cost_usd=("cost_usd", "mean"), latency_s=("latency_s", "mean"),
                        budget_hit=("budget_hit", "mean"), valid_rate=("valid_plan", "mean"))
                   .round(4))
        compute.to_csv(out / "compute_by_condition.csv")
        report += ["## Compute per condition (is compute matched?)\n", md_table(compute), ""]

        models = sorted(rq1["model_key"].unique())
        fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 4.2), squeeze=False)
        for ax, model in zip(axes[0], models):
            sub = rq1[rq1["model_key"] == model]
            for cond in COND_ORDER:
                s = sub[sub["condition"] == cond].groupby("tier")["constraint_pass_rate"].mean().reindex(TIER_ORDER)
                ax.plot(TIER_ORDER, s.values, marker="o", linewidth=2.5, label=cond, color=COLORS[cond])
            ax.set_title(f"H1: quality vs. difficulty ({model})")
            ax.set_ylabel("constraints satisfied (share)")
            ax.set_ylim(0, 1.05)
            ax.grid(alpha=0.3)
            ax.legend()
        fig.tight_layout()
        fig.savefig(out / "fig_rq1_quality.png", dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6.5, 4))
        pivot = rq1.groupby(["model_key", "condition"])["tokens_total"].mean().unstack().reindex(columns=COND_ORDER)
        pivot.plot(kind="bar", ax=ax, color=[COLORS[c] for c in COND_ORDER], rot=0)
        ax.set_title("Average tokens per request (compute check)")
        ax.set_ylabel("tokens")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "fig_compute.png", dpi=200)
        plt.close(fig)

    # ---- RQ2
    rq2 = df[df["experiment"] == "rq2"]
    if not rq2.empty:
        rounds = (rq2.groupby(["model_key", "max_rounds"])
                  .agg(runs=("run_id", "count"), constraint_pass=("constraint_pass_rate", "mean"),
                       valid_rate=("valid_plan", "mean"), rounds_used=("rounds_used", "mean"),
                       tokens=("tokens_total", "mean"), cost_usd=("cost_usd", "mean"))
                  .round(4))
        rounds.to_csv(out / "rq2_rounds.csv")
        report += ["## RQ2: supervisor hub, quality and cost vs. review rounds (hard tasks)\n", md_table(rounds), ""]

        fig, ax1 = plt.subplots(figsize=(6.5, 4))
        model = rq2["model_key"].mode()[0]
        sub = rounds.loc[model]
        ax1.plot(sub.index, sub["constraint_pass"], marker="o", linewidth=2.5, color=COLORS["hub"], label="quality")
        ax1.set_xlabel("max review rounds")
        ax1.set_ylabel("constraints satisfied (share)")
        ax1.set_ylim(0, 1.05)
        ax2 = ax1.twinx()
        ax2.plot(sub.index, sub["tokens"], marker="s", linestyle="--", linewidth=2.5, color="#B77B12", label="tokens")
        ax2.set_ylabel("tokens per request")
        ax1.set_xticks(list(sub.index))
        ax1.set_title(f"H2: coordination rounds ({model})")
        fig.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(out / "fig_rq2_rounds.png", dpi=200)
        plt.close(fig)

    # ---- RQ3
    rq3 = df[df["experiment"] == "rq3"]
    if not rq3.empty:
        rq3 = rq3.assign(verification=rq3["verify"].map({0: "off", 1: "on"}))
        prop = (rq3.groupby(["model_key", "verification"])
                .agg(runs=("run_id", "count"), error_reached_final=("error_in_final", "mean"),
                     verify_steps=("verify_steps", "mean"), checks_failed=("checks_failed", "mean"),
                     valid_rate=("valid_plan", "mean"), tokens=("tokens_total", "mean"))
                .round(3))
        prop.to_csv(out / "rq3_verification.csv")
        by_type = (rq3.groupby(["model_key", "verification", "inject_type"])["error_in_final"]
                   .agg(["count", "mean"]).round(3))
        caught = (rq3[rq3["verify"] == 1].groupby(["model_key", "caught_at"]).size()
                  .rename("times_caught").to_frame())
        report += ["## RQ3: does an injected error reach the final plan?\n", md_table(prop), "",
                   "### By injection type\n", md_table(by_type), "",
                   "### Where verification caught the error\n",
                   md_table(caught) if not caught.empty else "(no catches recorded)", ""]

        fig, ax = plt.subplots(figsize=(6.5, 4))
        pivot = rq3.groupby(["model_key", "verification"])["error_in_final"].mean().unstack().reindex(columns=["off", "on"])
        pivot.plot(kind="bar", ax=ax, color=["#B84A32", "#B77B12"], rot=0)
        ax.set_title("H3: injected errors reaching the final plan")
        ax.set_ylabel("share of runs")
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "fig_rq3_verification.png", dpi=200)
        plt.close(fig)

    # ---- overall
    totals = df.groupby("model_key").agg(runs=("run_id", "count"), total_cost_usd=("cost_usd", "sum"),
                                         total_tokens=("tokens_total", "sum")).round(4)
    report += ["## Totals\n", md_table(totals), "",
               "_Small samples: report these as pilot-study signals, not proven effects._"]
    (out / "summary.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))
    print(f"\nSaved tables and charts in {out}")


if __name__ == "__main__":
    main()
