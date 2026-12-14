"""
analysis/figures_course.py
==========================
Two compact figures for the 12-page course report (paper/figures/cf_*.pdf). They show the same data as
Figures 7 and 9 of the extended manuscript, laid out for the narrower NeurIPS page, and add the Claude
Sonnet factorial and the departure-day control as panels or rows. Reads results/journal/*.csv (written by
analysis/journal_stats.py); no model calls.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from figures_journal import C, J, f, grid, rows  # noqa: E402

FIG = Path(__file__).resolve().parents[1] / "paper" / "figures"


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ roles x decomposition: Haiku (3 panels) + Sonnet
def fig_factorial():
    arms = rows(J / "factorial_arms.csv")
    son = [r for r in rows(J / "sonnet_arms.csv") if r["scope"] == "all"]
    ld = {r["arm"]: r for r in rows(J / "lastday_arms.csv")}
    panels = [("rq6", "(a) Haiku, L01–L12"), ("rq6b", "(b) Haiku, new trips"),
              ("pooled", "(c) Haiku, 24 trips"), ("sonnet", "(d) Sonnet, 24 trips")]
    fig, axes = plt.subplots(1, 4, figsize=(5.6, 1.95), sharey=True)
    for ax, (s, title) in zip(axes, panels):
        if s == "sonnet":
            get = lambda arm, g="g0": next(r for r in son if r["grader"] == g and r["arm"] == arm)  # noqa: E731
        else:
            get = lambda arm, g="g0", s=s: next(r for r in arms if r["set"] == s and r["grader"] == g  # noqa: E731
                                                and r["arm"] == arm)
        close = abs(f(get("single_dbd")["valid"]) - f(get("pipeline_dbd")["valid"])) < 0.09
        for one, dbd, col, mk, lab, off in (("single", "single_dbd", C["single"], "o", "one generalist", -0.04),
                                            ("pipeline", "pipeline_dbd", C["team"], "s", "five specialists", 0.04)):
            ys = [100 * f(get(one)["valid"]), 100 * f(get(dbd)["valid"])]
            err = [[ys[0] - 100 * f(get(one)["lo"]), ys[1] - 100 * f(get(dbd)["lo"])],
                   [100 * f(get(one)["hi"]) - ys[0], 100 * f(get(dbd)["hi"]) - ys[1]]]
            ax.errorbar([0 + off, 1 + off], ys, yerr=err, color=col, marker=mk, ms=4.2, lw=1.5, capsize=1.8,
                        elinewidth=0.7, label=lab, zorder=3)
            ys1 = [100 * f(get(one, "g1")["valid"]), 100 * f(get(dbd, "g1")["valid"])]
            ax.plot([0 + off, 1 + off], ys1, color=col, marker=mk, ms=3.2, lw=0.8, ls=":", mfc="white", zorder=2)
            if close:      # nearly equal end points: one label left of the markers, one right
                ax.text(1 + (-0.13 if one == "single" else 0.13), ys[1] - 9, f"{ys[1]:.0f}", fontsize=6.2,
                        fontweight="bold", va="center", color=col, ha="right" if one == "single" else "left")
            else:
                ax.text(1 + off + 0.09, ys[1] + (3 if one == "single" else -3), f"{ys[1]:.0f}", fontsize=6.2,
                        fontweight="bold", va="center", color=col)
            ax.text(0 + off + (-0.09 if one == "single" else 0.09), ys[0] + (4 if one == "single" else -4),
                    f"{ys[0]:.0f}", fontsize=6.2, fontweight="bold", va="center", color=col,
                    ha="right" if one == "single" else "left")
        if s != "sonnet":
            for arm, mk in (("single_emph", "D"), ("single_restate", "v")):
                ax.plot([-0.62], [100 * f(get(arm)["valid"])], marker=mk, ms=3.8, mfc="white", mec=C["single"], mew=1.0,
                        ls="none", zorder=3)
        if s == "pooled" and "single_lastday" in ld:
            ax.plot([-0.62], [100 * f(ld["single_lastday"]["g0"])], marker="P", ms=4.4, mfc="white", mec=C["single"],
                    mew=1.0, ls="none", zorder=3)
        ax.set_xticks([-0.62, 0, 1] if s != "sonnet" else [0, 1])
        ax.set_xticklabels(["controls", "one\ncall", "day by\nday"] if s != "sonnet" else ["one\ncall", "day by\nday"],
                           fontsize=6.2)
        ax.set_xlim(-0.95, 1.42)
        ax.set_ylim(0, 110)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.tick_params(axis="y", labelsize=6.5)
        ax.set_title(title, fontsize=6.6)
        grid(ax)
    axes[0].set_ylabel("Valid plans (%)", fontsize=7.2)
    h, lab = axes[0].get_legend_handles_labels()
    extra = [plt.Line2D([], [], color=C["muted"], lw=0.8, ls=":", marker="o", mfc="white", ms=3.2, label="strict grader"),
             plt.Line2D([], [], marker="D", mfc="white", mec=C["single"], ls="none", ms=3.8, label="+ EVERY-day line"),
             plt.Line2D([], [], marker="v", mfc="white", mec=C["single"], ls="none", ms=3.8, label="+ rules restated"),
             plt.Line2D([], [], marker="P", mfc="white", mec=C["single"], ls="none", ms=4.4, label="+ departure-day sentence")]
    fig.legend(handles=h + extra, labels=lab + [e.get_label() for e in extra], loc="upper center", ncol=6, fontsize=6.0,
               bbox_to_anchor=(0.5, 1.09), handlelength=1.5, columnspacing=0.9, handletextpad=0.4)
    fig.tight_layout(w_pad=0.6)
    save(fig, "cf_factorial")


# ------------------------------------------------------------------ ordinary days vs the last day (compact)
def fig_lastday():
    ret = rows(J / "retention_summary.csv")
    ld = {r["arm"]: r for r in rows(J / "lastday_arms.csv")}

    def get(model, scope, fam):
        r = next(x for x in ret if x["model"] == model and x["scope"].startswith(scope) and x["family"] == fam)
        return {k: 100 * f(r[k]) for k in ("ordinary", "ord_lo", "ord_hi", "last", "last_lo", "last_hi")}

    def rq11():
        r = ld["single_lastday"]
        return {k: 100 * f(r[k]) for k in ("ordinary", "ord_lo", "ord_hi", "last", "last_lo", "last_hi")}

    left = [("Llama 3.1 8B, 7–9 days", None, None),
            ("Single agent, one call", get("llama8b", "short", "single"), C["single"]),
            ("Team, one call", get("llama8b", "short", "team"), C["team"]),
            ("Day by day", get("llama8b", "short", "chunked"), C["chunked"]),
            ("Claude Sonnet 5.5, 10–14 days", None, None),
            ("Single agent, one call", get("sonnet", "long", "single"), C["single"]),
            ("Team, one call", get("sonnet", "long", "team"), C["team"]),
            ("Day by day", get("sonnet", "long", "chunked"), C["chunked"])]
    right = [("Claude Haiku 5.5, 10–14 days", None, None),
             ("Single agent, one call", get("haiku", "long", "single"), C["single"]),
             ("  + EVERY-day line", get("haiku", "long", "emph"), C["single"]),
             ("  + rules restated", get("haiku", "long", "restate"), C["single"]),
             ("  + departure-day sentence", rq11(), C["single"]),
             ("Team, one call", get("haiku", "long", "team"), C["team"]),
             ("Day by day", get("haiku", "long", "chunked"), C["chunked"])]
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 1.85), gridspec_kw={"wspace": 1.22})
    for ax, items in zip(axes, (left, right)):
        n = len(items)
        for i, (name, v, col) in enumerate(items):
            y = n - 1 - i
            if v is None:
                ax.text(-0.80, y, name, fontsize=6.6, fontweight="bold", va="center", ha="left",
                        transform=ax.get_yaxis_transform())
                continue
            ax.text(-0.77, y, name, fontsize=6.3, va="center", ha="left", transform=ax.get_yaxis_transform())
            ax.plot([v["last"], v["ordinary"]], [y, y], color=col, lw=1.6, alpha=0.55, zorder=2)
            ax.plot([v["ord_lo"], v["ord_hi"]], [y, y], color=col, lw=0.7, zorder=1)
            ax.plot([v["last_lo"], v["last_hi"]], [y, y], color=col, lw=0.7, zorder=1)
            ax.plot(v["ordinary"], y, "o", color=col, ms=4.0, zorder=3)
            ax.plot(v["last"], y, "D", mfc="white", mec=col, mew=1.2, ms=4.2, zorder=4)
            ax.text(1.03, y, f"{v['ordinary']:.0f} / {v['last']:.0f}", fontsize=6.1, va="center", ha="left",
                    color=C["muted"], transform=ax.get_yaxis_transform())
        ax.set_xlim(0, 102)
        ax.set_ylim(-0.7, n - 0.4)
        ax.set_yticks([])
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.tick_params(axis="x", labelsize=6.3)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("Days that state the daily food rule (%)", fontsize=6.6)
        grid(ax, "x")
    h = [plt.Line2D([], [], marker="o", color=C["muted"], ls="none", ms=4.0, label="ordinary days"),
         plt.Line2D([], [], marker="D", mfc="white", mec=C["muted"], mew=1.2, ls="none", ms=4.2, label="last (departure) day")]
    fig.legend(handles=h, loc="upper center", ncol=2, fontsize=6.3, bbox_to_anchor=(0.55, 1.07), handletextpad=0.3)
    fig.subplots_adjust(left=0.2, right=0.94, bottom=0.2, top=0.93)
    save(fig, "cf_lastday")


if __name__ == "__main__":
    for fn in (fig_factorial, fig_lastday):
        fn()
        print("ok", fn.__name__)
