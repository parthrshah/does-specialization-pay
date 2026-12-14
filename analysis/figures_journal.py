"""
analysis/figures_journal.py
===========================
Figures of the journal version (paper/journal/figures/). Reads results/journal/*.csv (written by
analysis/journal_stats.py) and the Part 2 result files; no model calls.

Palette (validated with the dataviz colour-blind check used for the course report): single agent
orange, team blue, day-by-day brown, hub aqua, verifier yellow. Every mark is direct-labelled or has a
legend entry with a distinct marker, so no figure relies on colour alone.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
J = ROOT / "results" / "journal"
P2 = ROOT / "part2_travelplanner" / "results"
FIG = ROOT / "paper" / "journal" / "figures"
C = {"single": "#f47230", "team": "#257de0", "chunked": "#7a2e0e", "hub": "#00b894", "verify": "#f2a600",
     "emph": "#f47230", "restate": "#f47230", "ink": "#222222", "muted": "#6b6b6b", "grid": "#e6e6e6"}
RNG = np.random.default_rng(0)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": "#888888",
                     "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.color": C["muted"], "ytick.color": C["muted"], "axes.labelcolor": C["ink"],
                     "axes.titlesize": 8.5, "axes.titleweight": "bold", "legend.frameon": False,
                     "pdf.fonttype": 42, "ps.fonttype": 42})


def rows(path):
    return list(csv.DictReader(open(path, newline="", encoding="utf-8")))


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=C["grid"], lw=0.5)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------ J1: ordinary days vs the last day
FAM_LABEL = {"single": "Single agent, one call", "team": "Team, one call", "emph": "Single + EVERY-day line",
             "restate": "Single + rules restated", "chunked": "Day by day (3 days per call)"}


def fig_lastday():
    s = rows(J / "retention_summary.csv")
    groups = [("Llama 3.1 8B, trips of 7–9 days", "llama8b", "short (7-9 days)", ["single", "team", "chunked"]),
              ("Llama 3.3 70B, 7–9 days", "llama70b", "short (7-9 days)", ["single", "team"]),
              ("Claude Haiku 5.5, 7–9 days", "haiku", "short (7-9 days)", ["single", "team", "chunked"]),
              ("Claude Haiku 5.5, 10–14 days", "haiku", "long (10-14 days)",
               ["single", "emph", "restate", "team", "chunked"]),
              ("Claude Sonnet 5.5, 10–14 days", "sonnet", "long (10-14 days)", ["single", "team", "chunked"])]
    items = []
    for title, m, scope, fams in groups:
        got = [(fam, next((r for r in s if r["model"] == m and r["scope"] == scope and r["family"] == fam), None))
               for fam in fams]
        got = [(fam, r) for fam, r in got if r]
        if got:
            items.append((title, got))
    n_rows = sum(len(g) for _, g in items) + len(items)
    fig, ax = plt.subplots(figsize=(6.5, 0.235 * n_rows + 0.75))
    y, ticks = 0, []
    for title, got in items:
        ax.text(-64, y, title, fontsize=7.4, fontweight="bold", va="center", ha="left", color=C["ink"])
        y -= 1
        for fam, r in got:
            col = C[fam]
            o, l = 100 * f(r["ordinary"]), 100 * f(r["last"])
            ax.plot([l, o], [y, y], color=col, lw=1.4, alpha=0.55, zorder=2)
            ax.plot([100 * f(r["ord_lo"]), 100 * f(r["ord_hi"])], [y, y], color=col, lw=0.7, zorder=2)
            ax.plot([100 * f(r["last_lo"]), 100 * f(r["last_hi"])], [y, y], color=col, lw=0.7, zorder=2)
            ax.plot(o, y, "o", color=col, ms=5.2, mec="white", mew=0.6, zorder=3)
            ax.plot(l, y, "D", mfc="white", mec=col, mew=1.3, ms=4.6, zorder=3)
            ax.text(-61, y, FAM_LABEL[fam], fontsize=6.8, va="center", ha="left", color=C["ink"])
            ax.text(104, y, f"{o:.0f}% / {l:.0f}%   ({r['plans']} plans)", fontsize=6.4, va="center",
                    color=C["muted"])
            y -= 1
    ax.set_ylim(y + 0.4, 0.7)
    ax.set_xlim(-1, 100)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Days that state the trip's daily food rule (%)")
    ax.xaxis.set_label_coords(0.70, -0.075)
    ax.set_xlim(-65, 100)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.spines["bottom"].set_bounds(0, 100)
    for x in (0, 20, 40, 60, 80, 100):
        ax.plot([x, x], [y + 0.4, 0.4], color=C["grid"], lw=0.5, zorder=0)
    h1, = ax.plot([], [], "o", color=C["muted"], ms=5, label="ordinary days")
    h2, = ax.plot([], [], "D", mfc="white", mec=C["muted"], mew=1.3, ms=4.6, label="last (departure) day")
    ax.legend(handles=[h1, h2], loc="upper left", bbox_to_anchor=(0.0, -0.035), fontsize=6.8, ncol=1,
              borderaxespad=0)
    ax.text(104, 0.0, "ordinary / last", fontsize=6.4, color=C["muted"], va="center", fontstyle="italic")
    save(fig, "jf_lastday")


# ------------------------------------------------------------------ J2: Markov model, predicted vs observed
def fig_markov():
    p = rows(J / "retention_predictions.csv")
    tests = []
    for r in p:
        if r["test"] not in tests:
            tests.append(r["test"])
    fig, axes = plt.subplots(1, len(tests), figsize=(6.5, 2.25), sharey=True)
    axes = np.atleast_1d(axes)
    names = {"single": "Single,\none call", "team": "Team,\none call", "emph": "Single +\nEVERY-day line",
             "restate": "Single +\nrules restated"}
    for ax, t in zip(axes, tests):
        sub = [r for r in p if r["test"] == t]
        for i, r in enumerate(sub):
            col = C[r["family"]]
            ob = 100 * f(r["observed"])
            ax.bar(i, ob, width=0.56, color=col, alpha=0.30, edgecolor=col, linewidth=0.8, zorder=1)
            ax.plot([i, i], [100 * f(r["obs_lo"]), 100 * f(r["obs_hi"])], color=col, lw=0.9, zorder=2)
            mk = 100 * f(r["pred_markov"])
            ax.errorbar(i + 0.13, mk, yerr=[[mk - 100 * f(r["pred_lo"])], [100 * f(r["pred_hi"]) - mk]], fmt="D",
                        color=C["ink"], ms=4.2, capsize=2, elinewidth=0.8, zorder=4)
            ax.plot(i - 0.13, 100 * f(r["pred_indep"]), "o", mfc="white", mec=C["ink"], ms=4.2, zorder=4)
            ax.text(i, 98, f"observed {ob:.0f}%\nMarkov {mk:.0f}%", ha="center", va="top", fontsize=6.0,
                    color=C["muted"])
        ax.set_xticks(range(len(sub)))
        ax.set_xticklabels([names[r["family"]] for r in sub], fontsize=6.3)
        ax.tick_params(axis="x", length=0)
        title = ("(a) Fit on 7–9-day trips,\npredict the 10–14-day trips (RQ6)" if "7-9" in t else
                 "(b) Fit on RQ6,\npredict the 12 new trips (RQ6b)")
        ax.set_title(title, fontsize=7.6)
        ax.set_ylim(0, 100)
        grid(ax)
    axes[0].set_ylabel("Plans in which every day\nstates the rule (%)")
    h = [plt.Rectangle((0, 0), 1, 1, fc="#bbbbbb", ec="#888888", alpha=0.6, label="observed (Wilson 95% CI)"),
         plt.Line2D([], [], marker="D", color=C["ink"], ls="none", ms=4.2, label="Markov model (95% bootstrap CI)"),
         plt.Line2D([], [], marker="o", mfc="white", mec=C["ink"], ls="none", ms=4.2, label="independent days")]
    fig.legend(handles=h, loc="lower center", ncol=3, fontsize=6.6, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(w_pad=1.0)
    save(fig, "jf_markov")


# ------------------------------------------------------------------ J3: chunk size (RQ8)
def fig_chunks(width=6.9, name="jf_chunks", save_fn=None, compact=False, height=2.5):
    a = {r["arm"]: r for r in rows(J / "chunk_arms.csv")}
    order = [("single_k1", "1"), ("single_dbd", "3"), ("single_k5", "5"), ("single_k7", "7"), ("single_kall", "all")]
    order = [(k, lab) for k, lab in order if k in a]
    extra = [(k, lab) for k, lab in (("single_conv", "3, no\nreset"), ("single", "whole\nplan")) if k in a]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(width, height), gridspec_kw={"width_ratios": [1.6, 1]})
    xs = list(range(len(order)))
    xe = [len(order) + 0.7 + 1.25 * i for i in range(len(extra))]
    series = [("g1", "valid plan, strict grader", "o", "-", C["chunked"], True),
              ("g0", "valid plan, reported grader", "o", "--", C["chunked"], False),
              ("last", "last day states the rule", "D", ":", C["team"], False)]
    for key, label, mk, ls, col, filled in series:
        ys = [100 * f(a[k][key]) for k, _ in order]
        lo = [100 * f(a[k][key + "_lo"]) for k, _ in order]
        hi = [100 * f(a[k][key + "_hi"]) for k, _ in order]
        ax.plot(xs, ys, ls=ls, marker=mk, color=col, lw=1.5, ms=5, mfc=col if filled else "white", mec=col,
                mew=1.2, label=label, zorder=3)
        if key == "g1":
            ax.fill_between(xs, lo, hi, color=col, alpha=0.10, lw=0)
        for x, (k, _) in zip(xe, extra):
            y1 = 100 * f(a[k][key])
            ax.plot([x], [y1], marker=mk, color=col, ms=5, mfc=col if filled else "white", mec=col, mew=1.2,
                    ls="none", zorder=3)
            if k == "single":
                ax.text(x + 0.2, y1, f"{y1:.0f}%", fontsize=6.3, va="center", color=C["ink"])
    for i, (k, _) in enumerate(order):
        ax.text(i, 100 * f(a[k]["g1"]) - 8.5, f"{100 * f(a[k]['g1']):.0f}%", ha="center", va="top", fontsize=6.3,
                fontweight="bold", color=C["chunked"])
    for x, (k, _) in zip(xe, extra):
        if k == "single_conv":
            ax.text(x, 100 * f(a[k]["g1"]) - 8.5, f"{100 * f(a[k]['g1']):.0f}%", ha="center", va="top", fontsize=6.3,
                    fontweight="bold", color=C["chunked"])
    for x in xe:
        ax.axvline(x - 0.62, color=C["muted"], lw=0.6, ls=(0, (2, 2)))
    ax.set_xticks(xs + xe)
    ax.set_xticklabels([lab for _, lab in order] + [lab for _, lab in extra], fontsize=6.6)
    ax.set_xlabel("Days written per call (fresh context per call)", fontsize=7.2)
    ax.xaxis.set_label_coords(0.31, -0.2)
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlim(-0.4, (xe[-1] if xe else len(order)) + 0.8)
    ax.set_ylabel("Share (%)")
    ax.set_title("(a) Validity and last-day compliance")
    ax.legend(loc="lower left", fontsize=6.2, handlelength=2.2, bbox_to_anchor=(0.0, 0.0))
    grid(ax)
    arms = [k for k, _ in order] + [k for k, _ in extra]
    labs = [lab for _, lab in order] + ["3, no\nreset" if k == "single_conv" else "whole\nplan" for k, _ in extra]
    tok = [f(a[k]["tokens"]) / 1000 for k in arms]
    cols = [C["chunked"]] * len(order) + [C["chunked"] if k == "single_conv" else C["single"] for k, _ in extra]
    bars = bx.bar(range(len(arms)), tok, color=cols, width=0.62)
    for bar, k in zip(bars, arms):
        if k == "single_conv":
            bar.set_hatch("///")
            bar.set_edgecolor("white")
    for i, k in enumerate(arms):
        bx.text(i, tok[i] + 1.2, f"{tok[i]:.0f}k" if compact else f"{tok[i]:.0f}k\n{f(a[k]['calls']):.0f} calls",
                ha="center", fontsize=6.2 if compact else 5.8)
    bx.set_xticks(range(len(arms)))
    bx.set_xticklabels(["3,\nno\nreset" if (compact and k == "single_conv") else lab for k, lab in zip(arms, labs)],
                       fontsize=6.4)
    bx.set_ylim(0, max(tok) * 1.25)
    bx.set_ylabel("Tokens per plan (thousands)")
    bx.set_title("(b) Compute")
    grid(bx)
    fig.tight_layout(w_pad=1.2)
    (save_fn or save)(fig, name)


# ------------------------------------------------------------------ J4: factorial, replication, heatmap
def fig_factorial():
    arms = rows(J / "factorial_arms.csv")
    runs = [r for r in rows(J / "runs.csv") if r["set"] in ("rq6", "rq6b")]
    sets = [s for s in ("rq6", "rq6b", "pooled") if any(r["set"] == s for r in arms)]
    titles = {"rq6": "(a) RQ6: trips L01–L12", "rq6b": "(b) RQ6b: 12 new trips", "pooled": "(c) Pooled: 24 trips"}
    fig = plt.figure(figsize=(6.5, 4.5))
    gs = fig.add_gridspec(2, len(sets), height_ratios=[1.25, 1], hspace=0.62, wspace=0.28)
    for j, s in enumerate(sets):
        ax = fig.add_subplot(gs[0, j])
        get = lambda arm, g="g0": next(r for r in arms if r["set"] == s and r["grader"] == g and r["arm"] == arm)  # noqa: E731
        for one, dbd, col, mk, lab, off in (("single", "single_dbd", C["single"], "o", "Generalist (1 agent)", -0.035),
                                            ("pipeline", "pipeline_dbd", C["team"], "s", "Specialists (5 agents)", 0.035)):
            ys = [100 * f(get(one)["valid"]), 100 * f(get(dbd)["valid"])]
            err = [[ys[0] - 100 * f(get(one)["lo"]), ys[1] - 100 * f(get(dbd)["lo"])],
                   [100 * f(get(one)["hi"]) - ys[0], 100 * f(get(dbd)["hi"]) - ys[1]]]
            ax.errorbar([0 + off, 1 + off], ys, yerr=err, color=col, marker=mk, ms=4.8, lw=1.6, capsize=2,
                        elinewidth=0.8, label=lab, zorder=3)
            ys1 = [100 * f(get(one, "g1")["valid"]), 100 * f(get(dbd, "g1")["valid"])]
            ax.plot([0 + off, 1 + off], ys1, color=col, marker=mk, ms=3.6, lw=0.9, ls=":", mfc="white", zorder=2)
            ax.text(1 + off + 0.08, ys[1], f"{ys[1]:.0f}%", fontsize=6.3, fontweight="bold", va="center")
            ax.text(0 + off + (-0.08 if one == "single" else 0.08), ys[0], f"{ys[0]:.0f}%", fontsize=6.3,
                    fontweight="bold", va="center", ha="right" if one == "single" else "left")
        for arm, mk in (("single_emph", "D"), ("single_restate", "v")):
            ax.plot([-0.66], [100 * f(get(arm)["valid"])], marker=mk, ms=4.3, mfc="white", mec=C["single"], mew=1.1,
                    ls="none", zorder=3)
        ax.set_xticks([-0.66, 0, 1])
        ax.set_xticklabels(["controls", "one call", "day by day"], fontsize=6.3)
        ax.set_xlim(-1.0, 1.45)
        ax.set_ylim(0, 108)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_title(titles[s], fontsize=7.8)
        grid(ax)
        if j == 0:
            ax.set_ylabel("Valid plans (%)")
            h = ax.get_legend_handles_labels()
            extra = [plt.Line2D([], [], marker="D", mfc="white", mec=C["single"], ls="none", ms=4.3,
                                label="control: + EVERY-day line"),
                     plt.Line2D([], [], marker="v", mfc="white", mec=C["single"], ls="none", ms=4.3,
                                label="control: + rules restated"),
                     plt.Line2D([], [], color=C["muted"], lw=0.9, ls=":", marker="o", mfc="white", ms=3.6,
                                label="strict grader")]
            fig.legend(handles=h[0] + extra, labels=h[1] + [e.get_label() for e in extra], loc="upper center",
                       ncol=5, fontsize=6.2, bbox_to_anchor=(0.5, 1.005), handlelength=1.6, columnspacing=1.0)
    hx = fig.add_subplot(gs[1, :])
    order = ["single", "single_emph", "single_restate", "single_dbd", "pipeline", "pipeline_dbd"]
    names = ["Single, one call", "  + EVERY-day line", "  + rules restated", "Single, day by day",
             "Team, one call", "Team, day by day"]
    trips = sorted({r["task_id"] for r in runs}, key=lambda t: (t > "L12", int(next(r["D"] for r in runs if r["task_id"] == t)), t))
    M = np.full((len(order), len(trips)), np.nan)
    for i, a in enumerate(order):
        for j, t in enumerate(trips):
            v = [int(r["g0"]) for r in runs if r["design"] == a and r["task_id"] == t]
            if v:
                M[i, j] = np.mean(v)
    im = hx.imshow(M, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    hx.set_yticks(range(len(order)))
    hx.set_yticklabels(names, fontsize=6.4)
    hx.set_xticks(range(len(trips)))
    hx.set_xticklabels([f"{next(r['D'] for r in runs if r['task_id'] == t)}" for t in trips], fontsize=6.0)
    hx.set_xlabel("Trip (label = trip length in days; left block: L01–L12, right block: new trips L13–L24)",
                  fontsize=6.8)
    n_first = sum(1 for t in trips if t <= "L12")
    if 0 < n_first < len(trips):
        hx.axvline(n_first - 0.5, color="white", lw=2.5)
    for sp in hx.spines.values():
        sp.set_visible(False)
    hx.set_title("(d) Valid plans per trip (share of 3 repeats, reported grader)", fontsize=7.8)
    cb = fig.colorbar(im, ax=hx, fraction=0.018, pad=0.012, ticks=[0, 1 / 3, 2 / 3, 1])
    cb.ax.set_yticklabels(["0/3", "1/3", "2/3", "3/3"], fontsize=6)
    cb.outline.set_visible(False)
    save(fig, "jf_factorial")


# ------------------------------------------------------------------ J5: dose-response vs trip length
def fig_dose():
    t = [r for r in rows(J / "dose_trips.csv") if r["model"] == "haiku_x3"]
    fits = rows(J / "dose_fit.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.35), sharey=True)
    mk = {"rq1L": "o", "rq5": "s", "rq6": "^", "rq6b": "v"}
    lab = {"rq1L": "15 benchmark trips", "rq5": "12 held-out trips", "rq6": "12 long trips", "rq6b": "12 new long trips"}
    for ax, g, title in zip(axes, ("g0", "g1"), ("(a) Reported grader", "(b) Strict grader")):
        sub = [r for r in t if r["grader"] == g]
        for s in mk:
            pts = [r for r in sub if r["set"] == s]
            if pts:
                x = np.array([f(r["D"]) for r in pts]) + RNG.uniform(-0.22, 0.22, len(pts))
                y = 100 * np.array([f(r["effect"]) for r in pts]) + RNG.uniform(-1.5, 1.5, len(pts))
                ax.plot(x, y, mk[s], color=C["chunked"], ms=3.6, alpha=0.45, mec="none", label=lab[s])
        for lo_d, hi_d in ((2, 3), (4, 6), (7, 9), (10, 14)):
            e = np.array([100 * f(r["effect"]) for r in sub if lo_d <= f(r["D"]) <= hi_d])
            if len(e) >= 3:
                bs = e[RNG.integers(0, len(e), (4000, len(e)))].mean(axis=1)
                xm = np.mean([f(r["D"]) for r in sub if lo_d <= f(r["D"]) <= hi_d])
                ax.errorbar(xm, e.mean(), yerr=[[e.mean() - np.percentile(bs, 2.5)], [np.percentile(bs, 97.5) - e.mean()]],
                            fmt="D", color=C["ink"], ms=5, capsize=2.5, elinewidth=0.9, zorder=5)
                ax.text(xm + 0.35, e.mean() + 4, f"{e.mean():+.0f}", fontsize=6.6, fontweight="bold")
        fit = next((r for r in fits if r["grader"] == g and r["sample"].startswith("Claude Haiku")), None)
        if fit:
            xx = np.array([2, 14])
            ax.plot(xx, 100 * (f(fit["intercept"]) + f(fit["slope_per_day"]) * xx), color=C["ink"], lw=1.0, ls="--")
            ax.text(0.97, 0.05, f"slope {100 * f(fit['slope_per_day']):+.1f} pts per day\n(95% CI {100 * f(fit['slope_lo']):+.1f} to "
                    f"{100 * f(fit['slope_hi']):+.1f}; {fit['trips']} trips)", transform=ax.transAxes, fontsize=6.4,
                    va="bottom", ha="right", color=C["ink"])
        ax.axhline(0, color=C["muted"], lw=0.6)
        ax.set_xlabel("Trip length (days)")
        ax.set_title(title)
        ax.set_xticks([2, 4, 6, 8, 10, 12, 14])
        ax.set_ylim(-75, 125)
        grid(ax)
    axes[0].set_ylabel("Day by day minus one call\n(valid plans, points, per trip)")
    h, l = axes[0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], marker="D", color=C["ink"], ls="none", ms=5, label="bin mean (95% CI)"))
    fig.legend(handles=h, loc="lower center", ncol=5, fontsize=6.3, bbox_to_anchor=(0.5, -0.07), handletextpad=0.3)
    fig.tight_layout(w_pad=0.8)
    save(fig, "jf_dose")


# ------------------------------------------------------------------ J6: cost and quality
def fig_pareto():
    c = rows(J / "cost_tripmate.csv")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.5, 2.55), gridspec_kw={"width_ratios": [1.2, 1]})
    names = {"single": "single, one call", "single_emph": "+ EVERY-day line", "single_restate": "+ rules restated",
             "single_dbd": "single, 3 days/call", "pipeline": "team, one call", "pipeline_dbd": "team, 3 days/call",
             "single_k1": "1 day/call", "single_k5": "5 days/call", "single_k7": "7 days/call",
             "single_kall": "all days in one call"}
    pts = [r for r in c if r["experiment"].startswith("TripMate long trips")
           and r["arm"] not in ("single_conv", "single_lastday")]
    chunk_lab = {"single_kall": "N = all", "single_k7": "7", "single_k5": "5", "single_dbd": "3", "single_k1": "1"}
    for r in pts:
        fam = "team" if r["arm"].startswith("pipeline") else ("single" if r["arm"] in ("single", "single_emph", "single_restate") else "chunked")
        x, y1, y0 = 100 * f(r["cost_usd"]), 100 * f(r["valid_g1"]), 100 * f(r["valid_g0"])
        ax.plot([x, x], [y1, y0], color=C[fam], lw=0.8, alpha=0.6)
        ax.plot(x, y0, "o", mfc="white", mec=C[fam], mew=1.1, ms=4.4)
        ax.plot(x, y1, "s" if fam == "team" else "o", color=C[fam], ms=5)
        if r["arm"] in chunk_lab:
            ax.text(x, min(y0, y1) - 4.5, chunk_lab[r["arm"]], fontsize=6.2, va="top", ha="center", color=C["chunked"],
                    fontweight="bold")
        elif r["arm"] == "pipeline_dbd":
            ax.text(x - 0.02, y1, names[r["arm"]] + " ", fontsize=5.9, va="center", ha="right", color=C["ink"])
        else:
            ax.text(x + 0.02, y1 - (4.0 if r["arm"] == "single" else 0.5), " " + names.get(r["arm"], r["arm"]),
                    fontsize=5.9, va="center", ha="left", color=C["ink"])
    ax.text(0.215, 106.5, "single agent: skeleton call, then N days per call", fontsize=6.2, color=C["chunked"],
            va="center", ha="left")
    ax.set_xlabel("Cost per plan (US cents, Claude Haiku 5.5)")
    ax.set_ylabel("Valid plans, long trips (%)")
    ax.set_ylim(-4, 112)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlim(0.2, 1.08)
    ax.set_title("(a) TripMate, 10\u201314-day trips")
    h = [plt.Line2D([], [], marker="o", color=C["muted"], ls="none", ms=5, label="strict grader"),
         plt.Line2D([], [], marker="o", mfc="white", mec=C["muted"], ls="none", ms=4.4, label="reported grader")]
    ax.legend(handles=h, loc="lower right", fontsize=6.2)
    grid(ax)
    cq = rows(P2 / "main" / "cost_quality.csv")
    lab = {"single": "single", "sequential": "sequential team", "supervisor": "supervisor hub",
           "supervisor_verify": "hub + LLM verifier"}
    col = {"single": C["single"], "sequential": C["team"], "supervisor": C["hub"], "supervisor_verify": C["verify"]}
    for r in cq:
        m = "Haiku" if "haiku" in r["model"] else "Sonnet"
        x, y = 100 * f(r["cost_usd_mean"]), 100 * f(r["final_pass"])
        bx.plot(x, y, "o" if m == "Haiku" else "^", color=col[r["condition"]], ms=5.5)
        bx.plot([x, x], [100 * f(r["fpr_ci_low"]), 100 * f(r["fpr_ci_high"])], color=col[r["condition"]], lw=0.8)
    for cond in lab:
        bx.plot([], [], "s", color=col[cond], ms=5, label=lab[cond])
    bx.plot([], [], "o", color=C["muted"], ms=5, label="Claude Haiku 5.5")
    bx.plot([], [], "^", color=C["muted"], ms=5, label="Claude Sonnet 5.5")
    bx.set_xscale("log")
    bx.set_xlabel("Cost per plan (US cents, log scale)")
    bx.set_ylabel("Final pass rate (%)")
    bx.set_title("(b) TravelPlanner, 180 queries")
    bx.legend(loc="upper center", fontsize=5.9, ncol=2, handletextpad=0.2, bbox_to_anchor=(0.5, -0.30),
              columnspacing=1.0)
    bx.set_ylim(55, 100)
    grid(bx)
    fig.tight_layout(w_pad=1.0)
    save(fig, "jf_pareto")


# ------------------------------------------------------------------ J7: specification curve
def fig_speccurve():
    s = [r for r in rows(J / "speccurve.csv")
         if not r["contrast"].endswith("g3")                                       # g3 ~ g0 on these trips
         and (r["effect"].startswith("roles") or not r["contrast"].endswith("g2"))]  # g2 = g1 except day counts
    effects = []
    for r in s:
        if r["effect"] not in effects:
            effects.append(r["effect"])
    sizes = [sum(1 for r in s if r["effect"] == e) for e in effects]
    fig, axes = plt.subplots(len(effects), 1, figsize=(6.5, 0.125 * sum(sizes) + 1.3), sharex=True,
                             gridspec_kw={"height_ratios": sizes, "hspace": 0.22})
    gcol = {"g0": C["ink"], "g1": C["team"], "g2": C["hub"]}
    gmk = {"g0": "o", "g1": "s", "g2": "^"}
    for ax, e in zip(np.atleast_1d(axes), effects):
        sub = sorted([r for r in s if r["effect"] == e], key=lambda r: f(r["diff"]))
        for i, r in enumerate(sub):
            g = r["contrast"].split("|")[-1].strip()
            ax.plot([100 * f(r["lo"]), 100 * f(r["hi"])], [i, i], color=gcol[g], lw=0.9)
            ax.plot(100 * f(r["diff"]), i, gmk[g], color=gcol[g], ms=3.8)
        ax.set_yticks(range(len(sub)))
        ax.set_yticklabels([r["contrast"].split("|")[0].strip().replace(" x3", "\u2020") for r in sub], fontsize=5.6)
        ax.axvline(0, color=C["muted"], lw=0.7)
        ax.set_title((e[0].upper() + e[1:]).replace(" - ", " \u2212 "), fontsize=7.4, loc="left")
        ax.set_ylim(-0.7, len(sub) - 0.3)
        grid(ax, "x")
    np.atleast_1d(axes)[-1].set_xlabel("Difference in valid plans (points), 95% paired bootstrap CI over trips")
    h = [plt.Line2D([], [], marker=gmk[g], color=gcol[g], ls="-", lw=0.9, ms=3.8, label=lab)
         for g, lab in (("g0", "reported grader"), ("g1", "strict grader"), ("g2", "strict + structural day count"))]
    np.atleast_1d(axes)[-1].legend(handles=h, loc="upper center", ncol=3, fontsize=6.6, bbox_to_anchor=(0.45, -0.42))
    save(fig, "jf_speccurve")


# ------------------------------------------------------------------ J8: plans before runs (timeline)
def fig_timeline():
    from datetime import datetime
    pv = json.loads((J / "provenance.json").read_text())
    tl = rows(J / "timeline.csv")
    t0 = datetime(2026, 12, 14, 12, 0)
    hrs = lambda s: (datetime.strptime(s[:19] if len(s) > 16 else s + ":00", "%Y-%m-%d %H:%M:%S") - t0).total_seconds() / 3600  # noqa: E731
    lanes = [("RQ4 one-factor bridges", [("rq4", None)], pv["plan_directory_created"], "plan file created"),
             ("RQ5 held-out trips", [("rq5", None)], pv["rq5_task_file_created"], "task file created"),
             ("RQ6 factorial", [("rq6", None)], pv["amendment4_clock"], "Amendment 4"),
             ("RQ6b, RQ7, RQ8", [("rq6b", None), ("rq7", None), ("rq8", None)], pv["amendment6_clock"], "Amendment 6"),
             ("RQ9 no context reset", [("rq9", None)], pv["amendment7_clock"], "Amendment 7"),
             ("RQ8b, RQ9b, RQ10, RQ11", [("rq8b", None), ("rq9b", None), ("rq10", None), ("rq11", None)],
              pv.get("amendment8_clock", pv["amendment7_clock"]), "Amendment 8")]
    fig, ax = plt.subplots(figsize=(6.5, 2.7))
    for i, (name, sets, plan, what) in enumerate(lanes):
        y = len(lanes) - 1 - i
        spans = [(hrs(r["first"]), hrs(r["last"])) for r in tl for s, _ in sets if r["set"] == s
                 and r["first"].startswith("2026-12-14")]
        if spans:
            a, b = min(s[0] for s in spans), max(s[1] for s in spans)
            ax.barh(y, max(b - a, 0.02), left=a, height=0.42, color=C["team"], alpha=0.85)
            ax.text(b + 0.03, y, "runs", fontsize=6.2, va="center", color=C["muted"])
        ph = hrs(plan)
        ax.plot(ph, y, "v", color=C["single"], ms=6.5, zorder=4)
        ax.text(ph, y + 0.30, what, fontsize=6.2, va="bottom", ha="center", color=C["ink"])
        ax.text(-0.02, y, name, fontsize=7, va="center", ha="right", transform=ax.get_yaxis_transform())
    ax.set_yticks([])
    ax.set_ylim(-0.6, len(lanes) - 0.15)
    ax.set_xlim(-0.05, 5.3)
    ax.set_xticks([0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5])
    ax.set_xticklabels(["12:00", "12:30", "13:00", "13:30", "14:00", "14:30", "15:00", "15:30", "16:00", "16:30", "17:00"],
                       fontsize=6.4)
    ax.set_xlabel("14 December 2026, UTC (from file-system and run-log timestamps)", fontsize=7)
    ax.spines["left"].set_visible(False)
    grid(ax, "x")
    fig.subplots_adjust(left=0.24)
    save(fig, "jf_timeline")


# ------------------------------------------------------------------ J9: TravelPlanner by trip length
def fig_part2_days(width=6.5, name="jf_part2_days", save_fn=None, legend_ax=1, legend_ncol=1, height=2.0):
    d = rows(P2 / "main" / "summary_by_days.csv")
    fig, axes = plt.subplots(1, 2, figsize=(width, height), sharey=True)
    lab = {"single": "Single + self-refine", "sequential": "Sequential team", "supervisor": "Supervisor hub",
           "supervisor_verify": "Hub + LLM verifier"}
    col = {"single": C["single"], "sequential": C["team"], "supervisor": C["hub"], "supervisor_verify": C["verify"]}
    mk = {"single": "o", "sequential": "s", "supervisor": "^", "supervisor_verify": "D"}
    for ax, m, title in zip(axes, ("haiku", "sonnet"), ("(a) Claude Haiku 5.5", "(b) Claude Sonnet 5.5")):
        for cond in lab:
            pts = sorted([r for r in d if m in r["model"] and r["condition"] == cond and r.get("fault", "none") in ("none", "")],
                         key=lambda r: int(r["days"]))
            if not pts:
                continue
            x = [int(r["days"]) for r in pts]
            y = [100 * f(r["final_pass"]) for r in pts]
            ax.plot(x, y, marker=mk[cond], color=col[cond], lw=1.5, ms=4.8, label=lab[cond])
            ax.fill_between(x, [100 * f(r["fpr_ci_low"]) for r in pts], [100 * f(r["fpr_ci_high"]) for r in pts],
                            color=col[cond], alpha=0.08, lw=0)
        ax.set_xticks([3, 5, 7])
        ax.set_xlabel("Trip length (days)")
        ax.set_title(title)
        ax.set_ylim(40, 102)
        grid(ax)
    axes[0].set_ylabel("Final pass rate (%)")
    extra = {"ncol": legend_ncol, "columnspacing": 0.8, "handlelength": 1.6} if legend_ncol > 1 else {}
    axes[legend_ax].legend(loc="lower left", fontsize=6.3, **extra)
    fig.tight_layout(w_pad=0.8)
    (save_fn or save)(fig, name)


if __name__ == "__main__":
    import sys
    todo = [fig_lastday, fig_markov, fig_chunks, fig_factorial, fig_dose, fig_pareto, fig_speccurve, fig_timeline,
            fig_part2_days]
    only = set(sys.argv[1:])
    for fn in todo:
        if only and fn.__name__ not in only:
            continue
        try:
            fn()
            print("ok", fn.__name__)
        except Exception as e:  # keep going so one missing input does not block the others
            import traceback
            print("FAILED", fn.__name__, type(e).__name__, e)
            traceback.print_exc(limit=1)
