"""All paper figures, from the generated result files only (run part1_stats.py and part2_extract.py first).

Palette validated for colour-vision deficiency (dataviz validate_palette.js, light mode): single agent
orange, pipeline / sequential blue, hub / supervisor aqua, verification yellow. Three of these are
below 3:1 contrast on white, so every mark carries a direct text label.
"""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "paper" / "figures"
P1 = ROOT / "part1_tripmate/experiments/results/results_regraded.csv"
P2 = ROOT / "part2_travelplanner/results"
C = {"single": "#f47230", "pipeline": "#257de0", "hub": "#00b894", "verify": "#f2a600", "ink": "#222222",
     "muted": "#6b6b6b", "grid": "#e6e6e6"}
SINGLE_SHADES = {"single": "#f47230", "single_2.5x": "#f7a072", "single_5x": "#fac9ab", "single_dbd": "#a8461a"}
RNG = np.random.default_rng(0)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": "#888888",
                     "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.color": C["muted"], "ytick.color": C["muted"], "axes.labelcolor": C["ink"],
                     "axes.titlesize": 8.5, "axes.titleweight": "bold", "legend.frameon": False,
                     "pdf.fonttype": 42, "ps.fonttype": 42})


def rows(path):
    return list(csv.DictReader(open(path, newline="", encoding="utf-8")))


def boot(d, reps=10_000):
    d = np.asarray(d, float)
    idx = RNG.integers(0, len(d), size=(reps, len(d)))
    m = d[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def tripmate_task_means(data, exp, model, design):
    acc = defaultdict(list)
    for r in data:
        if r["experiment"] == exp and r["model_key"] == model and r["condition"] == design:
            acc[r["task_id"]].append(int(r["valid_plan"]))
    return {t: np.mean(v) for t, v in acc.items()}


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- Figure 1: the flip
def fig_regimes(width=6.6, name="fig1_regimes", xlabel=None, row_h=0.44):
    p1 = [r for r in rows(P1) if r["status"] == "ok"]
    p2 = rows(ROOT / "results/part2/regime_points.csv")
    settings = []   # (label, single rate, [(design key, mean, lo, hi)], note)
    for model, label in (("llama8b", "TripMate · Llama 3.1 8B"), ("llama70b", "TripMate · Llama 3.3 70B"),
                         ("haiku", "TripMate · Claude Haiku 5.5"), ("haiku_L", "TripMate · Haiku, caps ×3†")):
        exp, mk = ("rq1L", "haiku") if model == "haiku_L" else ("rq1", model)
        single = tripmate_task_means(p1, exp, mk, "single")
        if not single:
            continue
        pts = []
        for d in ("pipeline", "hub"):
            other = tripmate_task_means(p1, exp, mk, d)
            tasks = sorted(set(single) & set(other))
            if not tasks:
                continue
            diffs = [other[t] - single[t] for t in tasks]
            lo, hi = boot(diffs)
            pts.append((d, float(np.mean(diffs)), lo, hi))
        sr = np.mean([single[t] for t in single])
        settings.append((label, sr, pts))
    for model, label in (("haiku", "TravelPlanner · Claude Haiku 5.5"), ("sonnet", "TravelPlanner · Claude Sonnet 5.5")):
        base = next(r for r in p2 if r["model"] == model and r["design"] == "single")
        pts = []
        for d, key in (("sequential-minus-single", "pipeline"), ("supervisor-minus-single", "hub")):
            r = next(x for x in p2 if x["model"] == model and x["design"] == d)
            pts.append((key, float(r["rate"]), float(r["lo"]), float(r["hi"])))
        settings.append((label, float(base["rate"]), pts))

    fig, ax = plt.subplots(figsize=(width, row_h * len(settings) + 0.55))
    ys = np.arange(len(settings))[::-1]
    for y, (label, sr, pts) in zip(ys, settings):
        for d, m, lo, hi in pts:
            off = 0.13 if d == "pipeline" else -0.13
            ax.plot([100 * lo, 100 * hi], [y + off] * 2, color=C[d], lw=1.6, solid_capstyle="round")
            ax.plot(100 * m, y + off, "o" if d == "pipeline" else "s", color=C[d], ms=5, mec="white", mew=0.6)
            ax.text(100 * hi + 1.0, y + off, f"{100 * m:+.0f}", va="center", fontsize=6.5, color=C["ink"])
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{label}\nsingle agent {100 * sr:.0f}%" for label, sr, _ in settings], fontsize=6.8)
    for t in ax.get_yticklabels():
        t.set_color(C["ink"])
    ax.axvline(0, color="#999999", lw=0.8)
    n_tp = sum(1 for label, _, _ in settings if label.startswith("TravelPlanner"))
    ax.axhspan(-0.5, n_tp - 0.5, color="#f3f3f3", zorder=-1)
    ax.set_xlim(-30, 62)
    ax.set_xticks([-20, -10, 0, 10, 20, 30, 40, 50])
    ax.set_xlabel(xlabel or "Team minus single agent: valid / passed plans (percentage points, 95% bootstrap CI over tasks)")
    ax.text(31, ys[0] + 0.62, "team better →", fontsize=6.5, color=C["muted"], ha="center")
    ax.text(-15, ys[0] + 0.62, "← single agent better", fontsize=6.5, color=C["muted"], ha="center")
    ax.plot([], [], "o-", color=C["pipeline"], label="Pipeline / sequential team")
    ax.plot([], [], "s-", color=C["hub"], label="Supervisor hub")
    ax.legend(loc="lower right", fontsize=6.3, ncol=1)
    ax.set_ylim(-0.6, ys[0] + 0.85)
    save(fig, name)


# --------------------------------------------------------------------------- Figure 2: mechanism (RQ4)
def fig_bridge(width=6.2, name="fig2_bridge", titles=None, height=2.2):
    s = rows(ROOT / "results/part1/design_summary.csv")
    arms = [("pipeline", "Team"), ("single", "1.25×"), ("single_2.5x", "2.5×"), ("single_5x", "5×"),
            ("single_dbd", "Day\nby day")]
    models = [("llama8b", "Llama 3.1 8B"), ("haiku", "Claude Haiku 5.5"), ("haiku_L", "Haiku, output caps ×3†")]
    if titles:
        models = [(m, t) for (m, _), t in zip(models, titles)]
    rl = [r for r in rows(P1) if r["status"] == "ok" and r["experiment"] == "rq1L" and r["tier"] in ("medium", "hard")]
    for d in ("pipeline", "single", "single_dbd", "hub"):
        rs = [r for r in rl if r["condition"] == d]
        if rs:
            s.append({"model": "haiku_L", "design": d, "valid_mh": np.mean([int(r["valid_plan"]) for r in rs]),
                      "tokens_mh": np.mean([int(r["tokens_total"]) for r in rs])})
    fig, axes = plt.subplots(1, len(models), figsize=(width, height), sharey=True,
                             gridspec_kw={"width_ratios": [5, 4, 3]})
    for ax, (mk, title) in zip(axes, models):
        present = [(d, lab) for d, lab in arms
                   if any(x["model"] == mk and x["design"] == d and str(x["valid_mh"]) not in ("", "nan") for x in s)]
        for i, (d, lab) in enumerate(present):
            r = next(x for x in s if x["model"] == mk and x["design"] == d)
            v = 100 * float(r["valid_mh"])
            color = C["pipeline"] if d == "pipeline" else SINGLE_SHADES[d]
            ax.bar(i, v, color=color, width=0.72, edgecolor="white", linewidth=0.8,
                   hatch="////" if d == "single_dbd" else None)
            ax.text(i, v + 2.5, f"{v:.0f}%", ha="center", fontsize=6.6, color=C["ink"], fontweight="bold")
        ax.set_xticks(range(len(present)))
        ax.set_xticklabels([a[1] for a in present], fontsize=6.2)
        n = len(present)
        ax.annotate("", xy=(0.62, -0.29), xytext=(n - 0.62, -0.29), xycoords=("data", "axes fraction"),
                    arrowprops=dict(arrowstyle="-", color=C["muted"], lw=0.6))
        ax.text((n - 1 + 1) / 2, -0.33, "single agent", ha="center", va="top", fontsize=6, color=C["muted"],
                transform=ax.get_xaxis_transform())
        ax.set_xlim(-0.6, n - 0.4)
        ax.set_title(title)
        ax.set_ylim(0, 110)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.grid(axis="y", color=C["grid"], lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Valid plans, medium + hard trips (%)")
    fig.tight_layout(w_pad=0.6)
    save(fig, name)


# --------------------------------------------------------------------------- Figure 3: Part 2 quality + cost
def fig_part2():
    s = rows(P2 / "main/summary_overall.csv")
    order = [("single", "Single + self-refine"), ("sequential", "Sequential team"), ("supervisor", "Supervisor hub"),
             ("supervisor_verify", "Supervisor + LLM verifier")]
    colors = {"single": C["single"], "sequential": C["pipeline"], "supervisor": C["hub"], "supervisor_verify": C["verify"]}
    models = [("claude-haiku-5-5", "Claude Haiku 5.5"), ("claude-sonnet-5-5", "Claude Sonnet 5.5")]
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 1.85), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    for j, (mk, mlabel) in enumerate(models):
        for i, (cond, lab) in enumerate(order):
            r = next(x for x in s if mk in x["model"] and x["condition"] == cond)
            y = (len(order) - i) + (0.18 if j == 0 else -0.18)
            v, lo, hi = (100 * float(r[k]) for k in ("final_pass", "fpr_ci_low", "fpr_ci_high"))
            ax.plot([lo, hi], [y, y], color=colors[cond], lw=1.5)
            ax.plot(v, y, "o" if j == 0 else "D", color=colors[cond], ms=4.2, mec="white", mew=0.5)
            ax.text(hi + 0.8, y, f"{v:.0f}%", va="center", fontsize=6.2)
    ax.set_yticks(range(len(order), 0, -1))
    ax.set_yticklabels([o[1] for o in order], fontsize=6.8)
    ax.set_xlabel("Final pass, TravelPlanner validation (95% CI)")
    ax.set_xlim(55, 104)
    ax.plot([], [], "o", color="#777777", label="Claude Haiku 5.5")
    ax.plot([], [], "D", color="#777777", label="Claude Sonnet 5.5")
    ax.legend(fontsize=6, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, handletextpad=0.2)
    ax.grid(axis="x", color=C["grid"], lw=0.5)
    ax = axes[1]
    cq = rows(P2 / "main/cost_quality.csv")
    for j, (mk, mlabel) in enumerate(models):
        for i, (cond, lab) in enumerate(order):
            r = next(x for x in cq if mk in x["model"] and x["condition"] == cond)
            v = float(r["cost_vs_single"])
            y = (len(order) - i) + (0.18 if j == 0 else -0.18)
            ax.barh(y, v, height=0.32, color=colors[cond], edgecolor="white")
            ax.text(v + 0.05, y, f"{v:.2f}×", va="center", fontsize=6.2)
    ax.set_yticks([])
    ax.set_xlabel("Cost per plan vs. single agent")
    ax.axvline(1, color="#999999", lw=0.6)
    ax.set_xlim(0, 5)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig3_part2")


# --------------------------------------------------------------------------- Figure 4: planted errors
def fig_errors(width=6.9, name="fig4_errors", titles=None, height=1.9):
    q = rows(ROOT / "results/part1/rq3_propagation.csv")
    fig, axes = plt.subplots(1, 2, figsize=(width, height), gridspec_kw={"width_ratios": [1, 1.1]})
    ax = axes[0]
    labels, i = [], 0
    for mk, ml in (("llama8b", "Llama 8B"), ("llama70b", "Llama 70B"), ("haiku", "Haiku")):
        # Llama: original no-check runs vs. re-runs with the corrected hotel checkpoint; Haiku: caps x3 (rq3L)
        off_exp, on_exp = ("rq3L", "rq3L") if mk == "haiku" else ("rq3", "rq3v2")
        for exp, v, lab, col in ((off_exp, "0", "no checks", C["pipeline"]), (on_exp, "1", "4 checkpoints", C["verify"])):
            r = next((x for x in q if x["model"] == mk and x["experiment"] == exp and x["verify"] == v), None)
            if r is None:
                continue
            rate = 100 * float(r["rate"])
            ax.barh(i, rate, color=col, height=0.7, edgecolor="white")
            ax.text(rate + 1.5, i, f"{r['reached']}/{r['runs']}", va="center", fontsize=6.2)
            labels.append(f"{ml} · {lab}")
            i += 1
    ax.set_yticks(range(i))
    ax.set_yticklabels(labels, fontsize=6.4)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Planted fact reached the final plan (%)")
    ax.set_title(titles[0] if titles else "TripMate pipeline (fake hotel or snowstorm)")
    ax = axes[1]
    prop = rows(P2 / "rq3/propagation.csv")
    names = {"single": "Single + self-refine", "sequential": "Sequential team", "supervisor": "Supervisor hub",
             "supervisor_verify": "Supervisor + LLM verifier", "supervisor_verify+guardrail": "Supervisor + rule guardrail"}
    cols = {"single": C["single"], "sequential": C["pipeline"], "supervisor": C["hub"],
            "supervisor_verify": C["verify"], "supervisor_verify+guardrail": C["verify"]}
    order = [k for k in names if any(r["condition"] == k for r in prop)]
    for i, k in enumerate(order):
        r = next(x for x in prop if x["condition"] == k)
        rate = 100 * float(r["rate"])
        ax.barh(i, rate, color=cols[k], height=0.7, edgecolor="white", hatch="///" if "guardrail" in k else None)
        ax.text(rate + 1.5, i, f"{r['propagated']}/{r['injected']}", va="center", fontsize=6.2)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([names[k] for k in order], fontsize=6.4)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Planted entity reached the final plan (%)")
    ax.set_title(titles[1] if titles else "TravelPlanner, Claude Haiku (canary entity)")
    fig.tight_layout(w_pad=1.2)
    save(fig, name)


# --------------------------------------------------------------------------- Figure 5: mechanism
DBD = "#7a2e0e"     # day-by-day (dark shade of the single-agent orange)


def fig_mechanism():
    """(a) Share of days that state the daily food rule, by position in the trip (pre-specified decay
    analysis, all plans with a daily rule); (b) RQ6 factorial, roles x decomposition, + two controls."""
    days = [r for r in rows(ROOT / "results/part1/decay_days.csv") if r["present"] == "1"]
    groups = [("One call: single agent", {"single", "single_2.5x", "single_5x"}, C["single"], "-", "o"),
              ("One call: team", {"pipeline", "hub"}, C["pipeline"], "-", "s"),
              ("One call, rules restated", {"single_restate"}, C["single"], ":", "D"),
              ("Day by day (single or team)", {"single_dbd", "pipeline_dbd"}, DBD, "-", "^")]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.3, 2.35), gridspec_kw={"width_ratios": [1.15, 1]})
    xs = [0, 1, 2]
    for label, designs, color, ls, mk in groups:
        sub = [r for r in days if r["design"] in designs]
        trips = sorted({r["task_id"] for r in sub})
        by_trip = defaultdict(lambda: defaultdict(list))
        for r in sub:
            by_trip[r["task_id"]][int(r["third"])].append(int(r["satisfied"]))
        means, lo, hi = [], [], []
        for k in xs:
            vals = [v for t in trips for v in by_trip[t][k]]
            means.append(100 * np.mean(vals))
            boots = []
            for _ in range(2000):
                samp = RNG.choice(trips, size=len(trips), replace=True)
                vv = [v for t in samp for v in by_trip[t][k]]
                boots.append(100 * np.mean(vv))
            lo.append(np.percentile(boots, 2.5))
            hi.append(np.percentile(boots, 97.5))
        ax.plot(xs, means, ls=ls, marker=mk, color=color, lw=1.6, ms=4.5, mfc="white" if ls == ":" else color,
                mec=color, zorder=3)
        ax.fill_between(xs, lo, hi, color=color, alpha=0.12, lw=0)
        n_plans = len({r["run_id"] for r in sub})
        ax.text(2.08, means[-1], f"{label}\n({n_plans} plans)", fontsize=6.0, color=C["ink"], va="center")
    ax.set_xticks(xs)
    ax.set_xticklabels(["first third", "middle third", "last third"], fontsize=6.8)
    ax.set_xlim(-0.15, 3.35)
    ax.set_ylim(55, 102)
    ax.set_ylabel("Days that state the daily food rule (%)")
    ax.set_title("(a) Rule decay across the trip")
    ax.grid(axis="y", color=C["grid"], lw=0.5)
    ax.set_axisbelow(True)

    arms = {r["arm"]: r for r in rows(ROOT / "results/part1/rq6_arms.csv") if r["grader"] == "lenient"}

    def pct(a, key="valid"):
        return 100 * float(arms[a][key])

    handles = []
    for arm_one, arm_dbd, color, label, mk, off in (
            ("single", "single_dbd", C["single"], "Generalist (1 agent)", "o", -0.035),
            ("pipeline", "pipeline_dbd", C["pipeline"], "Specialists (5 agents)", "s", 0.035)):
        xs2 = [0 + off, 1 + off]
        ys = [pct(arm_one), pct(arm_dbd)]
        err = [[ys[0] - pct(arm_one, "wilson_lo"), ys[1] - pct(arm_dbd, "wilson_lo")],
               [pct(arm_one, "wilson_hi") - ys[0], pct(arm_dbd, "wilson_hi") - ys[1]]]
        h = bx.errorbar(xs2, ys, yerr=err, color=color, marker=mk, ms=5, lw=1.6, capsize=2, elinewidth=0.8,
                        zorder=3, label=label)
        handles.append(h)
        bx.text(xs2[1] + 0.09, ys[1], f"{ys[1]:.0f}%", fontsize=6.6, fontweight="bold", ha="left", va="center")
        bx.text(xs2[0] + (-0.09 if arm_one == "single" else 0.09), ys[0], f"{ys[0]:.0f}%", fontsize=6.6,
                fontweight="bold", ha="right" if arm_one == "single" else "left", va="center")
    for arm, label, mk in (("single_emph", "control: + “EVERY day” line", "D"),
                           ("single_restate", "control: + rules restated", "v")):
        y = pct(arm)
        h, = bx.plot([-0.42], [y], marker=mk, ms=4.6, mfc="white", mec=C["single"], mew=1.2, ls="none",
                     zorder=3, label=f"{label} ({y:.0f}%)")
        handles.append(h)
    bx.legend(handles=handles, loc="upper left", fontsize=5.6, handlelength=1.4, borderaxespad=0.15,
              labelspacing=0.25)
    bx.set_xticks([-0.42, 0, 1])
    bx.set_xticklabels(["controls", "one call", "day by day"], fontsize=6.8)
    bx.set_xlim(-0.7, 1.45)
    bx.set_ylim(0, 138)
    bx.set_yticks([0, 20, 40, 60, 80, 100])
    bx.set_ylabel("Valid plans, 12 long trips (%)")
    bx.set_title("(b) Roles \u00d7 decomposition (RQ6)")
    bx.grid(axis="y", color=C["grid"], lw=0.5)
    bx.set_axisbelow(True)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig5_mechanism")


# --------------------------------------------------------------------------- Figure 6: prototype
def fig_prototype():
    """2 x 2 composite of TripMate Router screenshots (scripts/capture_prototype.py)."""
    from PIL import Image
    shots = [("a_routing.png", "(a) Parsed request and routing decision"),
             ("b_plan.png", "(b) Live plan, graded by zero-token checks"),
             ("c_leak.png", "(c) Replay, checkpoints off: false fact leaks"),
             ("d_block.png", "(d) Replay, checkpoints on: blocked")]
    imgs = [Image.open(FIG / "proto" / f).convert("RGB") for f, _ in shots]
    target_h = [int(min(im.height, im.width * 0.68)) for im in imgs]
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.75))
    for ax, im, h, (_, title) in zip(axes.flat, imgs, target_h, shots):
        ax.imshow(np.asarray(im.crop((0, 0, im.width, h))), interpolation="lanczos")
        ax.set_title(title, fontsize=7.4, loc="left", fontweight="bold", pad=3)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#bbbbbb")
            sp.set_linewidth(0.6)
    fig.tight_layout(h_pad=0.6, w_pad=0.6)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig6_prototype.pdf", bbox_inches="tight", dpi=400, metadata={"CreationDate": None})
    fig.savefig(FIG / "fig6_prototype.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    for f in (fig_regimes, fig_bridge, fig_part2, fig_errors, fig_mechanism, fig_prototype):
        try:
            f()
            print("ok", f.__name__)
        except Exception as e:  # keep going so one missing input does not block the others
            print("FAILED", f.__name__, type(e).__name__, e)
