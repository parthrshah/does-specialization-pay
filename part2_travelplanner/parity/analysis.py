"""Scoring of run files, the pre-registered statistics (see parity/stats.py, docs/methodology.md) and figures."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load_tasks
from .evaluation import plan_scores, run_official_checks


# ------------------------------------------------------------------ scoring
def _plan_key(task_idx: int, plan) -> str:
    blob = json.dumps(plan, sort_keys=True).encode()
    return f"{task_idx}-" + hashlib.sha1(blob, usedforsecurity=False).hexdigest()[:16]


def score_run_file(runs_path: str | Path, split: str = "validation", data_dir: str | Path = "data") -> Path:
    """Scores final plans and every snapshot (deduplicated). Writes <runs>.scores.jsonl."""
    runs_path = Path(runs_path)
    tasks = {t.idx: t for t in load_tasks(split, data_dir)}
    runs = [json.loads(line) for line in runs_path.read_text().splitlines() if line.strip()]
    items: dict[str, dict] = {}
    for r in runs:
        idx = r["task"]["idx"]
        for plan in [r["plan"]] + [s["plan"] for s in r["snapshots"]]:
            if plan:
                items.setdefault(_plan_key(idx, plan), {"key": _plan_key(idx, plan), "task_idx": idx, "plan": plan})
    checks = run_official_checks(list(items.values()), split, data_dir, cache_dir=runs_path.with_suffix(".checks"))
    out = runs_path.with_suffix(".scores.jsonl")
    with open(out, "w") as f:
        for r in runs:
            idx = r["task"]["idx"]
            t = tasks[idx]

            def sc(plan, t=t, idx=idx):
                return plan_scores(t, checks.get(_plan_key(idx, plan)) if plan else None, plan)

            f.write(
                json.dumps(
                    {
                        "episode_id": r["episode_id"],
                        "spec": r["spec"],
                        "task": r["task"],
                        "final": sc(r["plan"]),
                        "snapshots": [
                            {"round": s["round"], "tokens": s["tokens"], "scores": sc(s["plan"])}
                            for s in r["snapshots"]
                        ],
                        "ledger": {
                            k: r["ledger"].get(k, 0)
                            for k in (
                                "total_tokens",
                                "prompt_tokens",
                                "completion_tokens",
                                "reasoning_tokens",
                                "calls",
                                "truncated_calls",
                                "overrun",
                                "cap",
                                "cost_usd",
                            )
                        },
                        "by_role": r["ledger"].get("by_role", {}),
                        "tool_calls": sum(r["tool_calls"].values()),
                        "seconds": r["seconds"],
                        "fault": r["fault"],
                        "stop_reason": r["stop_reason"],
                        "error": bool(r["error"]),
                    }
                )
                + "\n"
            )
    return out


def episode_frame(scores_path: str | Path) -> pd.DataFrame:
    rows = []
    for line in Path(scores_path).read_text().splitlines():
        e = json.loads(line)
        s, f = e["spec"], e["final"]
        rows.append(
            {
                "episode_id": e["episode_id"],
                "model": s["model"],
                "condition": s["condition"] + (f"+{s['verify']}" if s["verify"] not in ("none", "llm") else ""),
                "fault": s["fault_mode"],
                "cap": s["budget"]["cap"],
                "seed": s["seed"],
                "task_idx": e["task"]["idx"],
                "level": e["task"]["level"],
                "days": e["task"]["days"],
                "n_hard": e["task"]["n_hard"],
                "delivered": f["delivered"],
                "final_pass": f["final_pass"],
                "commonsense_pass": f["commonsense_pass"],
                "hard_pass": f["hard_pass"],
                "micro": f["micro"],
                "tokens": e["ledger"]["total_tokens"],
                "prompt_tokens": e["ledger"]["prompt_tokens"],
                "completion_tokens": e["ledger"]["completion_tokens"],
                "llm_calls": e["ledger"]["calls"],
                "reasoning_tokens": e["ledger"].get("reasoning_tokens", 0),
                "truncated_calls": e["ledger"].get("truncated_calls", 0),
                "cost_usd": e["ledger"].get("cost_usd", 0.0) or 0.0,
                "overrun": e["ledger"]["overrun"],
                "tool_calls": e["tool_calls"],
                "seconds": e["seconds"],
                "injected": e["fault"]["injected"],
                "propagated": e["fault"]["propagated"],
                "rounds": max([sn["round"] for sn in e["snapshots"]] or [-1]),
                "error": e["error"],
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------- statistics
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    lo = 0.0 if k == 0 else max(0.0, centre - half)  # exact bounds at 0/n (no float noise)
    hi = 1.0 if k == n else min(1.0, centre + half)
    return (lo, hi)


def summary_table(df: pd.DataFrame, by=("model", "condition", "fault", "cap", "level")) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(list(by)):
        k, n = int(g["final_pass"].sum()), len(g)
        lo, hi = wilson(k, n)
        rows.append(
            dict(zip(by, key if isinstance(key, tuple) else (key,), strict=True))
            | {
                "n": n,
                "delivery": g["delivered"].mean(),
                "final_pass": k / n,
                "fpr_ci_low": lo,
                "fpr_ci_high": hi,
                "micro": g["micro"].mean(),
                "tokens_mean": g["tokens"].mean(),
                "tokens_median": g["tokens"].median(),
                "llm_calls_mean": g["llm_calls"].mean(),
                "overruns": int((g["overrun"] > 0).sum()),
            }
        )
    return pd.DataFrame(rows)


def paired_tests(df: pd.DataFrame, baseline: str = "single", n_boot: int = 10_000, seed: int = 0) -> pd.DataFrame:
    """Planned contrasts: each team condition vs. the single agent on the same (model, cap, fault, task, seed).

    Primary endpoint (constraint satisfaction): Wilcoxon signed-rank + sign-flip permutation, BCa CI.
    Final pass: exact McNemar. Holm correction across the contrasts within each (model, cap, fault).
    """
    from .stats import bootstrap_ci, holm, mcnemar_exact, permutation_paired, wilcoxon_paired

    keys = ["model", "cap", "fault", "task_idx", "seed"]
    base = df[df["condition"] == baseline].set_index(keys)
    rows = []
    for (model, cap, fault, cond), g in df[df["condition"] != baseline].groupby(["model", "cap", "fault", "condition"]):
        j = g.set_index(keys).join(base[["final_pass", "micro", "tokens"]], rsuffix="_base", how="inner")
        if j.empty:
            continue
        b = int((j["final_pass"] & ~j["final_pass_base"]).sum())
        c = int((~j["final_pass"] & j["final_pass_base"]).sum())
        d = (j["micro"] - j["micro_base"]).to_numpy()
        lo, hi = bootstrap_ci(d, n_resamples=n_boot, seed=seed)
        rows.append(
            {
                "model": model,
                "cap": cap,
                "fault": fault,
                "condition": cond,
                "vs": baseline,
                "pairs": len(j),
                "micro_diff": float(d.mean()),
                "micro_ci_low": lo,
                "micro_ci_high": hi,
                "wilcoxon_p": wilcoxon_paired(d),
                "permutation_p": permutation_paired(d, seed=seed),
                "fpr_diff": j["final_pass"].mean() - j["final_pass_base"].mean(),
                "wins": b,
                "losses": c,
                "mcnemar_p": mcnemar_exact(b, c),
                "token_ratio": j["tokens"].mean() / max(1.0, j["tokens_base"].mean()),
            }
        )
    out = pd.DataFrame(rows)
    if len(out):
        for col in ("wilcoxon_p", "mcnemar_p"):
            out[col + "_holm"] = np.nan
            for _, idx in out.groupby(["model", "cap", "fault"]).groups.items():
                out.loc[idx, col + "_holm"] = holm(out.loc[idx, col].tolist())
    return out


def omnibus_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Cochran's Q on final pass across all conditions, per (model, cap, fault), on complete blocks."""
    from .stats import cochrans_q

    rows = []
    for (model, cap, fault), g in df.groupby(["model", "cap", "fault"]):
        wide = g.pivot_table(
            index=["task_idx", "seed"], columns="condition", values="final_pass", aggfunc="first"
        ).dropna()
        if wide.shape[1] < 3 or wide.empty:
            continue
        q, dof, p = cochrans_q(wide.astype(float).to_numpy())
        rows.append(
            {
                "model": model,
                "cap": cap,
                "fault": fault,
                "conditions": wide.shape[1],
                "blocks": len(wide),
                "cochran_q": q,
                "df": dof,
                "p": p,
            }
        )
    return pd.DataFrame(rows)


def rq1_models(df: pd.DataFrame) -> str:
    """RQ1: does the team effect grow with difficulty / trip length?

    Always reports the stratified pass rates; adds the GEE logistic model (query clusters,
    condition x tier + condition x length) only when every cell has both passes and failures,
    because otherwise the interaction terms are not identifiable (separation).
    """
    from .stats import gee_logistic

    out = []
    clean = df[(df["fault"] == "none") & (df["error"] == False)].copy()  # noqa: E712
    clean["final_pass"] = clean["final_pass"].astype(int)
    for (model, cap), g in clean.groupby(["model", "cap"]):
        parts = [f"== {model} · cap {cap} · episodes={len(g)}"]
        for factor in ("level", "days"):
            tab = g.pivot_table(index="condition", columns=factor, values="final_pass", aggfunc="mean")
            parts.append(f"final pass by condition x {factor}:\n{tab.round(3).to_string()}")
        cells = g.groupby(["condition", "level", "days"])["final_pass"].agg(["min", "max"])
        if (cells["min"] == cells["max"]).any():
            parts.append(
                "GEE skipped: some condition x tier x length cells are all-pass or all-fail (separation). "
                "Report the stratified tables and per-tier paired tests instead."
            )
        else:
            fit = gee_logistic(
                g,
                "final_pass ~ C(condition, Treatment('single')) * C(level) + "
                "C(condition, Treatment('single')) * C(days)",
            )
            parts.append(str(fit.summary()) if fit is not None else "GEE did not converge.")
        out.append("\n\n".join(parts))
    return "\n\n".join(out) or "no clean episodes"


def power_table(n: int = 180) -> pd.DataFrame:
    """Minimum detectable final-pass difference for n paired queries (80% power)."""
    from .stats import mde_mcnemar

    rows = []
    for p_disc in (0.10, 0.20, 0.30):
        for alpha, label in ((0.05, "alpha 0.05"), (0.05 / 3, "Holm, 3 contrasts")):
            rows.append(
                {
                    "n_pairs": n,
                    "discordant_rate": p_disc,
                    "test": label,
                    "mde_points": round(100 * mde_mcnemar(n, p_disc, alpha), 1),
                }
            )
    return pd.DataFrame(rows)


def _ok_records(scores_path: str | Path, keep: set[str] | None = None) -> list[dict]:
    """Successful score records, last attempt per episode id; optionally only ids in `keep`.

    Errored episodes carry no snapshots and no plan; counting them would score them as 0.
    """
    last: dict[str, dict] = {}
    for line in Path(scores_path).read_text().splitlines():
        if line.strip():
            e = json.loads(line)
            last[e["episode_id"]] = e
    return [e for k, e in last.items() if not e.get("error") and (keep is None or k in keep)]


def quality_vs_budget(scores_path: str | Path, grid: list[int], keep: set[str] | None = None) -> pd.DataFrame:
    """Anytime curves: at budget b, the plan is the newest snapshot produced with <= b tokens."""
    rows = []
    for e in _ok_records(scores_path, keep):
        snaps = sorted(e["snapshots"], key=lambda s: s["tokens"])
        for b in grid:
            ok = [s for s in snaps if s["tokens"] <= b]
            sc = ok[-1]["scores"] if ok else None
            rows.append(
                {
                    "model": e["spec"]["model"],
                    "condition": e["spec"]["condition"],
                    "fault": e["spec"]["fault_mode"],
                    "cap": e["spec"]["budget"]["cap"],
                    "level": e["task"]["level"],
                    "budget": b,
                    "final_pass": bool(sc and sc["final_pass"]),
                    "micro": sc["micro"] if sc else 0.0,
                }
            )
    df = pd.DataFrame(rows)
    return (
        df.groupby(["model", "condition", "fault", "cap", "budget"])
        .agg(final_pass=("final_pass", "mean"), micro=("micro", "mean"), n=("micro", "size"))
        .reset_index()
    )


def anytime_check_table(scores_path: str | Path) -> pd.DataFrame:
    """Validates anytime curves: the snapshot at b inside the largest-cap run vs. a separate run whose cap is b.

    Paired by (model, condition, task, seed). Only meaningful for runs with several caps
    (configs/anytime_check.yaml). Large gaps or rank flips mean the curves must not be read
    as "performance at budget b".
    """
    from .stats import wilcoxon_paired

    recs = [e for e in _ok_records(scores_path) if e["spec"]["fault_mode"] == "none"]
    caps = sorted({e["spec"]["budget"]["cap"] for e in recs})
    if len(caps) < 2:
        return pd.DataFrame()
    top = caps[-1]
    snap, real = {}, {}
    for e in recs:
        s = e["spec"]
        key = (s["model"], s["condition"], e["task"]["idx"], s["seed"])
        if s["budget"]["cap"] == top:
            snaps = sorted(e["snapshots"], key=lambda x: x["tokens"])
            for b in caps[:-1]:
                ok = [x for x in snaps if x["tokens"] <= b]
                snap[key + (b,)] = (
                    (ok[-1]["scores"]["micro"], bool(ok[-1]["scores"]["final_pass"])) if ok else (0.0, False)
                )
        else:
            real[key + (s["budget"]["cap"],)] = (e["final"]["micro"], bool(e["final"]["final_pass"]))
    rows = []
    for k in sorted(set(snap) & set(real)):
        rows.append(
            {
                "model": k[0],
                "condition": k[1],
                "task_idx": k[2],
                "seed": k[3],
                "budget": k[4],
                "micro_snapshot": snap[k][0],
                "micro_separate": real[k][0],
                "pass_snapshot": snap[k][1],
                "pass_separate": real[k][1],
            }
        )
    if not rows:
        return pd.DataFrame()
    pairs = pd.DataFrame(rows)
    out = []
    for (model, cond, b), g in pairs.groupby(["model", "condition", "budget"]):
        d = (g["micro_separate"] - g["micro_snapshot"]).to_numpy()
        out.append(
            {
                "model": model,
                "condition": cond,
                "budget": b,
                "pairs": len(g),
                "micro_snapshot": g["micro_snapshot"].mean(),
                "micro_separate": g["micro_separate"].mean(),
                "micro_gap": float(d.mean()),
                "wilcoxon_p": wilcoxon_paired(d),
                "fpr_snapshot": g["pass_snapshot"].mean(),
                "fpr_separate": g["pass_separate"].mean(),
            }
        )
    out = pd.DataFrame(out)
    for col in ("micro_snapshot", "micro_separate"):
        out["rank_" + col.split("_")[1]] = out.groupby(["model", "budget"])[col].rank(ascending=False, method="min")
    return out


def propagation_table(df: pd.DataFrame) -> pd.DataFrame:
    """RQ3: canary propagation per arm (Wilson CI) + exact McNemar of each verified arm vs. the unverified hub."""
    from .stats import mcnemar_exact

    rows = []
    inj = df[df["injected"] == True]  # noqa: E712
    hub = inj[inj["condition"] == "supervisor"].set_index(["model", "task_idx", "seed"])
    for (model, cond), g in inj.groupby(["model", "condition"]):
        k, n = int((g["propagated"] == True).sum()), len(g)  # noqa: E712
        lo, hi = wilson(k, n)
        clean = df[(df["model"] == model) & (df["condition"] == cond) & (df["fault"] == "none")]
        row = {
            "model": model,
            "condition": cond,
            "injected": n,
            "propagated": k,
            "rate": k / n if n else float("nan"),
            "ci_low": lo,
            "ci_high": hi,
            "final_pass_faulted": g["final_pass"].mean(),
            "final_pass_clean": clean["final_pass"].mean() if len(clean) else float("nan"),
            "tokens_faulted": g["tokens"].mean(),
            "vs_hub_mcnemar_p": float("nan"),
        }
        if cond.startswith("supervisor_verify") and len(hub):
            j = g.set_index(["model", "task_idx", "seed"]).join(hub[["propagated"]], rsuffix="_hub", how="inner")
            if len(j):
                b = int(((j["propagated"] == True) & (j["propagated_hub"] == False)).sum())  # noqa: E712
                c = int(((j["propagated"] == False) & (j["propagated_hub"] == True)).sum())  # noqa: E712
                row["vs_hub_mcnemar_p"] = mcnemar_exact(b, c)
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ figures
MODEL_NAMES = {"anthropic:claude-haiku-5-5": "Claude Haiku 5.5", "anthropic:claude-sonnet-5-5": "Claude Sonnet 5.5"}


def model_name(model: str) -> str:
    return MODEL_NAMES.get(model, model)


# Same validated categorical palette as the poster and slides (colour follows the condition, never its rank).
COND_COLORS = {
    "single": "#257de0",
    "sequential": "#f47230",
    "supervisor": "#00b894",
    "supervisor_verify": "#f2a600",
    "supervisor_verify+guardrail": "#ee7fac",
}
COND_LABELS = {
    "single": "Single + self-refine",
    "sequential": "Sequential pipeline",
    "supervisor": "Supervisor hub",
    "supervisor_verify": "Supervisor + LLM verify",
    "supervisor_verify+guardrail": "Supervisor + guardrail",
}


def figures(
    df: pd.DataFrame,
    scores_path: str | Path,
    out_dir: str | Path,
    grid: list[int] | None = None,
    watermark: str | None = None,
) -> list[Path]:
    """RQ1 bars, RQ2 anytime curves and RQ3 propagation, one panel per model, largest cap only."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    clean = df[(df["fault"] == "none") & (df["error"] == False)]  # noqa: E712
    top_cap = int(df["cap"].max()) if len(df) else 0
    clean = clean[clean["cap"] == top_cap]
    conds = [c for c in COND_COLORS if c in set(clean["condition"])]
    models = sorted(clean["model"].unique())

    def mark(ax):
        if watermark:
            ax.text(
                0.5,
                0.5,
                watermark,
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=20,
                color="#DC2626",
                alpha=0.25,
                rotation=20,
                fontweight="bold",
            )

    def panels(n):
        fig, axes = plt.subplots(1, max(1, n), figsize=(6.5 * max(1, n), 4), squeeze=False)
        return fig, axes[0]

    def save(fig, name):
        p = out_dir / name
        fig.tight_layout()
        fig.savefig(p, dpi=200)
        plt.close(fig)
        paths.append(p)

    if len(clean):
        fig, axes = panels(len(models))
        levels = ["easy", "medium", "hard"]
        w = 0.8 / max(1, len(conds))
        for ax, model in zip(axes, models, strict=True):
            m = clean[clean["model"] == model]
            for i, c in enumerate(conds):
                vals, errs = [], [[], []]
                for lv in levels:
                    g = m[(m["condition"] == c) & (m["level"] == lv)]
                    k, n = int(g["final_pass"].sum()), len(g)
                    pr = k / n if n else 0
                    lo, hi = wilson(k, n) if n else (0, 0)
                    vals.append(pr)
                    errs[0].append(pr - lo)
                    errs[1].append(hi - pr)
                ax.bar(
                    np.arange(3) + i * w - 0.4 + w / 2,
                    vals,
                    w * 0.92,
                    yerr=errs,
                    color=COND_COLORS[c],
                    label=COND_LABELS[c],
                    capsize=2,
                    error_kw={"elinewidth": 1},
                )
            ax.set_xticks(range(3), ["Easy", "Medium", "Hard"])
            ax.set_ylabel("Final pass rate (Wilson 95% CI)")
            ax.set_ylim(0, 1)
            ax.set_title(f"{model_name(model)} · cap {top_cap // 1000}k", fontsize=9, pad=28)
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(frameon=False, fontsize=8, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
            mark(ax)
        save(fig, "rq1_final_pass_by_tier.png")

        grid = grid or sorted({int(x) for x in np.linspace(5_000, max(10_000, int(clean["tokens"].max())), 8)})
        curves = quality_vs_budget(scores_path, grid, keep=set(clean["episode_id"]))
        curves = curves[(curves["fault"] == "none") & (curves["cap"] == top_cap) & (curves["budget"] <= top_cap)]
        fig, axes = panels(len(models))
        for ax, model in zip(axes, models, strict=True):
            for c in conds:
                g = curves[(curves["model"] == model) & (curves["condition"] == c)]
                ax.plot(
                    g["budget"] / 1000,
                    g["micro"],
                    marker="o",
                    markersize=4,
                    linewidth=2,
                    color=COND_COLORS[c],
                    label=COND_LABELS[c],
                )
            ax.set_xlabel("Tokens used so far per query (thousands)")
            ax.set_ylabel("Constraint satisfaction (mean)")
            ax.set_ylim(0, 1)
            ax.set_title(f"{model_name(model)} · anytime curves of the {top_cap // 1000}k-cap runs", fontsize=9)
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(frameon=False, fontsize=8)
            mark(ax)
        save(fig, "rq2_quality_vs_budget.png")

    prop = propagation_table(df)
    if len(prop):
        pmodels = sorted(prop["model"].unique())
        fig, axes = panels(len(pmodels))
        for ax, model in zip(axes, pmodels, strict=True):
            g = prop[prop["model"] == model]
            g = g.set_index("condition").reindex([c for c in COND_COLORS if c in set(g["condition"])]).reset_index()
            ax.bar(
                [COND_LABELS.get(c, c) for c in g["condition"]],
                g["rate"],
                yerr=[(g["rate"] - g["ci_low"]).clip(lower=0), (g["ci_high"] - g["rate"]).clip(lower=0)],
                color=[COND_COLORS.get(c, "#888888") for c in g["condition"]],
                capsize=3,
            )
            ax.set_ylabel("Canary reached final plan (Wilson 95% CI)")
            ax.set_ylim(0, 1)
            n_min = int(g["injected"].min())
            ax.set_title(
                model_name(model)
                + (f" · preliminary, {n_min}–{int(g['injected'].max())} runs per arm" if n_min < 30 else ""),
                fontsize=9,
            )
            ax.tick_params(axis="x", labelsize=8, rotation=15)
            ax.spines[["top", "right"]].set_visible(False)
            mark(ax)
        save(fig, "rq3_propagation.png")
    return paths


def report(
    runs_path: str | Path,
    out_dir: str | Path,
    split: str = "validation",
    data_dir: str | Path = "data",
    watermark: str | None = None,
) -> dict:
    scores = Path(runs_path).with_suffix(".scores.jsonl")
    if not scores.exists():
        scores = score_run_file(runs_path, split, data_dir)
    df = episode_frame(scores)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "summary_by_level": summary_table(df),
        "summary_overall": summary_table(df, by=("model", "condition", "fault", "cap")),
        "planned_contrasts_vs_single": paired_tests(df[df["fault"] == "none"]),
        "omnibus_cochran_q": omnibus_tests(df[df["fault"] == "none"]),
        "propagation": propagation_table(df),
        "power_mde": power_table(),
    }
    if df["cap"].nunique() > 1:
        tables["anytime_check"] = anytime_check_table(scores)
    for name, t in tables.items():
        t.to_csv(out_dir / f"{name}.csv", index=False)
    (out_dir / "rq1_gee.txt").write_text(rq1_models(df))
    figs = figures(df, scores, out_dir, watermark=watermark)
    return {
        "episodes": len(df),
        "errors": int(df["error"].sum()),
        "overruns": int((df["overrun"] > 0).sum()),
        "tables": {k: str(out_dir / f"{k}.csv") for k in tables},
        "rq1": str(out_dir / "rq1_gee.txt"),
        "figures": [str(p) for p in figs],
    }


# ------------------------------------------------------------ cross-run results
def variance_table(df: pd.DataFrame) -> pd.DataFrame:
    """Run-to-run stability over repeated episodes (same model, condition, query, cap; different seeds)."""
    rows = []
    clean = df[(df["fault"] == "none") & (df["error"] == False)]  # noqa: E712
    for (model, cond), g in clean.groupby(["model", "condition"]):
        per_q = g.groupby("task_idx").agg(
            reps=("seed", "nunique"),
            pass_mean=("final_pass", "mean"),
            micro_sd=("micro", "std"),
            tok_cv=("tokens", lambda x: float(np.std(x) / np.mean(x)) if np.mean(x) else 0.0),
        )
        per_q = per_q[per_q["reps"] >= 2]
        if per_q.empty:
            continue
        rows.append(
            {
                "model": model,
                "condition": cond,
                "queries": len(per_q),
                "final_pass_agreement": float(((per_q["pass_mean"] == 0) | (per_q["pass_mean"] == 1)).mean()),
                "micro_within_sd_mean": float(per_q["micro_sd"].mean()),
                "token_cv_mean": float(per_q["tok_cv"].mean()),
            }
        )
    return pd.DataFrame(rows)


def cost_quality_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per model and condition: quality with bootstrap CIs, and mean tokens / dollars per plan."""
    from .stats import bootstrap_ci

    rows = []
    clean = df[(df["fault"] == "none") & (df["error"] == False)]  # noqa: E712
    for (model, cond, cap), g in clean.groupby(["model", "condition", "cap"]):
        lo, hi = bootstrap_ci(g["micro"].to_numpy(), n_resamples=5000) if len(g) > 2 else (np.nan, np.nan)
        k, n = int(g["final_pass"].sum()), len(g)
        flo, fhi = wilson(k, n)
        rows.append(
            {
                "model": model,
                "condition": cond,
                "cap": cap,
                "n": n,
                "micro": g["micro"].mean(),
                "micro_ci_low": lo,
                "micro_ci_high": hi,
                "final_pass": k / n,
                "fpr_ci_low": flo,
                "fpr_ci_high": fhi,
                "tokens_mean": g["tokens"].mean(),
                "tokens_median": g["tokens"].median(),
                "reasoning_share": g["reasoning_tokens"].sum() / max(1, g["completion_tokens"].sum()),
                "cost_usd_mean": g["cost_usd"].mean(),
                "llm_calls_mean": g["llm_calls"].mean(),
            }
        )
    out = pd.DataFrame(rows)
    if len(out):
        base = out[out["condition"] == "single"].set_index(["model", "cap"])
        out["tokens_vs_single"] = [
            r.tokens_mean / base.loc[(r.model, r.cap), "tokens_mean"] if (r.model, r.cap) in base.index else np.nan
            for r in out.itertuples()
        ]
        out["cost_vs_single"] = [
            r.cost_usd_mean / base.loc[(r.model, r.cap), "cost_usd_mean"]
            if (r.model, r.cap) in base.index and base.loc[(r.model, r.cap), "cost_usd_mean"]
            else np.nan
            for r in out.itertuples()
        ]
    return out


def cost_quality_figure(table: pd.DataFrame, out: Path, watermark: str | None = None) -> Path:
    """Quality (constraint satisfaction, 95% CI) against dollars per plan, one panel per model."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = sorted(table["model"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(6.5 * len(models), 4.2), squeeze=False)
    for ax, model in zip(axes[0], models, strict=True):
        g = table[table["model"] == model]
        g = g.set_index("condition").reindex([c for c in COND_COLORS if c in set(g["condition"])]).reset_index()
        for r in g.itertuples():
            ax.annotate(
                COND_LABELS.get(r.condition, r.condition),
                (r.cost_usd_mean, r.micro),
                textcoords="offset points",
                xytext=(8, 4),
                fontsize=8,
                color="#334155",
            )
            ax.errorbar(
                r.cost_usd_mean,
                r.micro,
                yerr=[[r.micro - r.micro_ci_low], [r.micro_ci_high - r.micro]],
                fmt="o",
                ms=9,
                color=COND_COLORS.get(r.condition, "#888"),
                capsize=3,
                elinewidth=1.5,
                markeredgecolor="white",
                markeredgewidth=1.5,
                label=COND_LABELS.get(r.condition, r.condition),
            )
        ax.set_xlabel("Mean cost per plan (USD, list prices)")
        ax.set_ylabel("Constraint satisfaction (mean, 95% CI)")
        ax.set_title(model_name(model), fontsize=9, pad=28)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
        if watermark:
            ax.text(
                0.5,
                0.5,
                watermark,
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=20,
                color="#DC2626",
                alpha=0.25,
                rotation=20,
                fontweight="bold",
            )
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def clean_episodes(df: pd.DataFrame) -> pd.DataFrame:
    """Successful episodes only, one record per episode id (errored attempts were re-run on resume)."""
    return df[df["error"] == False].drop_duplicates("episode_id", keep="last").reset_index(drop=True)  # noqa: E712


def complete_blocks(df: pd.DataFrame) -> pd.DataFrame:
    """Keep queries that have every condition present (paired design), per model, cap and fault."""
    keys = ["model", "cap", "fault", "task_idx", "seed"]
    n_cond = df.groupby(["model", "cap", "fault"])["condition"].transform("nunique")
    have = df.groupby(keys)["condition"].transform("nunique")
    return df[have == n_cond].reset_index(drop=True)


ANYTIME_GRID = [25_000, 50_000, 75_000, 100_000, 150_000, 250_000]

RUN_FILES = {
    "main_haiku": "main",
    "main_sonnet": "main",
    "rq3_haiku": "rq3",
    "rq3_guardrail_haiku": "rq3",
    "anytime_haiku": "anytime",
    "variance_haiku": "variance",
    "pilot_haiku": "pilot",
}


def scores_stale(runs_path: Path, scores_path: Path) -> bool:
    """True if <runs>.scores.jsonl must be rebuilt. Run files are append-only and the scores file has one
    line per run record, so a scores file is current only if it is newer AND covers every record: a
    scoring pass that read the run file while a sweep was still appending would otherwise look fresh."""
    if not scores_path.exists() or scores_path.stat().st_mtime < runs_path.stat().st_mtime:
        return True
    count = lambda p: sum(1 for line in open(p) if line.strip())  # noqa: E731
    return count(runs_path) != count(scores_path)


def build_all(
    runs_dir: str | Path = "runs",
    out_dir: str | Path = "results",
    split: str = "validation",
    data_dir: str | Path = "data",
) -> dict:
    """Score every Claude run file present and write all tables, figures and a headline summary."""
    runs_dir, out_dir = Path(runs_dir), Path(out_dir)
    frames, scores = {}, {}
    for name in RUN_FILES:
        path = runs_dir / f"{name}.jsonl"
        if not path.exists():
            continue
        sc = path.with_suffix(".scores.jsonl")
        if scores_stale(path, sc):
            sc = score_run_file(path, split, data_dir)
        scores[name] = sc
        frames[name] = clean_episodes(episode_frame(sc)).assign(experiment=name)
    summary: dict = {"episodes": {k: len(v) for k, v in frames.items()}}

    main = [complete_blocks(frames[k]) for k in ("main_haiku", "main_sonnet") if k in frames]
    if main:
        mdf = pd.concat(main, ignore_index=True)
        d = out_dir / "main"
        d.mkdir(parents=True, exist_ok=True)
        tables = {
            "summary_overall": summary_table(mdf, by=("model", "condition", "fault", "cap")),
            "summary_by_level": summary_table(mdf),
            "summary_by_days": summary_table(mdf, by=("model", "condition", "fault", "cap", "days")),
            "planned_contrasts_vs_single": paired_tests(mdf),
            "omnibus_cochran_q": omnibus_tests(mdf),
            "cost_quality": cost_quality_table(mdf),
            "power_mde": power_table(),
        }
        for name, t in tables.items():
            t.to_csv(d / f"{name}.csv", index=False)
        (d / "rq1_gee.txt").write_text(rq1_models(mdf))
        cost_quality_figure(tables["cost_quality"], d / "cost_quality.png")
        curves = [
            quality_vs_budget(scores[k], ANYTIME_GRID, keep=set(complete_blocks(frames[k])["episode_id"]))
            for k in ("main_haiku", "main_sonnet")
            if k in frames
        ]
        pd.concat(curves, ignore_index=True).to_csv(d / "anytime_curves.csv", index=False)
        for k in ("main_haiku", "main_sonnet"):
            if k in frames:
                sub = out_dir / k
                sub.mkdir(parents=True, exist_ok=True)
                figures(complete_blocks(frames[k]), scores[k], sub)
        cq = tables["cost_quality"]
        summary["main"] = {
            "blocks": {m: int(g["task_idx"].nunique()) for m, g in mdf.groupby("model")},
            "by_condition": cq[
                [
                    "model",
                    "condition",
                    "n",
                    "micro",
                    "micro_ci_low",
                    "micro_ci_high",
                    "final_pass",
                    "tokens_mean",
                    "cost_usd_mean",
                    "tokens_vs_single",
                    "cost_vs_single",
                ]
            ]
            .round(4)
            .to_dict("records"),
            "contrasts": tables["planned_contrasts_vs_single"].round(5).to_dict("records"),
            "omnibus": tables["omnibus_cochran_q"].round(5).to_dict("records"),
        }

    rq3 = [frames[k] for k in ("rq3_haiku", "rq3_guardrail_haiku") if k in frames]
    if rq3:
        rdf = pd.concat(rq3, ignore_index=True)
        d = out_dir / "rq3"
        d.mkdir(parents=True, exist_ok=True)
        prop = propagation_table(rdf)
        prop.to_csv(d / "propagation.csv", index=False)
        figures(rdf, scores["rq3_haiku"] if "rq3_haiku" in scores else next(iter(scores.values())), d)
        summary["rq3"] = prop.round(4).to_dict("records")

    if "anytime_haiku" in frames:
        d = out_dir / "anytime"
        d.mkdir(parents=True, exist_ok=True)
        at = anytime_check_table(scores["anytime_haiku"])
        at.to_csv(d / "anytime_check.csv", index=False)
        cq = cost_quality_table(frames["anytime_haiku"])
        cq.to_csv(d / "quality_by_cap.csv", index=False)
        summary["anytime"] = {
            "check": at.round(4).to_dict("records"),
            "by_cap": cq[["condition", "cap", "n", "micro", "final_pass", "tokens_mean"]].round(4).to_dict("records"),
        }

    if "variance_haiku" in frames:
        d = out_dir / "variance"
        d.mkdir(parents=True, exist_ok=True)
        vt = variance_table(frames["variance_haiku"])
        vt.to_csv(d / "variance.csv", index=False)
        summary["variance"] = vt.round(4).to_dict("records")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    return summary
