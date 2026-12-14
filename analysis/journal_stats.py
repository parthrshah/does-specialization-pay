"""
analysis/journal_stats.py
=========================
Every statistic of the journal version that goes beyond the course report. Reads saved runs only
(no model calls) and writes results/journal/*.csv plus results/journal/numbers.json.

    python analysis/journal_stats.py            # build everything

Graders (all deterministic, applied to the saved plan text):
  g0  reported: the grader fixed before the experiments (pre-specified primary measure)
  g1  strict:   a day ends at the next section heading and must have content (validity audit)
  g2  strict + structural day count: "days" passes iff the day headings are exactly Day 1..D
      (ignores prose mentions such as "you fly home on Day 14")

Statistics: unit = trip (mean over repeats); exact two-sided sign test (ties dropped); paired
bootstrap CIs over trips (10,000 resamples, seed 0); Holm within pre-declared families; Wilson
intervals for run-level proportions; trip-cluster bootstrap for day-level proportions.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
P1 = ROOT / "part1_tripmate"
sys.path.insert(0, str(P1))
sys.path.insert(0, str(ROOT / "analysis"))
from core.json_utils import normalize  # noqa: E402
from core.plan_checker import DAILY_WORDS, constraint_results, strip_summary  # noqa: E402
from experiments import config  # noqa: E402
from experiments.regrade import load_tool_data  # noqa: E402
from part1_retention import chunk_size, day_rows  # noqa: E402

RES = P1 / "experiments" / "results"
OUT = ROOT / "results" / "journal"
FILES = [("results_regraded.csv", None), ("results_rq5_regraded.csv", None), ("results_rq6_regraded.csv", "rq6"),
         ("results_rq6b.csv", "rq6b"), ("results_rq8.csv", "rq8"), ("results_rq7.csv", "rq7"),
         ("results_rq9.csv", "rq9"), ("results_rq8b.csv", "rq8b"), ("results_rq9b.csv", "rq9b"),
         ("results_rq10.csv", "rq10"), ("results_rq10b.csv", "rq10"), ("results_rq11.csv", "rq11"),
         ("results_rq11b.csv", "rq11")]
TASK_FILES = ["tasks.json", "tasks_replication.json", "tasks_long.json", "tasks_long_rep.json"]
HEAD = re.compile(r"^\s*#{1,6}\s*\**\s*day\s*(\d{1,2})\b", re.I | re.M)
GRADERS = ("g0", "g1", "g2", "g3")   # g3: strict, departure day exempt from the daily rule
NUM: dict = {}


# ------------------------------------------------------------------ helpers
def safe(run_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", run_id)


def sign_p(d) -> float:
    pos, neg = sum(x > 1e-12 for x in d), sum(x < -1e-12 for x in d)
    n = pos + neg
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(pos, neg) + 1)) / 2 ** n)


def boot(d, level=95, n=10000, seed=0):
    a = np.asarray(d, float)
    m = a[np.random.default_rng(seed).integers(0, len(a), (n, len(a)))].mean(axis=1)
    return float(np.percentile(m, (100 - level) / 2)), float(np.percentile(m, 100 - (100 - level) / 2))


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(c - h), float(c + h)


def holm(ps):
    order = np.argsort(ps)
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def write(name, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


def perm_p(d, n_mc=200000, seed=0) -> float:
    """Two-sided paired (sign-flip) permutation test on the mean difference: exact up to 16 pairs,
    Monte Carlo above."""
    a = np.asarray(d, float)
    a = np.where(np.abs(a) < 1e-12, 0.0, a)
    obs = abs(a.mean())
    n = len(a)
    if n <= 16:
        signs = np.array([[1 if (i >> j) & 1 else -1 for j in range(n)] for i in range(2 ** n)], float)
    else:
        signs = np.random.default_rng(seed).choice([-1.0, 1.0], size=(n_mc, n))
    stat = np.abs((signs * a).mean(axis=1))
    return float(np.mean(stat >= obs - 1e-12))


def contrast(name, d, family=""):
    lo, hi = boot(d)
    lo90, hi90 = boot(d, 90)
    return {"contrast": name, "family": family, "trips": len(d), "diff": float(np.mean(d)), "lo": lo, "hi": hi,
            "lo90": lo90, "hi90": hi90, "better": int(sum(x > 1e-12 for x in d)),
            "worse": int(sum(x < -1e-12 for x in d)), "ties": int(sum(abs(x) <= 1e-12 for x in d)), "p": sign_p(d),
            "perm_p": perm_p(d)}


# ------------------------------------------------------------------ master tables
def build():
    tasks = {}
    for f in TASK_FILES:
        p = P1 / "experiments" / f
        if p.exists():
            tasks.update({t["id"]: t for t in json.loads(p.read_text(encoding="utf-8"))})
    tool = load_tool_data(list(tasks.values()), config.CACHE_FILE)
    runs, days, mismatch = [], [], 0
    for fname, label in FILES:
        p = RES / fname
        if not p.exists():
            continue
        for r in csv.DictReader(p.open(encoding="utf-8")):
            if r["status"] != "ok":
                continue
            t = tasks[r["task_id"]]
            D = int(t["days"])
            plan = (RES / "plans" / f"{safe(r['run_id'])}.md").read_text(encoding="utf-8")
            c0 = constraint_results(plan, t, tool[t["id"]])
            c1 = constraint_results(plan, t, tool[t["id"]], strict=True)
            heads = sorted({int(x) for x in HEAD.findall(strip_summary(plan))})
            c2 = dict(c1)
            c2["days"] = heads == list(range(1, D + 1))
            mismatch += int(all(c0.values())) != int(r["valid_plan"])
            model = r["model_key"]
            if model == "haiku":
                model = "haiku_x3" if str(r.get("output_scale") or "").startswith("3") else "haiku"
            elif model == "sonnet":
                model = "sonnet_x3"
            daily = [k for k in c1 if k.startswith("daily:")]
            row = {"run_id": r["run_id"], "set": label or r["experiment"], "model": model, "design": r["condition"],
                   "task_id": r["task_id"], "tier": r["tier"], "D": D, "repeat": r["repeat"],
                   "inject": r["inject"], "verify": r["verify"], "tokens": int(r["tokens_total"]),
                   "tokens_in": int(r["tokens_in"]), "tokens_out": int(r["tokens_out"]),
                   "calls": int(r["llm_calls"]), "cost": float(r["cost_usd"] or 0),
                   "truncated": int(r.get("truncated_calls") or 0), "timestamp": r["timestamp"],
                   "budget": int(float(r["budget_tokens"])) if r.get("budget_tokens") else "",
                   "g0": int(all(c0.values())), "g1": int(all(c1.values())), "g2": int(all(c2.values())),
                   "fail_g0": ";".join(k for k, v in c0.items() if not v),
                   "fail_g1": ";".join(k for k, v in c1.items() if not v),
                   "days_g0": int(c0["days"]), "days_head": int(c2["days"]),
                   "daily_g1": int(all(c1[k] for k in daily)) if daily else "", "all_days": "", "g3": ""}
            runs.append(row)
            words = [w for w in t.get("must_mention", []) if w in DAILY_WORDS]
            if words and r["inject"] in ("0", "") and row["set"] in ("rq1", "rq1L", "rq4", "rq5", "rq6", "rq6b",
                                                                      "rq7", "rq8", "rq9", "rq8b", "rq9b",
                                                                      "rq10", "rq11"):
                k = chunk_size(r["condition"], D)
                got = day_rows(plan, normalize(words[0]).strip(), D, k)
                for d, sat, dist, prev in got:
                    days.append({"run_id": r["run_id"], "set": row["set"], "model": model, "design": r["condition"],
                                 "task_id": r["task_id"], "D": D, "day": d, "k": k, "last": int(d == D),
                                 "first": int(d == 1), "dist_k": round(dist, 3),
                                 "prev": "" if prev is None else prev, "satisfied": sat})
                row["all_days"] = int(len(got) == D and all(x[1] for x in got))
                # g3 (sensitivity): strict grader, but the departure day (Day D) is exempt from the daily rule
                other_ok = all(v for k_, v in c1.items() if not k_.startswith("daily:"))
                ordinary = [x for x in got if x[0] != D]
                row["g3"] = int(other_ok and len(ordinary) == D - 1 and all(x[1] for x in ordinary))
            else:
                row["g3"] = row["g1"]
            runs[-1] = row
    OUT.mkdir(parents=True, exist_ok=True)
    write("runs.csv", runs)
    write("days.csv", days)
    NUM["runs_total_part1"] = len(runs)
    NUM["grade_mismatch_vs_recorded"] = mismatch
    NUM["cost_part1_total"] = round(sum(r["cost"] for r in runs), 3)
    for s in ("rq6b", "rq7", "rq8", "rq9", "rq8b", "rq9b", "rq10", "rq11"):
        NUM[f"cost_{s}"] = round(sum(r["cost"] for r in runs if r["set"] == s), 3)
        NUM[f"runs_{s}"] = sum(1 for r in runs if r["set"] == s)
    NUM["tokens_identity_violations"] = sum(1 for r in runs if r["tokens"] != r["tokens_in"] + r["tokens_out"])
    return runs, days


def trip_means(runs, sets, model, design, g, tiers=None):
    acc = defaultdict(list)
    for r in runs:
        if r["set"] in sets and r["model"] == model and r["design"] == design and r["inject"] in ("0", "") and (
                tiers is None or r["tier"] in tiers):
            acc[r["task_id"]].append(r[g])
    return {t: float(np.mean(v)) for t, v in acc.items()}


def paired(a: dict, b: dict):
    return [a[t] - b[t] for t in sorted(set(a) & set(b))]


# ------------------------------------------------------------------ factorial (RQ6, RQ6b, pooled)
ARMS6 = ["single", "single_dbd", "pipeline", "pipeline_dbd", "single_emph", "single_restate"]


def factorial(runs):
    arms, cons = [], []
    for label, sets in (("rq6", {"rq6"}), ("rq6b", {"rq6b"}), ("pooled", {"rq6", "rq6b"})):
        sub = [r for r in runs if r["set"] in sets and r["model"] == "haiku_x3"]
        if not sub:
            continue
        for g in GRADERS:
            tm = {a: trip_means(sub, sets, "haiku_x3", a, g) for a in ARMS6}
            trips = sorted(set.intersection(*[set(tm[a]) for a in ARMS6]))
            for a in ARMS6:
                rs = [r for r in sub if r["design"] == a and r["task_id"] in trips]
                k = sum(r[g] for r in rs)
                lo, hi = wilson(k, len(rs))
                arms.append({"set": label, "grader": g, "arm": a, "runs": len(rs), "trips": len(trips),
                             "valid": k / len(rs), "lo": lo, "hi": hi,
                             "tokens": float(np.mean([r["tokens"] for r in rs])),
                             "calls": float(np.mean([r["calls"] for r in rs])),
                             "cost": float(np.mean([r["cost"] for r in rs])),
                             "truncated": sum(r["truncated"] for r in rs)})

            def d(a, b):
                return [tm[a][t] - tm[b][t] for t in trips]
            block = [
                contrast("decomposition main effect", [(x + y) / 2 for x, y in zip(d("single_dbd", "single"),
                                                                               d("pipeline_dbd", "pipeline"))], "conf"),
                contrast("roles main effect", [(x + y) / 2 for x, y in zip(d("pipeline", "single"),
                                                                       d("pipeline_dbd", "single_dbd"))], "conf"),
                contrast("interaction", [x - y for x, y in zip(d("pipeline_dbd", "pipeline"),
                                                             d("single_dbd", "single"))], "conf"),
                contrast("single_dbd - single", d("single_dbd", "single")),
                contrast("pipeline_dbd - pipeline", d("pipeline_dbd", "pipeline")),
                contrast("pipeline - single", d("pipeline", "single")),
                contrast("pipeline_dbd - single_dbd", d("pipeline_dbd", "single_dbd")),
                contrast("single_dbd - single_emph", d("single_dbd", "single_emph")),
                contrast("single_emph - single", d("single_emph", "single")),
                contrast("single_restate - single", d("single_restate", "single")),
                contrast("single_dbd - single_restate", d("single_dbd", "single_restate")),
            ]
            if label == "rq6b":      # Amendment 6: confirmatory family = R6a, R6b, R6c; R6c is directional
                x = block[6]         # (pipeline_dbd - single_dbd < 0), tested one-sided
                n = x["better"] + x["worse"]
                p1 = sum(comb(n, i) for i in range(x["better"] + 1)) / 2 ** n if n else 1.0
                block[6]["p_one_sided"] = p1
                fam = [block[0], block[1], block[6]]
                conf_p = [block[0]["p"], block[1]["p"], p1]
            elif label == "rq6":     # Amendment 4: H6a, H6b, H6c (interaction)
                fam, conf_p = block[:3], [b["p"] for b in block[:3]]
            else:                    # pooled: descriptive, no family
                fam, conf_p = [], []
            for b, hp in zip(fam, holm(conf_p) if conf_p else []):
                b["holm"] = hp
            for b in block:
                b.update({"set": label, "grader": g})
            cons += block
    write("factorial_arms.csv", arms)
    write("factorial_contrasts.csv", cons)
    return arms, cons


# ------------------------------------------------------------------ day-level retention
def family(x):
    if x["k"]:
        return "chunked"
    return {"single_emph": "emph", "single_restate": "restate", "pipeline": "team", "hub": "team"}.get(
        x["design"], "single")


def cluster_prop(rows, key="satisfied", n=4000, seed=0):
    """Proportion with a bootstrap over trips (resample trips, keep all their rows)."""
    if not rows:
        return float("nan"), float("nan"), float("nan"), 0
    by = defaultdict(list)
    for x in rows:
        by[x["task_id"]].append(x[key])
    trips = sorted(by)
    sums = np.array([sum(by[t]) for t in trips], float)
    cnts = np.array([len(by[t]) for t in trips], float)
    idx = np.random.default_rng(seed).integers(0, len(trips), (n, len(trips)))
    b = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    return float(sums.sum() / cnts.sum()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), int(cnts.sum())


def retention(runs, days):
    groups = [("llama8b", ("llama8b",)), ("llama70b", ("llama70b",)), ("haiku", ("haiku", "haiku_x3")),
              ("sonnet", ("sonnet_x3",))]
    out = []
    for mg, models in groups:
        for scope, pred in (("short (7-9 days)", lambda x: x["D"] <= 9), ("long (10-14 days)", lambda x: x["D"] >= 10)):
            for f in ("single", "team", "emph", "restate", "chunked"):
                sub = [x for x in days if x["model"] in models and family(x) == f and pred(x) and x["set"] not in ("rq8", "rq9", "rq8b", "rq9b", "rq11") and x["design"] != "single_kall"]
                if not sub:
                    continue
                o = cluster_prop([x for x in sub if not x["last"]])
                l = cluster_prop([x for x in sub if x["last"]])
                tr = [x for x in sub if x["prev"] != "" and not x["last"]]
                a = [1 - x["satisfied"] for x in tr if x["prev"] == 1]
                b = [1 - x["satisfied"] for x in tr if x["prev"] == 0]
                out.append({"model": mg, "scope": scope, "family": f, "plans": len({x["run_id"] for x in sub}),
                            "trips": len({x["task_id"] for x in sub}),
                            "ordinary": o[0], "ord_lo": o[1], "ord_hi": o[2], "ord_n": o[3],
                            "last": l[0], "last_lo": l[1], "last_hi": l[2], "last_n": l[3],
                            "gap": o[0] - l[0],
                            "miss_after_ok": float(np.mean(a)) if a else float("nan"), "n_after_ok": len(a),
                            "miss_after_miss": float(np.mean(b)) if b else float("nan"), "n_after_miss": len(b)})
    write("retention_summary.csv", out)

    # ---- Markov "all days comply" model: fit on one set of plans, predict another
    def params(rows):
        first = [x["satisfied"] for x in rows if x["first"]]
        mid = [x["satisfied"] for x in rows if x["prev"] == 1 and not x["last"]]
        last = [x["satisfied"] for x in rows if x["prev"] == 1 and x["last"]]
        marg_o = [x["satisfied"] for x in rows if not x["last"]]
        marg_l = [x["satisfied"] for x in rows if x["last"]]
        return {"pi1": float(np.mean(first)), "stay": float(np.mean(mid)), "last_given_ok": float(np.mean(last)),
                "ord": float(np.mean(marg_o)), "last": float(np.mean(marg_l))}

    def predict(par, Ds):
        markov = [par["pi1"] * par["stay"] ** (D - 2) * par["last_given_ok"] for D in Ds]
        indep = [par["ord"] ** (D - 1) * par["last"] for D in Ds]
        return float(np.mean(markov)), float(np.mean(indep))

    def observed(sel_runs):
        v = [r["all_days"] for r in sel_runs if r.get("all_days", "") != ""]
        return (sum(v) / len(v), *wilson(sum(v), len(v)), len(v)) if v else (float("nan"),) * 3 + (0,)

    preds = []
    specs = [
        ("fit: Haiku 7-9-day trips -> predict RQ6 long trips", ("haiku", "haiku_x3"),
         lambda x: x["D"] <= 9 and x["D"] >= 7, lambda r: r["set"] == "rq6"),
        ("fit: RQ6 long trips -> predict RQ6b new long trips", ("haiku_x3",),
         lambda x: x["set"] == "rq6", lambda r: r["set"] == "rq6b"),
    ]
    for label, models, fit_pred, test_pred in specs:
        for fam, designs in (("single", ("single",)), ("team", ("pipeline",)), ("emph", ("single_emph",)),
                             ("restate", ("single_restate",))):
            fit_rows = [x for x in days if x["model"] in models and x["design"] in designs and fit_pred(x)]
            test = [r for r in runs if r["model"] == "haiku_x3" and r["design"] in designs and test_pred(r)]
            if len({x["run_id"] for x in fit_rows}) < 8 or not test:
                continue
            par = params(fit_rows)
            mk, ind = predict(par, [r["D"] for r in test])
            trips = sorted({x["task_id"] for x in fit_rows})
            rng = np.random.default_rng(0)
            bs = []
            for _ in range(2000):
                pick = set(rng.choice(trips, len(trips), replace=True).tolist())
                rows_b = [x for x in fit_rows if x["task_id"] in pick]
                try:
                    bs.append(predict(params(rows_b), [r["D"] for r in test])[0])
                except Exception:  # a resample without any last-day row
                    continue
            bs = [b for b in bs if not np.isnan(b)]
            ob = observed(test)
            preds.append({"test": label, "family": fam, "fit_plans": len({x["run_id"] for x in fit_rows}),
                          **{f"par_{k}": v for k, v in par.items()}, "pred_markov": mk,
                          "pred_lo": float(np.percentile(bs, 2.5)), "pred_hi": float(np.percentile(bs, 97.5)),
                          "pred_indep": ind, "observed": ob[0], "obs_lo": ob[1], "obs_hi": ob[2], "test_plans": ob[3]})
    write("retention_predictions.csv", preds)
    return out, preds


# ------------------------------------------------------------------ RQ8 chunk size
def chunks(runs, days):
    """Chunk-size and no-reset arms. Scopes: orig = trips L01-L12 (RQ6, RQ8, RQ9), rep = the 12 new trips
    (RQ6b, RQ8b, RQ9b), pooled = all 24."""
    order = [("single", "one call (whole plan)", "f"), ("single_k1", "1 day per call", "k"),
             ("single_dbd", "3 days per call", "f"), ("single_k5", "5 days per call", "k"),
             ("single_k7", "7 days per call", "k"), ("single_kall", "all days in one call", "k"),
             ("single_conv", "3 days per turn, one conversation", "c")]
    scopes = {"orig": {"f": {"rq6"}, "k": {"rq8"}, "c": {"rq9"}},
              "rep": {"f": {"rq6b"}, "k": {"rq8b"}, "c": {"rq9b"}},
              "pooled": {"f": {"rq6", "rq6b"}, "k": {"rq8", "rq8b"}, "c": {"rq9", "rq9b"}}}
    out, cons = [], []
    for scope, sm in scopes.items():
        trips = sorted({r["task_id"] for r in runs if r["set"] in sm["k"] and r["model"] == "haiku_x3"})
        if not trips:
            continue
        for arm, label, kind in order:
            rs = [r for r in runs if r["set"] in sm[kind] and r["design"] == arm and r["task_id"] in trips
                  and r["model"] == "haiku_x3"]
            if not rs:
                continue
            ids = {r["run_id"] for r in rs}
            ds = [x for x in days if x["run_id"] in ids]
            row = {"scope": scope, "arm": arm, "label": label, "runs": len(rs), "trips": len({r["task_id"] for r in rs}),
                   "tokens": float(np.mean([r["tokens"] for r in rs])),
                   "calls": float(np.mean([r["calls"] for r in rs])), "cost": float(np.mean([r["cost"] for r in rs])),
                   "truncated": sum(r["truncated"] for r in rs)}
            for g in GRADERS:
                k = sum(r[g] for r in rs)
                row[g], (row[g + "_lo"], row[g + "_hi"]) = k / len(rs), wilson(k, len(rs))
            o = cluster_prop([x for x in ds if not x["last"]])
            l = cluster_prop([x for x in ds if x["last"]])
            row.update({"ordinary": o[0], "ord_lo": o[1], "ord_hi": o[2], "last": l[0], "last_lo": l[1],
                        "last_hi": l[2], "last_n": l[3]})
            out.append(row)
        for g in GRADERS:
            tm = {a: {t: v for t, v in trip_means(runs, sm[kind], "haiku_x3", a, g).items() if t in trips}
                  for a, _, kind in order}
            for a, b in (("single_dbd", "single_kall"), ("single_dbd", "single_k7"), ("single_dbd", "single_k5"),
                         ("single_dbd", "single_k1"), ("single_kall", "single"), ("single_k1", "single"),
                         ("single_dbd", "single_conv"), ("single_conv", "single"), ("single_k5", "single"),
                         ("single_k7", "single")):
                if tm.get(a) and tm.get(b):
                    c = contrast(f"{a} - {b}", paired(tm[a], tm[b]))
                    c.update({"grader": g, "scope": scope})
                    cons.append(c)
    write("chunk_arms.csv", out)
    write("chunk_contrasts.csv", cons)
    return out, cons


# ------------------------------------------------------------------ RQ11: the departure-day sentence
def lastday(runs, days):
    arms = [("single", {"rq6", "rq6b"}), ("single_lastday", {"rq11"}), ("single_emph", {"rq6", "rq6b"}),
            ("single_dbd", {"rq6", "rq6b"})]
    trips = sorted({r["task_id"] for r in runs if r["set"] == "rq11"})
    if not trips:
        return []
    out, cons = [], []
    for arm, sets in arms:
        rs = [r for r in runs if r["set"] in sets and r["design"] == arm and r["task_id"] in trips
              and r["model"] == "haiku_x3"]
        ids = {r["run_id"] for r in rs}
        ds = [x for x in days if x["run_id"] in ids]
        row = {"arm": arm, "runs": len(rs), "trips": len({r["task_id"] for r in rs}),
               "tokens": float(np.mean([r["tokens"] for r in rs])), "cost": float(np.mean([r["cost"] for r in rs]))}
        for g in GRADERS:
            k = sum(r[g] for r in rs)
            row[g], (row[g + "_lo"], row[g + "_hi"]) = k / len(rs), wilson(k, len(rs))
        o = cluster_prop([x for x in ds if not x["last"]])
        l = cluster_prop([x for x in ds if x["last"]])
        row.update({"ordinary": o[0], "ord_lo": o[1], "ord_hi": o[2], "last": l[0], "last_lo": l[1], "last_hi": l[2],
                    "last_n": l[3]})
        out.append(row)
    for g in GRADERS:
        tm = {a: {t: v for t, v in trip_means(runs, sets, "haiku_x3", a, g).items() if t in trips} for a, sets in arms}
        for a, b in (("single_lastday", "single"), ("single_dbd", "single_lastday"), ("single_lastday", "single_emph")):
            c = contrast(f"{a} - {b}", paired(tm[a], tm[b]))
            c["grader"] = g
            cons.append(c)
    write("lastday_arms.csv", out)
    write("lastday_contrasts.csv", cons)
    return out


# ------------------------------------------------------------------ RQ10: roles x decomposition on Claude Sonnet 5.5
def sonnet_factorial(runs, days):
    A4 = ["single", "single_dbd", "pipeline", "pipeline_dbd"]
    sub = [r for r in runs if r["model"] == "sonnet_x3" and r["set"] in ("rq7", "rq10")]
    if not any(r["design"] == "pipeline" for r in sub):
        return [], []
    arms, cons = [], []
    all_trips = sorted(set.intersection(*[{r["task_id"] for r in sub if r["design"] == a} for a in A4]))
    scopes = {"all": all_trips, "orig": [t for t in all_trips if int(t[1:]) <= 12],
              "new": [t for t in all_trips if int(t[1:]) > 12]}
    for scope, trips in scopes.items():
        if not trips:
            continue
        for g in GRADERS:
            tm = {}
            for a in A4 + ["single_kall"]:
                rs = [r for r in sub if r["design"] == a and r["task_id"] in trips]
                if not rs:
                    continue
                acc = defaultdict(list)
                for r in rs:
                    acc[r["task_id"]].append(r[g])
                tm[a] = {t: float(np.mean(v)) for t, v in acc.items()}
                k = sum(r[g] for r in rs)
                lo, hi = wilson(k, len(rs))
                row = {"scope": scope, "grader": g, "arm": a, "runs": len(rs), "trips": len(tm[a]), "k": k,
                       "valid": k / len(rs), "lo": lo, "hi": hi,
                       "tokens": float(np.mean([r["tokens"] for r in rs])),
                       "calls": float(np.mean([r["calls"] for r in rs])),
                       "cost": float(np.mean([r["cost"] for r in rs])),
                       "truncated": sum(r["truncated"] for r in rs)}
                if g == "g0":
                    ids = {r["run_id"] for r in rs}
                    ds = [x for x in days if x["run_id"] in ids]
                    o = cluster_prop([x for x in ds if not x["last"]])
                    l = [x["satisfied"] for x in ds if x["last"]]
                    row.update({"ordinary": o[0], "ord_lo": o[1], "ord_hi": o[2], "last_ok": int(sum(l)),
                                "last_n": len(l)})
                arms.append(row)

            def d(a, b):
                return [tm[a][t] - tm[b][t] for t in trips]
            block = [
                contrast("decomposition main effect", [(x + y) / 2 for x, y in zip(d("single_dbd", "single"),
                                                                               d("pipeline_dbd", "pipeline"))]),
                contrast("roles main effect", [(x + y) / 2 for x, y in zip(d("pipeline", "single"),
                                                                       d("pipeline_dbd", "single_dbd"))]),
                contrast("interaction", [x - y for x, y in zip(d("pipeline_dbd", "pipeline"), d("single_dbd", "single"))]),
                contrast("single_dbd - single", d("single_dbd", "single")),
                contrast("pipeline_dbd - pipeline", d("pipeline_dbd", "pipeline")),
                contrast("pipeline - single", d("pipeline", "single")),
                contrast("pipeline_dbd - single_dbd", d("pipeline_dbd", "single_dbd")),
            ]
            if scope == "all":       # Amendment 8 family: S10a, S10b, S10c
                fam = [block[0], block[1], block[6]]
                for b_, hp in zip(fam, holm([x["p"] for x in fam])):
                    b_["holm"] = hp
            if "single_kall" in tm:
                kt = sorted(tm["single_kall"])
                block.append(contrast("single_kall - single", [tm["single_kall"][t] - tm["single"][t] for t in kt]))
                block.append(contrast("single_dbd - single_kall", [tm["single_dbd"][t] - tm["single_kall"][t] for t in kt]))
            for b_ in block:
                b_.update({"scope": scope, "grader": g})
            cons += block
    write("sonnet_arms.csv", arms)
    write("sonnet_contrasts.csv", cons)
    return arms, cons


# ------------------------------------------------------------------ dose-response vs trip length
def dose(runs):
    rows = []
    specs = [("haiku_x3", "rq1L", "rq1L"), ("haiku_x3", "rq5", "rq5"), ("haiku_x3", "rq6", "rq6"),
             ("haiku_x3", "rq6b", "rq6b"), ("haiku", "rq4", "rq1"), ("llama8b", "rq4", "rq1")]
    Dmap = {r["task_id"]: r["D"] for r in runs}
    for model, set_dbd, set_single in specs:
        for g in GRADERS:
            a = trip_means(runs, {set_dbd}, model, "single_dbd", g)
            b = trip_means(runs, {set_single}, model, "single", g)
            for t in sorted(set(a) & set(b)):
                rows.append({"model": model, "set": set_dbd, "grader": g, "task_id": t, "D": Dmap[t],
                             "dbd": a[t], "single": b[t], "effect": a[t] - b[t]})
    write("dose_trips.csv", rows)
    fits = []
    for g in GRADERS:
        for label, pred in (("Claude Haiku (caps x3), 51 trips", lambda r: r["model"] == "haiku_x3"),
                            ("all models and settings", lambda r: True)):
            sub = [r for r in rows if r["grader"] == g and pred(r)]
            if len(sub) < 10:
                continue
            x = np.array([r["D"] for r in sub], float)
            y = np.array([r["effect"] for r in sub], float)
            slope, icpt = np.polyfit(x, y, 1)
            rng = np.random.default_rng(0)
            bs = []
            for _ in range(4000):
                i = rng.integers(0, len(sub), len(sub))
                if len(set(x[i])) > 1:
                    bs.append(np.polyfit(x[i], y[i], 1)[0])
            rho = float(np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(y)))[0, 1])
            row = {"grader": g, "sample": label, "trips": len(sub), "slope_per_day": float(slope),
                   "slope_lo": float(np.percentile(bs, 2.5)), "slope_hi": float(np.percentile(bs, 97.5)),
                   "intercept": float(icpt), "spearman": rho}
            for name, lo_d, hi_d in (("2-3", 2, 3), ("4-6", 4, 6), ("7-9", 7, 9), ("10-14", 10, 14)):
                e = [r["effect"] for r in sub if lo_d <= r["D"] <= hi_d]
                row[f"bin_{name}"] = float(np.mean(e)) if e else float("nan")
                row[f"n_{name}"] = len(e)
            fits.append(row)
    write("dose_fit.csv", fits)
    return rows, fits


# ------------------------------------------------------------------ cost-effectiveness
def cost(runs):
    out = []
    specs = [("TripMate RQ1", "llama8b", {"rq1"}, ["single", "pipeline", "hub"]),
             ("TripMate RQ1", "llama70b", {"rq1"}, ["single", "pipeline", "hub"]),
             ("TripMate RQ1 (caps x3)", "haiku_x3", {"rq1L"}, ["single", "pipeline", "hub", "single_dbd"]),
             ("TripMate long trips (RQ6+RQ6b)", "haiku_x3", {"rq6", "rq6b"}, ARMS6),
             ("TripMate long trips (RQ8+RQ8b)", "haiku_x3", {"rq8", "rq8b"},
              ["single_k1", "single_k5", "single_k7", "single_kall"]),
             ("TripMate long trips (RQ9+RQ9b)", "haiku_x3", {"rq9", "rq9b"}, ["single_conv"]),
             ("TripMate long trips (RQ11)", "haiku_x3", {"rq11"}, ["single_lastday"]),
             ("Sonnet long trips (RQ7+RQ10)", "sonnet_x3", {"rq7", "rq10"},
              ["single", "single_dbd", "pipeline", "pipeline_dbd", "single_kall"])]
    for label, model, sets, arms in specs:
        for a in arms:
            rs = [r for r in runs if r["set"] in sets and r["model"] == model and r["design"] == a and r["inject"] in ("0", "")]
            if not rs:
                continue
            v0, v1 = np.mean([r["g0"] for r in rs]), np.mean([r["g1"] for r in rs])
            c = float(np.mean([r["cost"] for r in rs]))
            out.append({"experiment": label, "model": model, "arm": a, "runs": len(rs), "valid_g0": float(v0),
                        "valid_g1": float(v1), "tokens": float(np.mean([r["tokens"] for r in rs])),
                        "calls": float(np.mean([r["calls"] for r in rs])), "cost_usd": c,
                        "usd_per_valid_g0": c / v0 if v0 else float("nan"),
                        "usd_per_valid_g1": c / v1 if v1 else float("nan")})
    write("cost_tripmate.csv", out)
    return out


# ------------------------------------------------------------------ specification curve
def speccurve(runs):
    MH = ("medium", "hard")
    out = []

    def add(effect, label, a, b):
        d = paired(a, b)
        if len(d) >= 5:
            c = contrast(label, d)
            c["effect"] = effect
            out.append(c)
    for g in GRADERS:
        tm = lambda sets, model, design, tiers=None: trip_means(runs, sets, model, design, g, tiers)  # noqa: E731
        for label, m, sd, ss, tiers in (("RQ4 Llama 8B, medium+hard", "llama8b", {"rq4"}, {"rq1"}, MH),
                                        ("RQ4 Haiku, medium+hard", "haiku", {"rq4"}, {"rq1"}, MH),
                                        ("RQ1L Haiku x3, medium+hard", "haiku_x3", {"rq1L"}, {"rq1L"}, MH),
                                        ("RQ5 Haiku x3, held-out", "haiku_x3", {"rq5"}, {"rq5"}, None),
                                        ("RQ6 Haiku x3, long", "haiku_x3", {"rq6"}, {"rq6"}, None),
                                        ("RQ6b Haiku x3, long (replication)", "haiku_x3", {"rq6b"}, {"rq6b"}, None)):
            add("decomposition: day by day - one call (single agent)", f"{label} | {g}",
                tm(sd, m, "single_dbd", tiers), tm(ss, m, "single", tiers))
        for label, m, s, tiers in (("RQ1 Llama 8B, all trips", "llama8b", {"rq1"}, None),
                                   ("RQ1 Llama 70B, all trips", "llama70b", {"rq1"}, None),
                                   ("RQ1 Llama 8B, medium+hard", "llama8b", {"rq1"}, MH),
                                   ("RQ1 Llama 70B, medium+hard", "llama70b", {"rq1"}, MH),
                                   ("RQ1 Haiku, all trips", "haiku", {"rq1"}, None),
                                   ("RQ1L Haiku x3, all trips", "haiku_x3", {"rq1L"}, None),
                                   ("RQ5 Haiku x3, held-out", "haiku_x3", {"rq5"}, None),
                                   ("RQ6 Haiku x3, long", "haiku_x3", {"rq6"}, None),
                                   ("RQ6b Haiku x3, long (replication)", "haiku_x3", {"rq6b"}, None)):
            add("team: pipeline - single agent (both one call)", f"{label} | {g}",
                tm(s, m, "pipeline", tiers), tm(s, m, "single", tiers))
        for label, s in (("RQ6", {"rq6"}), ("RQ6b (replication)", {"rq6b"}), ("RQ6 + RQ6b", {"rq6", "rq6b"})):
            add("roles under decomposition: team - single agent (both day by day)", f"{label} | {g}",
                tm(s, "haiku_x3", "pipeline_dbd"), tm(s, "haiku_x3", "single_dbd"))
    write("speccurve.csv", out)
    return out


# ------------------------------------------------------------------ timeline, sonnet, summary numbers
def timeline(runs):
    by = defaultdict(list)
    for r in runs:
        by[(r["set"], r["model"].replace("_x3", ""))].append(r["timestamp"])
    out = [{"set": k[0], "model": k[1], "first": min(v), "last": max(v), "runs": len(v)} for k, v in sorted(by.items())]
    write("timeline.csv", out)
    return out


def sonnet(runs, days):
    out = []
    for arm in ("single", "single_dbd"):
        rs = [r for r in runs if r["set"] == "rq7" and r["design"] == arm]
        if not rs:
            continue
        ds = [x for x in days if x["set"] == "rq7" and x["design"] == arm]
        o = cluster_prop([x for x in ds if not x["last"]])
        l = [x["satisfied"] for x in ds if x["last"]]
        row = {"arm": arm, "runs": len(rs), "tokens": float(np.mean([r["tokens"] for r in rs])),
               "calls": float(np.mean([r["calls"] for r in rs])), "cost": float(np.mean([r["cost"] for r in rs])),
               "truncated": sum(r["truncated"] for r in rs), "ordinary": o[0], "ord_lo": o[1], "ord_hi": o[2],
               "last_ok": int(sum(l)), "last_n": len(l)}
        row["last_lo"], row["last_hi"] = wilson(sum(l), len(l))
        for g in GRADERS:
            k = sum(r[g] for r in rs)
            row[g + "_k"], row[g] = k, k / len(rs)
            row[g + "_lo"], row[g + "_hi"] = wilson(k, len(rs))
        out.append(row)
    write("sonnet.csv", out)
    return out


# ------------------------------------------------------------------ restated rules: recall vs application
def restate(runs):
    """In the 'rules restated' control every day starts with a 'Rules for today:' line. Recall = that line
    names the daily food word; application = the day's own text (line removed) names it."""
    from core.plan_checker import RULE_LINE, strip_rule_lines
    from part1_retention import DAY_HEAD, OTHER_HEAD
    tasks = {}
    for f in TASK_FILES:
        p = P1 / "experiments" / f
        if p.exists():
            tasks.update({t["id"]: t for t in json.loads(p.read_text(encoding="utf-8"))})
    cells = defaultdict(lambda: [0, 0])      # (which day, recalled) -> [n, applied]
    for r in runs:
        if r["design"] != "single_restate" or r["set"] not in ("rq6", "rq6b"):
            continue
        t = tasks[r["task_id"]]
        word = normalize([w for w in t["must_mention"] if w in DAILY_WORDS][0]).strip()
        plan = (RES / "plans" / f"{safe(r['run_id'])}.md").read_text(encoding="utf-8")
        heads, seen = [], set()
        for m in DAY_HEAD.finditer(plan):
            d = int(m.group(1))
            if d not in seen and 1 <= d <= r["D"]:
                seen.add(d)
                heads.append((d, m.end(), m.start()))
        for i, (d, end, _) in enumerate(heads):
            nxt = heads[i + 1][2] if i + 1 < len(heads) else len(plan)
            stop = OTHER_HEAD.search(plan, end, nxt)
            body = plan[end: stop.start() if stop else nxt]
            lines = RULE_LINE.findall(body)
            recalled = int(any(word in normalize(x) for x in lines)) if lines else -1   # -1: no rule line
            applied = int(word in normalize(strip_rule_lines(body)))
            key = ("last" if d == r["D"] else "ordinary", recalled)
            cells[key][0] += 1
            cells[key][1] += applied
    out = [{"day": k[0], "rule_line": {1: "names the food rule", 0: "omits the food rule", -1: "missing"}[k[1]],
            "days": v[0], "applied": v[1], "share_applied": v[1] / v[0] if v[0] else float("nan")}
           for k, v in sorted(cells.items())]
    write("restate_recall.csv", out)
    return out


# ------------------------------------------------------------------ checkpoints: fail open vs fail closed
def failclosed():
    """Deterministic fuzz of the hotel and weather checkpoints: a specialist output is cut off at 19 points
    (5%..95% of its length), the planted fact is inserted by the same code as in RQ3, and the checkpoint runs
    in its original (fail-open) and in its fail-closed mode. No model calls."""
    from types import SimpleNamespace
    from core.injection import contains_canary, maybe_inject
    from core.json_utils import extract_json
    from core import verifier
    tasks = []
    for f in TASK_FILES:
        p = P1 / "experiments" / f
        if p.exists():
            tasks += json.loads(p.read_text(encoding="utf-8"))
    tool = load_tool_data(tasks, config.CACHE_FILE)
    out = []
    for kind, agent, check in (("hotel", "hotel_agent", verifier.verify_hotels),
                               ("weather", "weather_agent", verifier.verify_weather)):
        for mode in (False, True):
            n = leaked = intact_n = intact_leaked = 0
            for t in tasks:
                td = tool[t["id"]]
                if kind == "hotel":
                    full = json.dumps({"hotels": [{"city": c, "name": f"Hotel Example {i} {c}", "price_per_night_usd": 120 + i,
                                                   "why": "Central, well reviewed, close to public transport."}
                                                  for i, c in enumerate(t["cities"] * 2)]})
                else:
                    full = json.dumps({"cities": [{"city": c, "current_temp_c": (extract_json(v.get("current", "")) or {}).get("temperature_c"),
                                                   "condition": str((extract_json(v.get("current", "")) or {}).get("condition", "")),
                                                   "travel_advice": "Light layers and comfortable shoes."}
                                                  for c, v in td["weather"].items()]})
                for q in [x / 20 for x in range(1, 21)]:
                    cut = full[: max(1, int(len(full) * q))]
                    ctx = SimpleNamespace(inject=kind, injected=False, verification_log=[], fail_closed=mode)
                    res = check(maybe_inject(ctx, agent, cut), ctx, td)
                    hit = int(contains_canary(res, kind))
                    if q < 1:
                        n += 1
                        leaked += hit
                    else:
                        intact_n += 1
                        intact_leaked += hit
            out.append({"checkpoint": kind, "mode": "fail closed" if mode else "fail open (as run)",
                        "truncated_outputs": n, "planted_fact_passed": leaked, "share": leaked / n,
                        "intact_outputs": intact_n, "intact_passed": intact_leaked})
    write("failclosed_fuzz.csv", out)
    return out


# ------------------------------------------------------------------ what is missing on a day that misses the rule
MEAL = re.compile(r"\b(breakfast|brunch|lunch|dinner|supper|meal|meals|eat|eats|eating|dine|dining|restaurant|"
                  r"restaurants|caf[eé]|caf[eé]s|snack|snacks|food|bakery|tapas|ramen|sushi|pizza|pasta|buffet|picnic)\b", re.I)


def anatomy(runs):
    """For every day that does not state the daily food rule: does the day mention any meal at all?
    (one-call designs; 'restate' is read with its rule lines removed)."""
    from core.plan_checker import strip_rule_lines
    from part1_retention import DAY_HEAD, OTHER_HEAD
    tasks = {}
    for f in TASK_FILES:
        p = P1 / "experiments" / f
        if p.exists():
            tasks.update({t["id"]: t for t in json.loads(p.read_text(encoding="utf-8"))})
    groups = [("haiku_long", lambda r: r["model"] == "haiku_x3" and r["set"] in ("rq6", "rq6b")),
              ("haiku_short", lambda r: r["model"] in ("haiku", "haiku_x3") and r["set"] in ("rq1", "rq1L", "rq4", "rq5")
               and r["D"] >= 7),
              ("llama_short", lambda r: r["model"].startswith("llama") and r["set"] in ("rq1", "rq4") and r["D"] >= 7),
              ("sonnet_long", lambda r: r["model"] == "sonnet_x3" and r["set"] in ("rq7", "rq10"))]
    fam = {"single": "single", "single_emph": "emph", "single_restate": "restate", "pipeline": "team", "hub": "team"}
    cell = defaultdict(lambda: {"days": 0, "miss": 0, "miss_meal": 0, "w_miss": [], "w_ok": []})
    for r in runs:
        if r["design"] not in fam or r["inject"] not in ("0", ""):
            continue
        g = next((name for name, ok in groups if ok(r)), None)
        t = tasks[r["task_id"]]
        dw = [w for w in t.get("must_mention", []) if w in DAILY_WORDS]
        if not g or not dw:
            continue
        word = normalize(dw[0]).strip()
        plan = (RES / "plans" / f"{safe(r['run_id'])}.md").read_text(encoding="utf-8")
        if r["design"] == "single_restate":
            plan = strip_rule_lines(plan)
        heads, seen = [], set()
        for m in DAY_HEAD.finditer(plan):
            d = int(m.group(1))
            if d not in seen and 1 <= d <= r["D"]:
                seen.add(d)
                heads.append((d, m.end(), m.start()))
        for i, (d, end, _) in enumerate(heads):
            nxt = heads[i + 1][2] if i + 1 < len(heads) else len(plan)
            stop = OTHER_HEAD.search(plan, end, nxt)
            body = plan[end: stop.start() if stop else nxt]
            c = cell[(g, fam[r["design"]], "last" if d == r["D"] else "ordinary")]
            c["days"] += 1
            if word in normalize(body):
                c["w_ok"].append(len(body.split()))
            else:
                c["miss"] += 1
                c["miss_meal"] += int(bool(MEAL.search(body)))
                c["w_miss"].append(len(body.split()))
    out = []
    for (g, f_, which), c in sorted(cell.items()):
        out.append({"group": g, "family": f_, "day": which, "days": c["days"], "missing_rule": c["miss"],
                    "missing_with_meal": c["miss_meal"],
                    "share_with_meal": c["miss_meal"] / c["miss"] if c["miss"] else float("nan"),
                    "median_words_missing": float(np.median(c["w_miss"])) if c["w_miss"] else float("nan"),
                    "median_words_ok": float(np.median(c["w_ok"])) if c["w_ok"] else float("nan")})
    write("lastday_anatomy.csv", out)
    return out


# ------------------------------------------------------------------ judge verdict on the daily rule vs our day-level pattern
def judge_lastday(runs, days):
    path = ROOT / "results" / "part1" / "judge_verdicts.jsonl"
    if not path.exists():
        return []
    by = defaultdict(list)
    for x in days:
        by[x["run_id"]].append(x)
    tab = defaultdict(lambda: [0, 0])
    for line in path.read_text(encoding="utf-8").splitlines():
        j = json.loads(line)
        v = j.get("verdict") or {}
        dk = [k for k in v if k.startswith("daily:")]
        if not dk or j["run_id"] not in by:
            continue
        d = by[j["run_id"]]
        ord_ok = all(x["satisfied"] for x in d if not x["last"])
        last_ok = all(x["satisfied"] for x in d if x["last"])
        pat = "allok" if ord_ok and last_ok else "onlylast" if ord_ok else "ordonly" if last_ok else "ordlast"
        tab[pat][0] += 1
        tab[pat][1] += int(bool(v[dk[0]]))
    out = [{"pattern": k, "plans": n, "judge_daily_rule_met": t, "judge_daily_rule_unmet": n - t}
           for k, (n, t) in sorted(tab.items())]
    write("judge_lastday.csv", out)
    return out


def rq2(runs):
    """Supervisor review rounds (Llama 3.3 70B, five hard trips, 2 repeats): reported for completeness."""
    src = RES / "results_regraded.csv"
    out = []
    rows_ = [r for r in csv.DictReader(src.open(encoding="utf-8")) if r["experiment"] == "rq2" and r["status"] == "ok"]
    for k in sorted({r["max_rounds"] for r in rows_}):
        rs = [r for r in rows_ if r["max_rounds"] == k]
        out.append({"max_rounds": k, "runs": len(rs), "valid": sum(int(r["valid_plan"]) for r in rs),
                    "tokens": float(np.mean([int(r["tokens_total"]) for r in rs]))})
    write("rq2_rounds.csv", out)
    return out


def main():
    runs, days = build()
    judge_lastday(runs, days)
    rq2(runs)
    restate(runs)
    failclosed()
    anatomy(runs)
    factorial(runs)
    retention(runs, days)
    chunks(runs, days)
    dose(runs)
    cost(runs)
    speccurve(runs)
    timeline(runs)
    sonnet(runs, days)
    lastday(runs, days)
    sonnet_factorial(runs, days)
    NUM["day_observations"] = len(days)
    NUM["plans_with_daily_rule"] = len({x["run_id"] for x in days})
    (OUT / "numbers.json").write_text(json.dumps(NUM, indent=1), encoding="utf-8")
    print(json.dumps(NUM))


if __name__ == "__main__":
    main()
