"""
analysis/part1_decay.py
=======================
Position-dependent rule decay (pre-registered in Amendment 4 of
part1_tripmate/docs/bridge_preregistration.md).

For every saved TripMate plan whose trip has an "every day" food rule (hard trips of RQ1, RQ1L, RQ4,
RQ5 and the long trips of RQ6), split the Day-by-Day section into its day sections and record, for
each day that is present, whether that day mentions the food word (e.g. "vegetarian"). Lines that
start with "Rules for today:" are removed first (RQ6 restate control), exactly as the grader does.

Outputs (results/part1/):
  decay_days.csv        one row per (plan, day): model, design, day, D, rel_pos, satisfied
  decay_summary.csv     satisfaction by relative third + early-to-late delta with a cluster
                        bootstrap CI over trips, per model x design
  decay_gee.txt         GEE linear-probability model: satisfied ~ rel_pos * one_call + C(model) + C(D),
                        cluster = plan (a logistic link is not identified: day-by-day plans are
                        almost all 1, i.e. complete separation)
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
P1 = ROOT / "part1_tripmate"
sys.path.insert(0, str(P1))
from core.json_utils import normalize  # noqa: E402
from core.plan_checker import DAILY_WORDS, strip_rule_lines, strip_summary  # noqa: E402

OUT = ROOT / "results" / "part1"
RES = P1 / "experiments" / "results"
TASK_FILES = ["tasks.json", "tasks_replication.json", "tasks_long.json"]
CSVS = ["results_regraded.csv", "results_rq5_regraded.csv", "results_rq6_regraded.csv"]
EXPERIMENTS = {"rq1", "rq1L", "rq4", "rq5", "rq6"}          # no injected errors, no hub sweeps
ONE_CALL = {"single", "single_2.5x", "single_5x", "single_emph", "single_restate", "pipeline", "hub"}

DAY_HEAD = re.compile(r"^\s*#{1,6}\s*\**\s*day\s*(\d{1,2})\b[^\n]*$", re.IGNORECASE | re.MULTILINE)
OTHER_HEAD = re.compile(r"^\s*#{1,2}\s+(?!.*\bday\s*\d)", re.IGNORECASE | re.MULTILINE)


def day_texts(plan: str) -> dict[int, str]:
    """{day number: text of that day's section}. A section ends at the next day heading or at the next
    top-level (#/##) heading that is not a day, so the budget/recommendation sections that follow the
    last day are not counted as part of it. First occurrence wins if a day appears twice."""
    text = strip_rule_lines(strip_summary(plan or ""))
    heads = list(DAY_HEAD.finditer(text))
    out: dict[int, str] = {}
    for i, m in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        stop = OTHER_HEAD.search(text, m.end(), end)
        body = text[m.end(): stop.start() if stop else end]
        out.setdefault(int(m.group(1)), body)
    return out


def safe_name(run_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", run_id)


def load_rows():
    tasks = {}
    for f in TASK_FILES:
        p = P1 / "experiments" / f
        if p.exists():
            tasks.update({t["id"]: t for t in json.loads(p.read_text(encoding="utf-8"))})
    rows = []
    for f in CSVS:
        p = RES / f
        if p.exists():
            rows += [r for r in csv.DictReader(p.open(encoding="utf-8")) if r["status"] == "ok"]
    return tasks, rows


def model_label(r) -> str:
    if r["model_key"] == "haiku":
        return "haiku_x3" if str(r.get("output_scale") or "").startswith("3") else "haiku"
    return r["model_key"]


def build_day_table():
    tasks, rows = load_rows()
    out = []
    for r in rows:
        if r["experiment"] not in EXPERIMENTS or r["inject"] not in ("0", "", "False"):
            continue
        t = tasks[r["task_id"]]
        words = [w for w in t.get("must_mention", []) if w in DAILY_WORDS]
        if not words:
            continue
        word = normalize(words[0]).strip()
        plan = (RES / "plans" / f"{safe_name(r['run_id'])}.md").read_text(encoding="utf-8")
        days = day_texts(plan)
        D = int(t["days"])
        for d in range(1, D + 1):
            present = d in days
            out.append({
                "run_id": r["run_id"], "experiment": r["experiment"], "model": model_label(r),
                "design": r["condition"], "task_id": r["task_id"], "D": D, "day": d,
                "rel_pos": round((d - 1) / (D - 1), 4) if D > 1 else 0.0,
                "third": min(2, int(3 * (d - 1) / D)),
                "present": int(present),
                "satisfied": int(present and word in normalize(days[d])),
            })
    return out


def cluster_boot_delta(recs, n_boot=10000, seed=0):
    """Early-to-late delta (first third minus last third, days present only) with a bootstrap over
    trips (resample trips, keep every plan and day of a resampled trip)."""
    by_trip = defaultdict(list)
    for x in recs:
        if x["present"]:
            by_trip[x["task_id"]].append(x)
    trips = sorted(by_trip)

    def delta(sample):
        e = [x["satisfied"] for t in sample for x in by_trip[t] if x["third"] == 0]
        l = [x["satisfied"] for t in sample for x in by_trip[t] if x["third"] == 2]
        return (np.mean(e) - np.mean(l)) if e and l else np.nan

    point = delta(trips)
    rng = np.random.default_rng(seed)
    boots = [delta(list(rng.choice(trips, size=len(trips), replace=True))) for _ in range(n_boot)]
    boots = np.array([b for b in boots if not np.isnan(b)])
    return point, np.percentile(boots, 2.5), np.percentile(boots, 97.5), len(trips)


def summarize(day_rows):
    groups = defaultdict(list)
    for x in day_rows:
        groups[(x["model"], x["design"])].append(x)
    summary = []
    for (model, design), recs in sorted(groups.items()):
        pres = [x for x in recs if x["present"]]
        thirds = [np.mean([x["satisfied"] for x in pres if x["third"] == k]) if any(
            x["third"] == k for x in pres) else np.nan for k in range(3)]
        d, lo, hi, n_trips = cluster_boot_delta(recs)
        summary.append({
            "model": model, "design": design, "plans": len({x["run_id"] for x in recs}), "trips": n_trips,
            "days_present": round(np.mean([x["present"] for x in recs]), 3),
            "sat_all": round(np.mean([x["satisfied"] for x in pres]), 3) if pres else "",
            "sat_early": round(thirds[0], 3), "sat_mid": round(thirds[1], 3), "sat_late": round(thirds[2], 3),
            "delta": round(d, 3), "delta_lo": round(lo, 3), "delta_hi": round(hi, 3),
        })
    return summary


def gee(day_rows, path: Path):
    import pandas as pd
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    df = pd.DataFrame([x for x in day_rows if x["present"]])
    df["one_call"] = df["design"].isin(ONE_CALL).astype(int)
    df["pos"] = df["rel_pos"] - 0.5
    lines = []
    for name, sub in [("all models", df), ("llama", df[df["model"].str.startswith("llama")]),
                      ("haiku", df[df["model"].str.startswith("haiku")])]:
        if sub["one_call"].nunique() < 2:
            continue
        model = smf.gee("satisfied ~ pos * one_call + C(model) + C(D)", groups="run_id", data=sub,
                        family=sm.families.Gaussian(), cov_struct=sm.cov_struct.Exchangeable())
        fit = model.fit()
        lines.append(f"=== {name}: {len(sub)} day-observations, {sub['run_id'].nunique()} plans ===")
        lines.append(fit.summary().tables[1].as_text())
    path.write_text("\n\n".join(lines) + "\n", encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    day_rows = build_day_table()
    with (OUT / "decay_days.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(day_rows[0]))
        w.writeheader()
        w.writerows(day_rows)
    summary = summarize(day_rows)
    with (OUT / "decay_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    gee(day_rows, OUT / "decay_gee.txt")
    for s in summary:
        print(f"{s['model']:9s} {s['design']:15s} plans={s['plans']:3d} trips={s['trips']:2d} "
              f"present={s['days_present']:.2f} early={s['sat_early']:.2f} mid={s['sat_mid']:.2f} "
              f"late={s['sat_late']:.2f} delta={s['delta']:+.2f} [{s['delta_lo']:+.2f},{s['delta_hi']:+.2f}]")


if __name__ == "__main__":
    main()
