"""Command line: download | stats | greedy | power | run | score | report | spend | policy | parse-eval | serve."""

from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.request
from collections import Counter
from pathlib import Path

HF_DATASET = "https://huggingface.co/datasets/osunlp/TravelPlanner/resolve/main"
HF_DB = "https://huggingface.co/spaces/osunlp/TravelPlannerLeaderboard/resolve/main/database"
DB_FILES = [
    "accommodations/clean_accommodations_2022.csv",
    "attractions/attractions.csv",
    "background/citySet.txt",
    "background/citySet_with_states.txt",
    "background/stateSet.txt",
    "googleDistanceMatrix/distance.csv",
    "restaurants/clean_restaurant_2022.csv",
    "flights/clean_Flights_2022.csv",
]


def cmd_download(a) -> None:
    d = Path(a.data_dir)
    (d / "database").mkdir(parents=True, exist_ok=True)
    for split in ("validation", "train"):
        dst = d / f"{split}.csv"
        if not dst.exists():
            print("downloading", dst)
            urllib.request.urlretrieve(f"{HF_DATASET}/{split}.csv", dst)
    for rel in DB_FILES:
        dst = d / "database" / rel
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            print("downloading", dst, "(flights is ~300 MB)" if "Flights" in rel else "")
            urllib.request.urlretrieve(f"{HF_DB}/{rel}", dst)
    print("done")


def cmd_stats(a) -> None:
    from .data import load_tasks

    tasks = load_tasks(a.split, a.data_dir)
    cells = Counter((t.level, t.days) for t in tasks)
    local = Counter()
    for t in tasks:
        for k, v in t.local_constraint.items():
            if v is not None:
                local[(t.level, k)] += 1
    out = {
        "n": len(tasks),
        "cells": {f"{lv}-{d}d": cells[(lv, d)] for lv in ("easy", "medium", "hard") for d in (3, 5, 7)},
        "hard_constraints_per_query_by_level": {
            lv: round(
                sum(t.n_hard_constraints for t in tasks if t.level == lv) / max(1, sum(t.level == lv for t in tasks)), 2
            )
            for lv in ("easy", "medium", "hard")
        },
        "local_constraints": {f"{lv}:{k}": c for (lv, k), c in sorted(local.items())},
        "people": dict(Counter(t.people_number for t in tasks)),
        "budget_usd": {
            "min": min(t.budget for t in tasks),
            "median": sorted(t.budget for t in tasks)[len(tasks) // 2],
            "max": max(t.budget for t in tasks),
        },
        "applicable_hard_checks": sum(t.n_hard_constraints for t in tasks),
        "commonsense_checks": 8 * len(tasks),
    }
    print(json.dumps(out, indent=1))


def cmd_greedy(a) -> None:
    from .baselines import GreedyPlanner
    from .data import load_tasks
    from .evaluation import plan_scores, run_official_checks, split_metrics
    from .sandbox import Sandbox

    tasks = load_tasks(a.split, a.data_dir)
    gp = GreedyPlanner(Sandbox(a.data_dir))
    items = [{"key": f"greedy-{t.idx}", "task_idx": t.idx, "plan": gp.plan(t) or []} for t in tasks]
    checks = run_official_checks(items, a.split, a.data_dir)
    rows = []
    for t, it in zip(tasks, items, strict=True):
        s = plan_scores(t, checks[it["key"]], it["plan"])
        s.update(task_idx=t.idx, level=t.level, days=t.days)
        rows.append(s)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    res = {"overall": split_metrics(rows)}
    for lv in ("easy", "medium", "hard"):
        res[lv] = split_metrics([r for r in rows if r["level"] == lv])
    print(json.dumps(res, indent=1))


def cmd_power(a) -> None:
    """Minimum detectable effect for the paired final-pass comparison (exact McNemar, 80% power)."""
    from .stats import mde_mcnemar, n_mcnemar

    rows = []
    for p_disc in a.discordant:
        for alpha, label in ((0.05, "alpha=0.05"), (0.05 / a.contrasts, f"Holm worst case, {a.contrasts} contrasts")):
            rows.append(
                {
                    "n_pairs": a.n,
                    "discordant_rate": p_disc,
                    "test": label,
                    "mde_points": round(100 * mde_mcnemar(a.n, p_disc, alpha, a.power), 1),
                    "n_for_10_points": math.ceil(n_mcnemar(0.10, p_disc, alpha, a.power)) if p_disc > 0.01 else None,
                }
            )
    print(json.dumps(rows, indent=1))


def cmd_run(a) -> None:
    from .config import ExperimentConfig
    from .runner import run_experiment

    cfg = ExperimentConfig.from_yaml(a.config)
    if a.model:
        cfg.models = a.model
    make = None
    sb = None
    if not a.scripted and any(m.upper().startswith("TBD") for m in cfg.models):
        sys.exit(
            "Models are still TBD in the config. Pass e.g. --model groq:openai/gpt-oss-120b "
            "(Groq retired llama-3.3-70b-versatile and llama-3.1-8b-instant on 2026-08-16)"
        )
    if a.scripted:
        from .sandbox import Sandbox
        from .scripted import scripted_factory

        sb = Sandbox(cfg.data_dir)
        make = scripted_factory(sb)
        cfg.output = str(Path(cfg.output_path).with_name(cfg.output_path.stem + ".scripted.jsonl"))
    run_experiment(cfg, make_model=make, limit=a.limit, sandbox=sb)


def cmd_score(a) -> None:
    from .analysis import score_run_file

    print(score_run_file(a.runs, a.split, a.data_dir))


def cmd_report(a) -> None:
    from .analysis import report

    wm = "SCRIPTED DRY RUN - NOT RESULTS" if "scripted" in Path(a.runs).name else None
    print(json.dumps(report(a.runs, a.out, a.split, a.data_dir, watermark=wm), indent=1))


def cmd_results(a) -> None:
    from .analysis import build_all

    summary = build_all(a.runs_dir, a.out, a.split, a.data_dir)
    print(json.dumps({"episodes": summary["episodes"], "out": a.out}, indent=1))


def cmd_spend(a) -> None:
    """Dollars spent per run file and in total (from the ledgers recorded in each episode)."""
    from .runner import spent_usd

    rows, total = [], 0.0
    for f in sorted(Path(a.runs_dir).glob("*.jsonl")):
        if f.name.endswith(".scores.jsonl"):
            continue
        usd = spent_usd(f)
        n = sum(1 for line in f.read_text().splitlines() if line.strip())
        rows.append({"file": f.name, "episodes": n, "usd": round(usd, 4)})
        total += usd
    print(json.dumps({"files": rows, "total_usd": round(total, 4)}, indent=1))


def cmd_policy(a) -> None:
    """Routing policy per model from the main sweeps (complete paired blocks only)."""
    import pandas as pd

    from .analysis import clean_episodes, complete_blocks, episode_frame, score_run_file
    from .service.policy import derive_policy

    aliases = {"anthropic:claude-haiku-5-5": "haiku", "anthropic:claude-sonnet-5-5": "sonnet"}
    frames = []
    for runs in a.runs:
        scores = Path(runs).with_suffix(".scores.jsonl")
        if not scores.exists() or scores.stat().st_mtime < Path(runs).stat().st_mtime:
            scores = score_run_file(runs, a.split, a.data_dir)
        frames.append(complete_blocks(clean_episodes(episode_frame(scores))))
    df = pd.concat(frames, ignore_index=True)
    models = {}
    for model in sorted(df["model"].unique()):
        pol = derive_policy(df, model, a.tolerance, source={"runs": [str(r) for r in a.runs]})
        models[aliases.get(model, model)] = pol.to_json()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"models": models}, indent=1))
    summary = {
        alias: {"default": m["default"], "cells": {k: v["strategy"] for k, v in m["cells"].items()}}
        for alias, m in models.items()
    }
    print(json.dumps(summary, indent=1))


def cmd_parse_eval(a) -> None:
    """Accuracy of the request parser against the benchmark's structured fields."""
    from concurrent.futures import ThreadPoolExecutor

    from .data import interleave_cells, load_tasks
    from .service.parser import Geo, ParseError, RequestParser

    tasks = interleave_cells(load_tasks(a.split, a.data_dir), 0)[: a.n]
    parser = RequestParser(a.model, Geo.load(a.data_dir))

    def one(t):
        try:
            req, usage = parser(t.query)
        except ParseError as e:
            return t, None, {"cost_usd": 0.0}, str(e)
        return t, req, usage, None

    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(one, tasks))
    fields = [
        "org",
        "dest",
        "days",
        "visiting_city_number",
        "dates",
        "people_number",
        "budget",
        "local_constraint",
        "tier",
    ]
    hits = Counter()
    errors, cost = [], 0.0
    for t, req, usage, err in results:
        cost += float(usage.get("cost_usd", 0.0) or 0.0)
        if req is None:
            errors.append({"idx": t.idx, "error": err})
            continue
        lc = req.local_constraint.as_evaluator_dict()
        truth_lc = {k: (sorted(v) if isinstance(v, list) else v) for k, v in t.local_constraint.items()}
        got = {
            "org": req.org,
            "dest": req.dest,
            "days": req.days,
            "visiting_city_number": req.visiting_city_number,
            "dates": list(req.dates),
            "people_number": req.people_number,
            "budget": req.budget,
            "local_constraint": {k: (sorted(v) if isinstance(v, list) else v) for k, v in lc.items()},
            "tier": req.tier,
        }
        truth = {
            "org": t.org,
            "dest": t.dest,
            "days": t.days,
            "visiting_city_number": t.visiting_city_number,
            "dates": list(t.dates),
            "people_number": t.people_number,
            "budget": t.budget,
            "local_constraint": truth_lc,
            "tier": t.level,
        }
        for f in fields:
            hits[f] += got[f] == truth[f]
        hits["all"] += all(got[f] == truth[f] for f in fields)
        if got != truth and len(errors) < 12:
            errors.append({"idx": t.idx, "diff": {f: [got[f], truth[f]] for f in fields if got[f] != truth[f]}})
    n = len(tasks)
    out = {
        "model": a.model,
        "n": n,
        "parsed": n - sum(1 for r in results if r[1] is None),
        "accuracy": {f: round(hits[f] / n, 4) for f in fields + ["all"]},
        "cost_usd": round(cost, 4),
        "examples_of_errors": errors,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "examples_of_errors"}, indent=1))


def cmd_serve(a) -> None:
    import logging

    import uvicorn

    from .service.app import create_app

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    uvicorn.run(create_app(), host=a.host, port=a.port, log_level="info", proxy_headers=True)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="parity", description=__doc__)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--split", default="validation")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download").set_defaults(fn=cmd_download)
    sub.add_parser("stats").set_defaults(fn=cmd_stats)
    g = sub.add_parser("greedy")
    g.add_argument("--out", default="runs/greedy_validation.scores.jsonl")
    g.set_defaults(fn=cmd_greedy)
    pw = sub.add_parser("power", help="minimum detectable effect for n paired queries")
    pw.add_argument("--n", type=int, default=180)
    pw.add_argument("--discordant", type=float, nargs="+", default=[0.1, 0.2, 0.3])
    pw.add_argument("--contrasts", type=int, default=3)
    pw.add_argument("--power", type=float, default=0.8)
    pw.set_defaults(fn=cmd_power)
    r = sub.add_parser("run")
    r.add_argument("config")
    r.add_argument("--limit", type=int)
    r.add_argument("--model", action="append", help="provider:model, repeatable; overrides the config")
    r.add_argument("--scripted", action="store_true", help="use the deterministic stand-in model (plumbing check)")
    r.set_defaults(fn=cmd_run)
    s = sub.add_parser("score")
    s.add_argument("runs")
    s.set_defaults(fn=cmd_score)
    rp = sub.add_parser("report")
    rp.add_argument("runs")
    rp.add_argument("--out", default="results")
    rp.set_defaults(fn=cmd_report)
    rs = sub.add_parser("results", help="score all Claude run files and build every table and figure")
    rs.add_argument("--runs-dir", default="runs")
    rs.add_argument("--out", default="results")
    rs.set_defaults(fn=cmd_results)
    sp = sub.add_parser("spend", help="dollars spent per run file")
    sp.add_argument("--runs-dir", default="runs")
    sp.set_defaults(fn=cmd_spend)
    po = sub.add_parser("policy", help="derive the API routing policy from scored runs")
    po.add_argument("runs", nargs="+")
    po.add_argument("--tolerance", type=float, default=0.02)
    po.add_argument("--out", default="results/policy.json")
    po.set_defaults(fn=cmd_policy)
    pe = sub.add_parser("parse-eval", help="accuracy of the API's request parser on benchmark queries")
    pe.add_argument("--model", default="anthropic:claude-haiku-5-5")
    pe.add_argument("--n", type=int, default=180)
    pe.add_argument("--out", default="results/parser_accuracy.json")
    pe.set_defaults(fn=cmd_parse_eval)
    sv = sub.add_parser("serve", help="run the planning API (configure with PLANNER_* env vars)")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    sv.set_defaults(fn=cmd_serve)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main(sys.argv[1:])
