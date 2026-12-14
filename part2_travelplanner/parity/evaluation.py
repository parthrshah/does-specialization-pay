"""Scoring: official TravelPlanner constraint checks, aggregated per plan and per split.

Per-plan outputs (used for paired statistics across conditions):
  delivered, commonsense_pass, hard_pass, final_pass,
  cs_true (0-8), hard_true, hard_applicable, micro (constraint satisfaction rate)
Split-level outputs reproduce the official metric definitions (eval.py):
  Delivery Rate, Commonsense Micro/Macro, Hard Micro/Macro, Final Pass Rate.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .data import Task

ROOT = Path(__file__).resolve().parents[1]
COMMONSENSE_KEYS = [
    "is_valid_information_in_current_city",
    "is_valid_information_in_sandbox",
    "is_reasonable_visiting_city",
    "is_valid_restaurants",
    "is_valid_transportation",
    "is_valid_attractions",
    "is_valid_accommodation",
    "is_not_absent",
]
HARD_KEYS = ["valid_cost", "valid_room_rule", "valid_cuisine", "valid_room_type", "valid_transportation"]
PAPER_NAMES = {
    "is_valid_information_in_current_city": "Within Current City",
    "is_valid_information_in_sandbox": "Within Sandbox",
    "is_reasonable_visiting_city": "Reasonable City Route",
    "is_valid_restaurants": "Diverse Restaurants",
    "is_valid_transportation": "Non-conf. Transportation",
    "is_valid_attractions": "Diverse Attractions",
    "is_valid_accommodation": "Minimum Nights Stay",
    "is_not_absent": "Complete Information",
    "valid_cost": "Budget",
    "valid_room_rule": "Room Rule",
    "valid_cuisine": "Cuisine",
    "valid_room_type": "Room Type",
    "valid_transportation": "Transportation",
}
LOCAL_TO_HARD = {
    "house rule": "valid_room_rule",
    "cuisine": "valid_cuisine",
    "room type": "valid_room_type",
    "transportation": "valid_transportation",
}


def _read_checks(paths) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for p in paths:
        for line in Path(p).read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:  # a torn last line from an interrupted worker
                continue
            if r.get("key") is not None:
                out[r["key"]] = r
    return out


def run_official_checks(
    items: list[dict],
    split: str = "validation",
    data_dir: str | Path = "data",
    workers: int | None = None,
    cache_dir: str | Path | None = None,
) -> dict[str, dict]:
    """items: [{"key", "task_idx", "plan"}] -> {key: {"commonsense", "hard", "error"}}

    Large batches are split across `workers` evaluator processes (default: up to 2, or
    PARITY_EVAL_WORKERS); each process loads the official tables (~1.4 GB) once.
    With `cache_dir`, workers write there line by line and finished checks are reused,
    so an interrupted scoring run resumes instead of starting over.
    """
    if not items:
        return {}
    if cache_dir is not None:
        cache_dir = Path(cache_dir).resolve()  # workers run from the evaluator's directory
        cache_dir.mkdir(parents=True, exist_ok=True)
        done = _read_checks(sorted(cache_dir.glob("*.jsonl")))
        todo = [i for i in items if i["key"] not in done]
        if todo:
            stamp = f"{int(time.time())}-{os.getpid()}"
            _run_workers(todo, split, data_dir, workers, lambda w: cache_dir / f"part-{stamp}-{w}.jsonl")
            done = _read_checks(sorted(cache_dir.glob("*.jsonl")))
        return {i["key"]: done[i["key"]] for i in items if i["key"] in done}
    with tempfile.TemporaryDirectory() as td:
        return _run_workers(items, split, data_dir, workers, lambda w: Path(td) / f"out{w}.jsonl")


def _run_workers(items, split, data_dir, workers, out_path) -> dict[str, dict]:
    if workers is None:  # auto: parallel only for large batches (each worker costs ~45 s to start)
        auto = int(os.environ.get("PARITY_EVAL_WORKERS", "0")) or min(2, os.cpu_count() or 1)
        workers = auto if len(items) >= 200 else 1
    workers = max(1, min(workers, len(items)))
    with tempfile.TemporaryDirectory() as td:
        procs = []
        for w in range(workers):
            src, dst = Path(td) / f"in{w}.jsonl", Path(out_path(w)).resolve()
            src.write_text("".join(json.dumps(i) + "\n" for i in items[w::workers]))
            cmd = [
                sys.executable,
                "-m",
                "parity.eval_worker",
                "--input",
                str(src),
                "--output",
                str(dst),
                "--split",
                split,
                "--data-dir",
                str(Path(data_dir).resolve()),
            ]
            procs.append((subprocess.Popen(cmd, cwd=str(ROOT)), Path(dst).resolve()))
        out: dict[str, dict] = {}
        try:
            for proc, dst in procs:
                if proc.wait() != 0:
                    raise RuntimeError(f"evaluator worker failed with exit code {proc.returncode}")
                out.update(_read_checks([dst]))
        finally:  # never leave a worker running against a deleted temp directory
            for proc, _ in procs:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
        return out


def applicable_hard(task: Task) -> list[str]:
    return ["valid_cost"] + [LOCAL_TO_HARD[k] for k, v in task.local_constraint.items() if v is not None]


def plan_scores(task: Task, check: dict | None, plan: list | None) -> dict:
    delivered = bool(plan)
    cs, hard = (check or {}).get("commonsense"), (check or {}).get("hard")
    applicable = applicable_hard(task)
    cs_vals = {k: (cs[k][0] if cs and k in cs else None) for k in COMMONSENSE_KEYS}
    hard_vals = {k: (hard[k][0] if hard and k in hard else None) for k in HARD_KEYS}
    cs_true = sum(v is True for v in cs_vals.values())
    hard_true = sum(hard_vals[k] is True for k in applicable)
    cs_pass = bool(cs) and all(v is None or v for v in cs_vals.values())
    hard_pass = hard is not None and all(v is None or v for v in hard_vals.values())
    return {
        "delivered": delivered,
        "commonsense_pass": cs_pass and hard is not None,
        "hard_pass": hard_pass,
        "final_pass": cs_pass and hard_pass,
        "cs_true": cs_true,
        "hard_true": hard_true,
        "hard_applicable": len(applicable),
        "micro": (cs_true + hard_true) / (len(COMMONSENSE_KEYS) + len(applicable)),
        "constraints": {PAPER_NAMES[k]: v for k, v in {**cs_vals, **{k: hard_vals[k] for k in applicable}}.items()},
        "eval_error": (check or {}).get("error"),
    }


def split_metrics(rows: list[dict]) -> dict:
    """Official definitions over a set of per-plan score dicts (one per query)."""
    n = len(rows)
    if n == 0:
        return {}
    return {
        "n": n,
        "Delivery Rate": sum(r["delivered"] for r in rows) / n,
        "Commonsense Micro": sum(r["cs_true"] for r in rows) / (8 * n),
        "Commonsense Macro": sum(r["commonsense_pass"] for r in rows) / n,
        "Hard Micro": sum(r["hard_true"] for r in rows) / max(1, sum(r["hard_applicable"] for r in rows)),
        "Hard Macro": sum(r["hard_pass"] for r in rows) / n,
        "Final Pass Rate": sum(r["final_pass"] for r in rows) / n,
        "Constraint Satisfaction (mean micro)": sum(r["micro"] for r in rows) / n,
    }
