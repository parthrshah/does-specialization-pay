"""Subprocess entry point that runs the official TravelPlanner constraint checks.

Isolated in its own process because the upstream modules `os.chdir` on import
and load ~2 GB of pandas tables. Usage:
    python -m parity.eval_worker --input plans.jsonl --output checks.jsonl --split validation --data-dir data
Input lines: {"key": str, "task_idx": int | "query_data": dict, "plan": [day dicts]}
Persistent mode (`--serve`): one request per stdin line, one result per stdout line.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TP_ROOT = ROOT / "third_party" / "travelplanner"


def _py(x):
    if isinstance(x, dict):
        return {k: _py(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_py(v) for v in x]
    if hasattr(x, "item"):
        return x.item()
    return x


def _load_checkers():
    sys.path.insert(0, str(TP_ROOT))
    os.chdir(TP_ROOT / "evaluation")
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):
        from evaluation.commonsense_constraint import evaluation as commonsense_eval
        from evaluation.hard_constraint import evaluation as hard_eval
    return commonsense_eval, hard_eval


def check_one(rec: dict, tasks: dict, commonsense_eval, hard_eval) -> dict:
    """One plan -> official check results. `query_data` in the record overrides `task_idx`."""
    import contextlib
    import io

    qd = rec.get("query_data") or tasks[int(rec["task_idx"])].query_data()
    plan = rec.get("plan") or []
    cs = hard = err = None
    if plan:
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                cs = commonsense_eval(qd, plan)
                if cs and cs["is_not_absent"][0] and cs["is_valid_information_in_sandbox"][0]:
                    hard = hard_eval(qd, plan)
        except Exception as e:  # noqa: BLE001 - upstream raises on unparseable plans
            err = f"{type(e).__name__}: {e}"
            cs, hard = None, None
    return {"key": rec.get("key"), "commonsense": _py(cs), "hard": _py(hard), "error": err}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input")
    ap.add_argument("--output")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--serve", action="store_true", help="persistent mode: one JSON request per stdin line")
    args = ap.parse_args()
    data_dir = Path(args.data_dir).resolve()

    sys.path.insert(0, str(ROOT))
    from parity.data import load_tasks

    tasks = {t.idx: t for t in load_tasks(args.split, data_dir)} if (data_dir / f"{args.split}.csv").exists() else {}
    commonsense_eval, hard_eval = _load_checkers()

    if args.serve:
        sys.stdout.write(json.dumps({"ready": True}) + "\n")
        sys.stdout.flush()
        for line in sys.stdin:
            if not line.strip():
                continue
            try:
                out = check_one(json.loads(line), tasks, commonsense_eval, hard_eval)
            except Exception as e:  # noqa: BLE001 - never kill the server on one bad request
                out = {"key": None, "commonsense": None, "hard": None, "error": f"{type(e).__name__}: {e}"}
            sys.stdout.write(json.dumps(out) + "\n")
            sys.stdout.flush()
        return

    inp, out = Path(args.input).resolve(), Path(args.output).resolve()
    with open(inp) as f, open(out, "w") as w:
        for line in f:
            w.write(json.dumps(check_one(json.loads(line), tasks, commonsense_eval, hard_eval)) + "\n")
            w.flush()  # line-at-a-time so an interrupted run keeps its finished checks (see cache_dir)


if __name__ == "__main__":
    main()
