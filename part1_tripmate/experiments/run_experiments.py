"""
experiments/run_experiments.py
==============================
Runs every experiment automatically and records one CSV row per run.

Usage (from the project folder):
    python experiments/run_experiments.py --mock --pilot   # free test, 6 fake runs
    python experiments/run_experiments.py --mock           # free test, every planned run with a fake model
    python experiments/run_experiments.py --pilot          # 6 real runs (~2-4 min, a few cents)
    python experiments/run_experiments.py                  # every planned run, all models (about $2)
    python experiments/run_experiments.py --models llama70b,llama8b --only rq1,rq2,rq3   # original Llama study, 300 runs

Useful options:
    --models llama70b            only one model
    --only rq1,rq3               only some experiments
    --workers 3                  fewer parallel runs (if you see rate-limit errors)
    --max-spend 4                stop starting new runs after $4

Output files (experiments/results/):
    results.csv            one row per run (real runs)
    results_pilot.csv      pilot runs
    results_mock*.csv      mock runs (kept separate so they never mix with real data)
    plans/<run>.md         the final plan of every run, so you can read any of them

Safe to stop and restart: runs already marked "ok" in the CSV are skipped,
failed runs ("error") are tried again.
"""
import argparse
import csv
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # allow "import core"

from experiments import config  # noqa: E402

CSV_COLUMNS = [
    "run_id", "experiment", "model_key", "model", "task_id", "tier", "condition", "repeat",
    "max_rounds", "verify", "inject", "inject_type",
    # compute
    "budget_tokens", "tokens_in", "tokens_out", "tokens_total", "llm_calls", "cost_usd",
    "latency_s", "budget_hit", "rounds_used", "single_iterations", "agent_tokens",
    # plan quality
    "valid_plan", "constraints_passed", "constraints_total", "constraint_pass_rate",
    "json_ok", "failed_constraints",
    # verification + error propagation
    "verify_steps", "checks_failed", "issues_found", "caught_at", "error_in_final",
    "routing", "status", "error", "timestamp",
    # added Dec 14 2026 (empty for earlier runs)
    "output_scale", "truncated_calls",
]

_csv_lock = threading.Lock()


# ------ CSV helpers
def read_rows(path: Path) -> list:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def append_row(path: Path, row: dict):
    with _csv_lock:
        new_file = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
            if new_file:
                writer.writeheader()
            writer.writerow(row)


# ------- equal compute budget
def reference_budget(rows: list, model_key: str, task_id: str, tier: str,
                     factor: float = config.BUDGET_FACTOR, experiment: str = "rq1") -> int:
    """Budget = BUDGET_FACTOR x the pipeline's average tokens on the same task and model
    (from the RQ1 pipeline runs). Falls back to the tier average, then a default."""
    def pipeline_tokens(match):
        return [int(r["tokens_total"]) for r in rows
                if r["status"] == "ok" and r["experiment"] == experiment and r["condition"] == "pipeline"
                and r["model_key"] == model_key and match(r)]

    values = pipeline_tokens(lambda r: r["task_id"] == task_id) or pipeline_tokens(lambda r: r["tier"] == tier)
    base = sum(values) / len(values) if values else config.DEFAULT_BUDGET
    return int(base * factor)


# ------ one run
def execute_run(spec, task, task_index, tool_data, budget, graphs, mock, plans_dir) -> dict:
    from core.context import RunContext
    from core import prompts
    from core.graphs import initial_state, run_pipeline_daybyday, run_single_agent, run_single_daybyday
    from core.injection import choose_injection, contains_canary
    from core.llm_client import LLMClient, UsageTracker
    from core.plan_checker import check_plan

    model = config.MODELS[spec["model_key"]]
    inject_type = choose_injection(task_index, tool_data) if spec["inject"] else ""
    tracker = UsageTracker(budget_tokens=budget)
    tags = [spec["experiment"], spec["condition"], spec["model_key"], spec["task_id"]]
    scale = config.OUTPUT_SCALE.get(spec["experiment"], 1.0)
    llm = LLMClient(model=model, tracker=tracker, mock=mock, temperature=config.TEMPERATURE,
                    tags=tags, metadata={"run_id": spec["run_id"]}, max_tokens_scale=scale)
    ctx = RunContext(llm=llm, task=task, verify=spec["verify"], inject=inject_type or None,
                     max_rounds=spec["max_rounds"])

    row = {k: spec.get(k, "") for k in ["run_id", "experiment", "model_key", "task_id", "tier",
                                        "condition", "repeat", "max_rounds"]}
    row.update({"model": model, "verify": int(spec["verify"]), "inject": int(spec["inject"]),
                "inject_type": inject_type, "budget_tokens": budget or "",
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")})

    final_plan, rounds_used, iterations = "", 0, ""
    start = time.time()
    try:
        graph_config = {"configurable": {"ctx": ctx}, "recursion_limit": 80,
                        "run_name": spec["run_id"], "tags": tags, "metadata": {"run_id": spec["run_id"]}}
        if spec["condition"] == config.DAYBYDAY:
            result = run_single_daybyday(ctx, task["request"], tool_data, task["days"])
            final_plan, iterations = result["final_plan"], result["iterations"]
        elif spec["condition"] == config.CONV_ARM:
            from core.graphs import run_single_conversation
            result = run_single_conversation(ctx, task["request"], tool_data, task["days"])
            final_plan, iterations = result["final_plan"], result["iterations"]
        elif spec["condition"] in config.CHUNK_ARMS:
            from core.graphs import DAYS_MAX_TOKENS, SINGLE_MAX_TOKENS
            k = config.CHUNK_ARMS[spec["condition"]]
            # per-call output allowance: the day-by-day allowance for k <= 3, the one-call single agent's
            # allowance for larger units (so no arm is cut off; truncated calls are logged)
            result = run_single_daybyday(ctx, task["request"], tool_data, task["days"], days_per_call=k,
                                         days_max_tokens=DAYS_MAX_TOKENS if 0 < k <= 3 else SINGLE_MAX_TOKENS)
            final_plan, iterations = result["final_plan"], result["iterations"]
        elif spec["condition"] == config.PIPELINE_DBD:
            result = run_pipeline_daybyday(ctx, task["request"], tool_data, task["days"])
            final_plan, iterations = result["final_plan"], result["iterations"]
        elif spec["condition"] in config.SINGLE_VARIANTS:
            max_iter = config.SINGLE_VARIANTS[spec["condition"]][1]
            extra = {"single_emph": prompts.EVERY_DAY_SENTENCE,
                     "single_restate": prompts.RESTATE_INSTRUCTION,
                     "single_lastday": prompts.LAST_DAY_SENTENCE}.get(spec["condition"], "")
            result = run_single_agent(ctx, task["request"], tool_data, max_iterations=max_iter,
                                      extra_instruction=extra)
            final_plan, iterations = result["final_plan"], result["iterations"]
        else:
            graph = graphs[spec["condition"]]
            result = graph.invoke(initial_state(task["request"], tool_data), config=graph_config)
            final_plan, rounds_used = result.get("final_plan", ""), result.get("round", 0)
        row["status"], row["error"] = "ok", ""
    except Exception as e:  # keep going; this run will be retried next time
        row["status"], row["error"] = "error", f"{type(e).__name__}: {e}"[:300]
    row["latency_s"] = round(time.time() - start, 1)

    # ---- compute
    row.update({"tokens_in": tracker.tokens_in, "tokens_out": tracker.tokens_out,
                "tokens_total": tracker.tokens_total, "llm_calls": tracker.llm_calls,
                "cost_usd": round(tracker.cost, 6), "budget_hit": int(tracker.budget_hit),
                "output_scale": scale, "truncated_calls": tracker.truncated_calls,
                "rounds_used": rounds_used, "single_iterations": iterations,
                "agent_tokens": json.dumps(tracker.per_agent()),
                "routing": ";".join(f"{r['choice']}({r['by']})" for r in ctx.routing_log)})

    # ---- plan quality
    row.update(check_plan(final_plan, task, tool_data))

    # ---- verification + propagation
    log = ctx.verification_log
    row["verify_steps"] = len(log)
    row["checks_failed"] = sum(1 for r in log if r["issues"])
    row["issues_found"] = sum(len(r["issues"]) for r in log)
    row["caught_at"] = next((r["step"] for r in log if r["canary_removed"]), "")
    row["error_in_final"] = int(contains_canary(final_plan, inject_type)) if inject_type else ""

    # ---- save the plan for reading later
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", spec["run_id"])
    (plans_dir / f"{safe}.md").write_text(final_plan or f"(no plan)\n{row['error']}", encoding="utf-8")
    return row


# ------ main loop
def run_phase(specs, tasks_by_id, task_index, tool_data, graphs, args, csv_path, plans_dir, spent):
    """Run one phase with a pool of workers. Returns the updated total spend."""
    pending = list(specs)
    in_flight = {}
    done_count = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        while pending or in_flight:
            # start new runs while we have free workers and money left
            while pending and len(in_flight) < args.workers:
                if spent >= args.max_spend:
                    print(f"\n!! Spending limit ${args.max_spend:.2f} reached - not starting new runs.")
                    pending.clear()
                    break
                spec = pending.pop(0)
                task = tasks_by_id[spec["task_id"]]
                budget = None
                cond = spec["condition"]
                if spec["experiment"] in ("rq7", "rq8", "rq9", "rq10", "rq11"):
                    # 1.25x the Claude Haiku pipeline's tokens on the same long trip (RQ6 or, for the 12 new
                    # trips, RQ6b); team arms set their own compute and get no cap
                    if cond not in ("pipeline", config.PIPELINE_DBD):
                        ref = read_rows(config.RESULTS_DIR / config.RQ6_REFERENCE_CSV)
                        rep_file = config.RESULTS_DIR / config.RQ6B_REFERENCE_CSV
                        if rep_file.exists():
                            ref = ref + read_rows(rep_file)
                        budget = reference_budget(ref, "haiku", spec["task_id"], spec["tier"], config.BUDGET_FACTOR,
                                                  experiment="rq6")
                elif spec["experiment"] in ("rq1", "rq4", "rq1L", "rq5", "rq6") and (
                        cond in config.SINGLE_VARIANTS or cond in ("hub", config.DAYBYDAY)):
                    factor = config.SINGLE_VARIANTS.get(cond, (config.BUDGET_FACTOR, 0))[0]
                    budget = reference_budget(read_rows(csv_path), spec["model_key"], spec["task_id"],
                                              spec["tier"], factor,
                                              experiment=spec["experiment"] if spec["experiment"] in
                                              ("rq1L", "rq5", "rq6") else "rq1")
                future = pool.submit(execute_run, spec, task, task_index[spec["task_id"]], tool_data[spec["task_id"]],
                                     budget, graphs, args.mock, plans_dir)
                in_flight[future] = spec
            if not in_flight:
                break
            finished, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in finished:
                spec = in_flight.pop(future)
                row = future.result()
                append_row(csv_path, row)
                spent += float(row["cost_usd"] or 0)
                done_count += 1
                status = "OK " if row["status"] == "ok" else "ERR"
                extra = f" | error in final: {row['error_in_final']}" if row["inject_type"] else ""
                print(f"[{status}] {done_count}/{len(specs)} {spec['run_id']} | valid={row['valid_plan']} "
                      f"| tokens={row['tokens_total']} | ${float(row['cost_usd']):.4f} | {row['latency_s']}s"
                      f"{extra} | total ${spent:.3f}" + (f" | {row['error']}" if row["error"] else ""))
    return spent


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mock", action="store_true", help="fake LLM + fake tool data, costs nothing")
    parser.add_argument("--pilot", action="store_true", help="only 6 runs to test the setup")
    parser.add_argument("--models", default=",".join(config.MODELS), help="e.g. llama70b or llama70b,llama8b")
    parser.add_argument("--only", default="", help="e.g. rq1,rq3 (default: all)")
    parser.add_argument("--workers", type=int, default=config.MAX_WORKERS)
    parser.add_argument("--max-spend", type=float, default=config.MAX_SPEND_USD)
    parser.add_argument("--tasks", default=str(config.TASKS_FILE), help="task file (replication: tasks_replication.json)")
    parser.add_argument("--csv-name", default="", help="results file name (default results.csv)")
    parser.add_argument("--conditions", default="", help="only these conditions, e.g. single_dbd,single")
    parser.add_argument("--max-repeat", type=int, default=0, help="only repeats <= N (e.g. 1 for a pilot)")
    args = parser.parse_args()

    if args.mock:
        os.environ["LANGSMITH_TRACING"] = "false"     # don't send fake runs to LangSmith

    from core.graphs import build_hub_graph, build_pipeline_graph

    # ---- load tasks + cached tool data
    tasks = json.loads(Path(args.tasks).read_text(encoding="utf-8"))
    tasks_by_id = {t["id"]: t for t in tasks}
    task_index = {t["id"]: i for i, t in enumerate(tasks)}
    cache_file = config.MOCK_CACHE_FILE if args.mock else config.CACHE_FILE
    if not cache_file.exists():
        flag = " --mock" if args.mock else ""
        sys.exit(f"Tool cache not found: {cache_file}\nRun first:  python experiments/cache_tools.py{flag}")
    cache = json.loads(cache_file.read_text(encoding="utf-8"))
    tool_data = {t["id"]: {"cities": t["cities"], "airports": cache["airports"], "airlines": cache["airlines"],
                           "hotels": {c: cache["hotels"][c] for c in t["cities"]},
                           "weather": {c: cache["weather"][c] for c in t["cities"]}} for t in tasks}

    # ---- output files
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    name = args.csv_name or ("results" + ("_mock" if args.mock else "") + ("_pilot" if args.pilot else "") + ".csv")
    csv_path = config.RESULTS_DIR / name
    plans_dir = config.RESULTS_DIR / ("plans_mock" if args.mock else "plans")
    plans_dir.mkdir(parents=True, exist_ok=True)

    # ---- plan the runs and skip finished ones
    model_keys = [m.strip() for m in args.models.split(",") if m.strip()]
    only = {x.strip() for x in args.only.split(",") if x.strip()} or None
    plan = config.build_run_plan(tasks, model_keys, pilot=args.pilot, only=only)
    if args.conditions:
        keep = {c.strip() for c in args.conditions.split(",") if c.strip()}
        plan = [p for p in plan if p["condition"] in keep]
    if args.max_repeat:
        plan = [p for p in plan if int(p["repeat"]) <= args.max_repeat]
    rows = read_rows(csv_path)
    if rows and list(rows[0].keys()) != CSV_COLUMNS:      # older file: rewrite with the current columns
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    finished_ids = {r["run_id"] for r in rows if r["status"] == "ok"}
    spent = sum(float(r["cost_usd"] or 0) for r in rows)
    todo = [s for s in plan if s["run_id"] not in finished_ids]
    print(f"Planned runs: {len(plan)} | already done: {len(plan) - len(todo)} | to run now: {len(todo)}")
    print(f"Results file: {csv_path} | spent so far: ${spent:.3f} | limit: ${args.max_spend:.2f}")
    if not todo:
        print("Nothing to do. Next: python experiments/analyze.py" + (" --mock" if args.mock else ""))
        return

    graphs = {"pipeline": build_pipeline_graph(), "hub": build_hub_graph()}
    for phase in (1, 2, 3):
        specs = [s for s in todo if s["phase"] == phase]
        if not specs:
            continue
        print(f"\n===== Phase {phase}: {len(specs)} runs =====")
        spent = run_phase(specs, tasks_by_id, task_index, tool_data, graphs, args, csv_path, plans_dir, spent)
        if spent >= args.max_spend:
            break

    rows = read_rows(csv_path)
    ok = sum(1 for r in rows if r["status"] == "ok")
    err = sum(1 for r in rows if r["status"] == "error")
    print(f"\nFinished. ok rows: {ok} | error rows: {err} | total spent: ${spent:.3f}")
    print("If there are errors, run the same command again to retry them.")
    print("Next: python experiments/analyze.py" + (" --mock" if args.mock else "") + (" --pilot" if args.pilot else ""))


if __name__ == "__main__":
    main()
