"""Episode runner: thread pool, shared rate limiter, append-only JSONL, resumable by episode_id."""

from __future__ import annotations

import json
import platform
import threading
import time
import traceback
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from . import __version__
from .agents import EpisodeContext, Settings, build_graph
from .budget import Calibrator, RateLimiter, SpendGuard, TokenLedger
from .config import EpisodeSpec, ExperimentConfig
from .data import Task, interleave_cells, load_tasks, select_tasks
from .faults import FaultInjector, FaultSpec
from .llm import LLMGateway, build_chat_model
from .sandbox import Sandbox
from .tools import ToolGateway

ModelFactory = Callable[[EpisodeSpec, Task], object]


def default_model_factory(cfg: ExperimentConfig) -> ModelFactory:
    cache: dict[str, object] = {}
    lock = threading.Lock()

    def make(spec: EpisodeSpec, task: Task):
        with lock:
            if spec.model not in cache:
                temperature, kwargs = cfg.kwargs_for(spec.model)
                cache[spec.model] = build_chat_model(spec.model, temperature=temperature, model_kwargs=kwargs)
            return cache[spec.model]

    return make


def run_episode(
    spec: EpisodeSpec,
    task: Task,
    cfg: ExperimentConfig,
    sandbox: Sandbox,
    make_model: ModelFactory,
    limiter: RateLimiter | None,
    calibrator: Calibrator | None = None,
    spend: SpendGuard | None = None,
) -> dict:
    ledger = TokenLedger(cap=spec.budget.cap, reserve=spec.budget.reserve)
    trace: list = []
    llm = LLMGateway(
        make_model(spec, task), ledger, limiter, trace, model_name=spec.model, calibrator=calibrator, spend=spend
    )
    faults = FaultInjector(FaultSpec(spec.fault_mode, spec.fault_target), task, sandbox, seed=spec.seed)
    tools = ToolGateway(sandbox, faults, default_limit=cfg.tool_limit)
    settings = Settings(
        refine_rounds=spec.refine_rounds,
        specialist_steps=cfg.specialist_steps,
        single_steps=cfg.single_steps,
        review_steps=cfg.review_steps,
        verify_steps=cfg.verify_steps,
        step_max_out=cfg.step_max_out,
        plan_max_out=cfg.plan_max_out,
        plan_min_out=cfg.plan_min_out,
        route_max_out=cfg.route_max_out,
        verify=spec.verify,
    )
    ctx = EpisodeContext(
        task=task, llm=llm, tools=tools, ledger=ledger, settings=settings, faults=faults, condition=spec.condition
    )
    error = None
    t0 = time.time()
    try:
        graph = build_graph(spec.condition, ctx)
        graph.invoke(
            {},
            config={
                "recursion_limit": 200,
                "run_name": f"{spec.condition}-q{task.idx}",
                "tags": [spec.experiment, spec.condition, spec.model, task.level],
                "metadata": {
                    "episode_id": spec.episode_id,
                    "task_idx": task.idx,
                    "budget_cap": spec.budget.cap,
                    "fault": spec.fault_mode,
                },
            },
        )
    except Exception as e:  # noqa: BLE001 - one failed episode is recorded and must not stop the sweep
        error = f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=4)}"
        if ctx.final_plan is None and ctx.snapshots:
            ctx.final_plan = ctx.snapshots[-1]["plan"]
    return {
        "episode_id": spec.episode_id,
        "spec": asdict(spec),
        "task": {
            "idx": task.idx,
            "level": task.level,
            "days": task.days,
            "n_hard": task.n_hard_constraints,
            "people": task.people_number,
            "budget": task.budget,
        },
        "plan": ctx.final_plan,
        "snapshots": ctx.snapshots,
        "stop_reason": ctx.stop_reason,
        "ledger": ledger.summary(),
        "tool_calls": dict(tools.calls),
        "llm_calls": trace,
        "events": ctx.events,
        "fault": faults.record(ctx.final_plan),
        "error": error,
        "seconds": round(time.time() - t0, 2),
        "finished_at": datetime.now(UTC).isoformat(),
        "harness_version": __version__,
        "python": platform.python_version(),
    }


def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids = set()
    for line in path.read_text().splitlines():
        try:
            rec = json.loads(line)
            if not rec.get("error"):
                ids.add(rec["episode_id"])
        except json.JSONDecodeError:
            continue
    return ids


def spent_usd(path: Path) -> float:
    """Dollars already spent by the episodes recorded in a run file (errored ones included)."""
    if not path.exists():
        return 0.0
    total = 0.0
    for line in path.read_text().splitlines():
        try:
            total += float(json.loads(line).get("ledger", {}).get("cost_usd", 0.0) or 0.0)
        except (json.JSONDecodeError, ValueError, TypeError):
            continue
    return total


def write_manifest(cfg: ExperimentConfig, out: Path, info: dict) -> Path:
    import importlib.metadata as md

    versions = {}
    for pkg in ("langgraph", "langchain-core", "anthropic", "duckdb", "pandas", "scipy", "statsmodels"):
        try:
            versions[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            versions[pkg] = None
    man = {
        "experiment": cfg.name,
        "config": asdict(cfg),
        "harness_version": __version__,
        "python": platform.python_version(),
        "packages": versions,
        **info,
    }
    path = out.with_suffix(".manifest.json")
    path.write_text(json.dumps(man, indent=1, default=str))
    return path


def preflight(cfg: ExperimentConfig, make_model: ModelFactory | None) -> None:
    """One minimal real call per model before a sweep: fails fast on a bad key, no credit or a wrong model id."""
    if make_model is not None:  # scripted or injected models need no check
        return
    from langchain_core.messages import HumanMessage

    for model in cfg.models:
        temperature, kwargs = cfg.kwargs_for(model)
        m = build_chat_model(model, temperature=temperature, model_kwargs=kwargs)
        try:
            m.invoke([HumanMessage(content="Reply with OK.")], max_tokens=16)
        except Exception as e:
            raise RuntimeError(f"preflight failed for {model}: {type(e).__name__}: {str(e)[:300]}") from e


def run_experiment(
    cfg: ExperimentConfig,
    make_model: ModelFactory | None = None,
    limit: int | None = None,
    sandbox: Sandbox | None = None,
    progress: bool = True,
) -> Path:
    tasks = select_tasks(
        load_tasks(cfg.split, cfg.data_dir), cfg.levels, cfg.days, cfg.per_cell, cfg.sample_seed, cfg.task_indices
    )
    tasks = interleave_cells(tasks, cfg.sample_seed)
    by_idx = {t.idx: t for t in tasks}
    specs = cfg.episodes([t.idx for t in tasks])
    out = cfg.output_path
    out.parent.mkdir(parents=True, exist_ok=True)
    finished = done_ids(out)
    todo = [s for s in specs if s.episode_id not in finished]
    if limit:
        todo = todo[:limit]
    sandbox = sandbox or Sandbox(cfg.data_dir)
    if todo:
        preflight(cfg, make_model)
    make_model = make_model or default_model_factory(cfg)
    limiter = RateLimiter(cfg.rpm, cfg.tpm) if (cfg.rpm or cfg.tpm) else None
    calibrator = Calibrator()
    spend = SpendGuard(cfg.max_spend_usd, already_spent=spent_usd(out))
    lock = threading.Lock()
    started = datetime.now(UTC).isoformat()
    if progress:
        cap = f", spend cap ${cfg.max_spend_usd:.2f} (spent ${spend.spent:.2f})" if cfg.max_spend_usd else ""
        print(
            f"[{cfg.name}] {len(specs)} episodes, {len(finished)} done, running {len(todo)} -> {out}{cap}", flush=True
        )
    t0 = time.time()
    skipped = 0
    breaker = {"consecutive_errors": 0, "open": False, "last_error": ""}

    def guarded(s: EpisodeSpec):
        if spend.exhausted or breaker["open"]:
            return None
        return run_episode(s, by_idx[s.task_idx], cfg, sandbox, make_model, limiter, calibrator, spend)

    with ThreadPoolExecutor(max_workers=max(1, cfg.concurrency)) as pool, open(out, "a") as f:
        futures = {pool.submit(guarded, s): s for s in todo}
        for i, fut in enumerate(as_completed(futures), start=1):
            rec = fut.result()
            if rec is None:
                skipped += 1
                continue
            with lock:
                f.write(json.dumps(rec, default=str) + "\n")
                f.flush()
                # circuit breaker: a run of failures (no credit, bad key, a harness bug) stops new episodes
                if rec["error"]:
                    breaker["consecutive_errors"] += 1
                    breaker["last_error"] = rec["error"].split("\n")[0][:300]
                    if breaker["consecutive_errors"] >= cfg.max_consecutive_errors and not breaker["open"]:
                        breaker["open"] = True
                        print(
                            f"  circuit breaker: {cfg.max_consecutive_errors} failed episodes in a row; "
                            f"not starting more. Last error: {breaker['last_error']}",
                            flush=True,
                        )
                else:
                    breaker["consecutive_errors"] = 0
            if progress and (i % 10 == 0 or i == len(todo)):
                print(f"  {i}/{len(todo)} episodes, {time.time() - t0:.0f}s, ${spend.spent:.2f}", flush=True)
    if progress and skipped:
        why = "circuit breaker open" if breaker["open"] else "spend cap reached"
        print(f"  {why}: {skipped} episodes not started (fix the cause, then re-run to resume)", flush=True)
    write_manifest(
        cfg,
        out,
        {
            "started_at": started,
            "finished_at": datetime.now(UTC).isoformat(),
            "episodes_planned": len(specs),
            "episodes_run": len(todo) - skipped,
            "skipped_not_started": skipped,
            "circuit_breaker": breaker,
            "spent_usd_total": round(spend.spent, 4),
            "prompt_estimate_calibration": calibrator.snapshot(),
        },
    )
    return out
