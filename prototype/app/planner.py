"""Run one TripMate design on one request and return a fully accounted, graded result.

This is the same code path as the experiments (part1_tripmate/experiments/run_experiments.py):
same agents, prompts, budget rule (1.25 x the pipeline's tokens for the single agent and the hub),
verification checkpoints and grader.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass

from . import core_path  # noqa: F401  (puts part1_tripmate on sys.path)

# output_scale: Claude writes longer answers than Llama and hit the per-agent output caps tuned for Llama,
# which cut its team's plans off and made the verification checkpoints fail open (paper, RQ1L / RQ3L).
# The prototype therefore runs Claude with every cap x3, the setting its routing evidence comes from.
MODELS = {
    "haiku": {"id": "anthropic:claude-haiku-5-5", "label": "Claude Haiku 5.5", "key": "ANTHROPIC_API_KEY",
              "output_scale": 3.0},
    "llama70b": {"id": "meta-llama/llama-3.3-70b-instruct", "label": "Llama 3.3 70B", "key": "OPENROUTER_API_KEY",
                 "output_scale": 1.0},
    "llama8b": {"id": "meta-llama/llama-3.1-8b-instruct", "label": "Llama 3.1 8B", "key": "OPENROUTER_API_KEY",
                "output_scale": 1.0},
}
BUDGET_FACTOR = 1.25
TEMPERATURE = 0.3          # same as the experiments (ignored for Claude, which takes none)
DEFAULT_REFERENCE_TOKENS = {"easy": 5000, "medium": 7500, "hard": 10000}

CHECK_LABELS = {
    "days": "Right number of days",
    "cities": "Every city visited",
    "budget": "Total cost within budget",
    "hotel": "Hotels named",
    "hotels_grounded": "Hotels exist in the search results",
}


def mock_mode() -> bool:
    return os.environ.get("TRIPMATE_MOCK") == "1"


def available_models() -> list[dict]:
    out = []
    for key, m in MODELS.items():
        ready = mock_mode() or bool(os.environ.get(m["key"]))
        out.append({"key": key, "label": m["label"], "ready": ready,
                    "needs": None if ready else m["key"]})
    return out


_GRAPHS: dict = {}


def _graph(name: str):
    if name not in _GRAPHS:
        from core.graphs import build_hub_graph, build_pipeline_graph
        _GRAPHS[name] = build_pipeline_graph() if name == "pipeline" else build_hub_graph()
    return _GRAPHS[name]


@dataclass
class Job:
    task: dict              # TripSpec.as_task()
    labels: dict            # rule keyword -> label
    tool_data: dict
    model: str
    design: str
    verify: bool
    reference_tokens: int | None


def check_labels(results: dict, task: dict, labels: dict | None = None) -> list[dict]:
    """[{name, label, passed}] in grader order, with plain-language labels (shared with replay)."""
    labels = labels or {}
    checks = []
    for name, passed in results.items():
        kind, _, word = name.partition(":")
        if kind == "mention" and word in ("vegetarian", "vegan", "halal", "gluten-free"):
            label = f"{word.capitalize()} food mentioned"
        elif kind == "mention":
            label = labels.get(word, f"Mentions '{word}'")
        elif kind == "daily":
            label = f"{word.capitalize()} food on every day"
        elif name == "days_have_content":
            label = "Every day has content"
        else:
            label = CHECK_LABELS.get(name, name)
        checks.append({"name": name, "label": label, "passed": bool(passed)})
    return checks


def run(job: Job) -> dict:
    from core.context import RunContext
    from core.graphs import initial_state, run_pipeline_daybyday, run_single_agent, run_single_daybyday
    from core.llm_client import LLMClient, UsageTracker
    from core.plan_checker import constraint_results, strip_summary
    from core.json_utils import extract_json

    model = MODELS[job.model]
    ref = job.reference_tokens or DEFAULT_REFERENCE_TOKENS[job.task["tier"]]
    budget = None if job.design in ("pipeline", "pipeline_dbd") else int(ref * BUDGET_FACTOR)
    tracker = UsageTracker(budget_tokens=budget)
    llm = LLMClient(model=model["id"], tracker=tracker, mock=mock_mode(), temperature=TEMPERATURE,
                    tags=["prototype", job.design, job.model], max_tokens_scale=model["output_scale"])
    ctx = RunContext(llm=llm, task=job.task, verify=job.verify, inject=None,
                     max_rounds=1 if job.design == "hub" else 0, fail_closed=True)
    started = time.time()
    if job.design == "single":
        out = run_single_agent(ctx, job.task["request"], job.tool_data)
        plan, iterations = out["final_plan"], out["iterations"]
    elif job.design == "single_dbd":
        out = run_single_daybyday(ctx, job.task["request"], job.tool_data, job.task["days"])
        plan, iterations = out["final_plan"], out["iterations"]
    elif job.design == "pipeline_dbd":
        out = run_pipeline_daybyday(ctx, job.task["request"], job.tool_data, job.task["days"])
        plan, iterations = out["final_plan"], out["iterations"]
    else:
        state = _graph(job.design).invoke(initial_state(job.task["request"], job.tool_data),
                                          config={"configurable": {"ctx": ctx}, "recursion_limit": 80})
        plan, iterations = state.get("final_plan", ""), state.get("round", 0)
    if job.verify and job.design in ("single", "single_dbd"):
        # A single agent has no hand-offs to check, so the prototype runs the final-plan checkpoint
        # (zero tokens, flags ungrounded hotels and weather). The experiments did not, so the paper's
        # single-agent numbers are unaffected.
        from core.verifier import check_final
        check_final(plan, ctx, job.tool_data, "")
    latency = time.time() - started

    # Live plans use the strict checks (a day ends at the next section heading and must have content):
    # the validity audit in the paper (Sec. 4.6) shows the lenient day boundary can miss a missing rule.
    results = constraint_results(plan, job.task, job.tool_data, strict=True)
    checks = check_labels(results, job.task, job.labels)
    return {
        "design": job.design,
        "model": job.model,
        "model_label": model["label"],
        "plan_markdown": strip_summary(plan),
        "summary": extract_json(plan) or {},
        "valid": all(c["passed"] for c in checks),
        "checks": checks,
        "compute": {
            "tokens_in": tracker.tokens_in, "tokens_out": tracker.tokens_out, "tokens_total": tracker.tokens_total,
            "llm_calls": tracker.llm_calls, "cost_usd": round(tracker.cost, 6), "latency_s": round(latency, 1),
            "budget_tokens": budget, "budget_hit": bool(tracker.budget_hit), "per_agent": tracker.per_agent(),
            "truncated_calls": tracker.truncated_calls,
            "iterations": iterations,
        },
        "verification": [{"step": r["step"], "issues": r["issues"], "fixed": r["fixed"]}
                         for r in ctx.verification_log],
        "routing": ctx.routing_log,
    }
