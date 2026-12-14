"""
experiments/config.py
=====================
All experiment settings in one place. Change numbers here, not in the code.

RUN MATRIX OF THE ORIGINAL LLAMA STUDY (300 runs; --models llama70b,llama8b --only rq1,rq2,rq3)
------------------------------------------------------------------------------------------
Model llama70b (meta-llama/llama-3.3-70b-instruct):
  RQ1  15 tasks x 3 conditions (pipeline, single, hub) x 2 repeats   =  90
  RQ2   5 hard tasks x hub with 1/2/3 review rounds x 2 repeats      =  30
  RQ3  15 tasks x pipeline x verification off/on x 2 repeats         =  60
Model llama8b (meta-llama/llama-3.1-8b-instruct):
  RQ1  15 tasks x 3 conditions x 2 repeats (repeat 2 added Dec 14)   =  90
  RQ3  15 tasks x pipeline x verification off/on x 1 repeat          =  30
                                                             TOTAL   = 300
The later experiments (RQ1L, RQ3L, RQ3v2, RQ4-RQ11, Claude models) are defined further down and in
docs/bridge_preregistration.md.

PHASES (the runner does them in this order)
-------------------------------------------
  Phase 1: all PIPELINE runs (RQ1 + RQ3). Their token use sets the budget.
  Phase 2: SINGLE and HUB runs for RQ1, each capped at
           BUDGET_FACTOR x (pipeline's average tokens on the same task + model).
           -> this is the "equal compute" rule.
  Phase 3: RQ2 rounds sweep (hub with 1, 2, 3 review rounds, no token cap,
           because RQ2 measures how cost grows with rounds).
"""
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
TASKS_FILE = EXP_DIR / "tasks.json"
CACHE_DIR = EXP_DIR / "cache"
CACHE_FILE = CACHE_DIR / "tool_cache.json"            # real tool data (from cache_tools.py)
MOCK_CACHE_FILE = CACHE_DIR / "tool_cache_mock.json"  # fake tool data for --mock
RESULTS_DIR = EXP_DIR / "results"

# ---- models (same OpenRouter key for both) ------
MODELS = {
    "llama70b": "meta-llama/llama-3.3-70b-instruct",
    "llama8b": "meta-llama/llama-3.1-8b-instruct",
    "haiku": "anthropic:claude-haiku-5-5",     # bridging experiment: same designs, stronger model
    "sonnet": "anthropic:claude-sonnet-5-5",   # RQ7 capability check only (Amendment 6)
}

# ---- run settings -----
TEMPERATURE = 0.3          # low but not zero, so repeats differ a little
MAX_WORKERS = 5            # runs in parallel (OpenRouter paid models have no hard rate limit)
MAX_SPEND_USD = 6.00       # the runner stops starting new runs once this is spent
BUDGET_FACTOR = 1.25       # equal-compute cap = 1.25 x pipeline's average tokens
DEFAULT_BUDGET = 30000     # used only if no pipeline reference exists yet
HUB_ROUNDS_RQ1 = 1         # hub in RQ1 may review the plan once
HUB_ROUNDS_SWEEP = [1, 2, 3]

# How many repeats per model and experiment
REPEATS = {
    "llama70b": {"rq1": 2, "rq2": 2, "rq3": 2, "rq3v2": 2, "rq4": 2, "rq5": 2},
    "llama8b": {"rq1": 2, "rq2": 0, "rq3": 1, "rq3v2": 1, "rq4": 2, "rq5": 2},   # rq1 rep 2 added Dec 14
    "haiku": {"rq1": 2, "rq2": 0, "rq3": 1, "rq3v2": 0, "rq4": 2, "rq1L": 2, "rq5": 2, "rq3L": 1, "rq6": 3,
              "rq8": 3, "rq9": 3, "rq11": 3},
    "sonnet": {"rq1": 0, "rq2": 0, "rq3": 0, "rq7": 1, "rq10": 1},
}

# Post-hoc sensitivity (added Dec 14 after the Haiku RQ1 runs, NOT pre-registered): Claude Haiku
# writes longer answers than Llama and hit the per-agent output caps (tokens_out = sum of caps on
# hard trips). "rq1L" re-runs the equal-compute designs with every output cap scaled x3.
OUTPUT_SCALE = {"rq1L": 3.0, "rq5": 3.0, "rq3L": 3.0, "rq6": 3.0, "rq7": 3.0, "rq8": 3.0, "rq9": 3.0, "rq10": 3.0, "rq11": 3.0}   # rq5: caps x3 for every model so no design is truncated
RQ1L_CONDITIONS = ["pipeline", "single", "hub", "single_dbd"]

# RQ5 replication (added Dec 14 before any run): 12 NEW trips (experiments/tasks_replication.json,
# ids "R-..."), the three designs that decide the mechanism question, 2 repeats, all three models.
REPLICATION_TASKS_FILE = EXP_DIR / "tasks_replication.json"
RQ5_CONDITIONS = ["pipeline", "single", "single_dbd"]

# ---- bridging experiment (RQ4, added Dec 14 2026; plan fixed before any run, see
#      docs/bridge_preregistration.md). Only the single agent changes; the team designs,
#      prompts, tool data and models stay exactly as in RQ1.
# condition -> (budget factor x pipeline tokens, max LLM calls for draft + revisions)
SINGLE_VARIANTS = {
    "single": (BUDGET_FACTOR, 4),     # RQ1 baseline: 1 draft + up to 3 revisions within 1.25x
    "single_2.5x": (2.5, 6),          # revision headroom: about 3 revisions
    "single_5x": (5.0, 6),            # revision headroom: up to 5 revisions
    "single_emph": (BUDGET_FACTOR, 4),     # RQ6 control: RQ1 single + the day-by-day "EVERY day" sentence
    "single_restate": (BUDGET_FACTOR, 4),  # RQ6 control: RQ1 single + restate the rules under each day
    "single_lastday": (BUDGET_FACTOR, 4),  # RQ11 control: RQ1 single + "the last day needs a meal too"
}
DAYBYDAY = "single_dbd"               # one generalist agent writing its own plan a few days per call

# ---- RQ6 factorial (added Dec 14 2026 before any run; docs/bridge_preregistration.md, Amendment 4):
# roles (generalist vs specialist team) x output decomposition (one call vs a few days per call) on
# 12 NEW long trips (10-14 days, experiments/tasks_long.json, ids "L.."), Claude Haiku, caps x3, plus two
# one-call controls that receive the day-by-day wording ("single_emph") or restate the daily rules
# under every day heading ("single_restate").
LONG_TASKS_FILE = EXP_DIR / "tasks_long.json"
PIPELINE_DBD = "pipeline_dbd"
RQ6_CONDITIONS = ["pipeline", PIPELINE_DBD, "single", DAYBYDAY, "single_emph", "single_restate"]

# ---- Amendment 6 (Dec 14 2026, before any run): RQ6b = the RQ6 arms on 12 more long trips
# (tasks_long_rep.json, L13-L24); RQ8 = chunk-size dissection on L01-L12 (days per call: 1, 5, 7, all;
# 0 means all days in one call); RQ7 = Claude Sonnet 5.5 capability check on L01-L12.
LONG_REP_TASKS_FILE = EXP_DIR / "tasks_long_rep.json"
CHUNK_ARMS = {"single_k1": 1, "single_k5": 5, "single_k7": 7, "single_kall": 0}
RQ7_CONDITIONS = ["single", DAYBYDAY]
RQ10_CONDITIONS = ["pipeline", "pipeline_dbd", "single", "single_dbd", "single_kall"]   # Sonnet factorial (Amendment 8)
RQ11_ARM = "single_lastday"                # Amendment 8: one call + the departure-day sentence
RQ6B_REFERENCE_CSV = "results_rq6b.csv"    # Haiku pipeline tokens on the 12 new long trips
CONV_ARM = "single_conv"                   # RQ9 (Amendment 7): day by day in one conversation, no context reset
RQ6_REFERENCE_CSV = "results_rq6.csv"      # RQ7/RQ8 token budgets: 1.25x the Haiku RQ6 pipeline on the same trip
RQ4_CONDITIONS = {
    "llama70b": ["single_2.5x", "single_5x", DAYBYDAY],
    "llama8b": ["single_2.5x", "single_5x", DAYBYDAY],
    "haiku": ["single_5x", DAYBYDAY],
}

# Pilot = a small free-of-surprises test run before the full experiment
PILOT_TASKS = ["E01", "H01"]


def make_run_id(spec: dict) -> str:
    return (f"{spec['experiment']}|{spec['model_key']}|{spec['task_id']}|{spec['condition']}"
            f"|r{spec['max_rounds']}|v{int(spec['verify'])}|i{int(spec['inject'])}|rep{spec['repeat']}")


def build_run_plan(tasks: list, model_keys: list, pilot: bool = False, only: set | None = None) -> list:
    """Return the full list of runs. Each run is a dict ("spec")."""
    runs = []

    def add(phase, experiment, model_key, task, condition, repeat, verify=False, inject=False, max_rounds=0):
        spec = {"phase": phase, "experiment": experiment, "model_key": model_key,
                "task_id": task["id"], "tier": task["tier"], "condition": condition,
                "repeat": repeat, "verify": verify, "inject": inject, "max_rounds": max_rounds}
        spec["run_id"] = make_run_id(spec)
        runs.append(spec)

    if pilot:
        # 6 runs: 2 tasks x 3 conditions, 70B model, RQ1 only
        for task in [t for t in tasks if t["id"] in PILOT_TASKS]:
            add(1, "rq1", "llama70b", task, "pipeline", 1)
            add(2, "rq1", "llama70b", task, "single", 1)
            add(2, "rq1", "llama70b", task, "hub", 1, max_rounds=HUB_ROUNDS_RQ1)
        return runs

    for model_key in model_keys:
        reps = REPEATS[model_key]
        for task in tasks:
            if task["id"].startswith("L"):           # long trips: RQ6 factorial, RQ7, RQ8 only
                for rep in range(1, reps.get("rq6", 0) + 1):
                    for cond in RQ6_CONDITIONS:
                        add(1 if cond == "pipeline" else 2, "rq6", model_key, task, cond, rep)
                for rep in range(1, reps.get("rq8", 0) + 1):
                    for cond in CHUNK_ARMS:
                        add(2, "rq8", model_key, task, cond, rep)
                for rep in range(1, reps.get("rq7", 0) + 1):
                    for cond in RQ7_CONDITIONS:
                        add(2, "rq7", model_key, task, cond, rep)
                for rep in range(1, reps.get("rq9", 0) + 1):
                    add(2, "rq9", model_key, task, CONV_ARM, rep)
                for rep in range(1, reps.get("rq10", 0) + 1):
                    for cond in RQ10_CONDITIONS:
                        add(1 if cond == "pipeline" else 2, "rq10", model_key, task, cond, rep)
                for rep in range(1, reps.get("rq11", 0) + 1):
                    add(2, "rq11", model_key, task, RQ11_ARM, rep)
                continue
            if task["id"].startswith("R-"):          # replication trips: RQ5 only
                for rep in range(1, reps.get("rq5", 0) + 1):
                    for cond in RQ5_CONDITIONS:
                        add(1 if cond == "pipeline" else 2, "rq5", model_key, task, cond, rep)
                continue
            for rep in range(1, reps["rq1"] + 1):
                add(1, "rq1", model_key, task, "pipeline", rep)
                add(2, "rq1", model_key, task, "single", rep)
                add(2, "rq1", model_key, task, "hub", rep, max_rounds=HUB_ROUNDS_RQ1)
            for rep in range(1, reps["rq3"] + 1):
                add(1, "rq3", model_key, task, "pipeline", rep, verify=False, inject=True)
                add(1, "rq3", model_key, task, "pipeline", rep, verify=True, inject=True)
            # RQ3L (exploratory, Dec 14): Haiku RQ3 with caps x3, to test whether the two leaks with
            # checkpoints on came from truncated specialist output that a checkpoint cannot parse
            for rep in range(1, reps.get("rq3L", 0) + 1):
                add(1, "rq3L", model_key, task, "pipeline", rep, verify=False, inject=True)
                add(1, "rq3L", model_key, task, "pipeline", rep, verify=True, inject=True)
            # RQ3 re-run with the fixed hotel checkpoint (verification on only)
            for rep in range(1, reps.get("rq3v2", 0) + 1):
                add(1, "rq3v2", model_key, task, "pipeline", rep, verify=True, inject=True)
            # RQ1L: output caps x3 (sensitivity), same budget rule against its own pipeline runs
            for rep in range(1, reps.get("rq1L", 0) + 1):
                for cond in RQ1L_CONDITIONS:
                    add(1 if cond == "pipeline" else 2, "rq1L", model_key, task, cond, rep,
                        max_rounds=HUB_ROUNDS_RQ1 if cond == "hub" else 0)
            # RQ4 bridging arms
            for rep in range(1, reps.get("rq4", 0) + 1):
                for cond in RQ4_CONDITIONS.get(model_key, []):
                    add(2, "rq4", model_key, task, cond, rep)
            if task["tier"] == "hard":
                for rep in range(1, reps["rq2"] + 1):
                    for rounds in HUB_ROUNDS_SWEEP:
                        add(3, "rq2", model_key, task, "hub", rep, max_rounds=rounds)

    if only:
        runs = [r for r in runs if r["experiment"] in only]
    return runs
