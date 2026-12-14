# Architecture

Two products share one core:

1. **The parity harness**: a controlled experiment that compares four LangGraph agent topologies
   on TravelPlanner. Model, tools, token cap, output schema and scorer are identical; only the
   coordination topology changes.
2. **The planning API**: a service that answers real trip requests with the cheapest topology
   that the experiment showed is good enough, and checks every plan against the official
   constraints before returning it.

```
                 ┌───────────── research path ─────────────┐   ┌──────────── product path ─────────────┐
 configs/*.yaml ─▶ Runner (thread pool, resumable JSONL,     │   │ POST /v1/plans ─▶ Request parser       │
                 │ spend cap, balanced task order)           │   │ (Claude, low effort, validated against │
                 │        │                                  │   │  the sandbox's cities and states)      │
                 │        ▼                                  │   │        │                               │
                 │   Condition under test (LangGraph) ◀──────┼───┼── Router (policy.json from results)    │
                 │   single · sequential · supervisor ·      │   │        │                               │
                 │   supervisor_verify                       │   │        ▼                               │
                 │        │ every LLM call      │ every tool  │   │   same agents, same gateways           │
                 │        ▼                     ▼ call        │   │        │                               │
                 │   LLM gateway            Tool gateway      │   │        ▼                               │
                 │   exact prompt count,    6 tools, role     │   │   Evaluator process (persistent)       │
                 │   clamp max_tokens,      allowlists,       │   │   official commonsense + hard checks   │
                 │   ledger, cost, spend    ≤ 20 rows         │   │        │                               │
                 │        │                     │             │   │        ▼                               │
                 │   Claude adapter         DuckDB sandbox    │   │   Job store ─▶ GET /v1/plans/{id}      │
                 │   (thinking round trip,  (official data,   │   └────────────────────────────────────────┘
                 │    effort, caching)       scorer's filters)│
                 │        ▼                                  │
                 │   runs/*.jsonl ─▶ score (official checks) ─▶ analysis (pre-registered stats, figures)
                 └───────────────────────────────────────────┘
```

## Core components

| Module | Responsibility | Key decisions |
|---|---|---|
| `parity/sandbox.py` | Closed-world travel database in DuckDB | Same `dropna` and cost formulas as the official evaluator, so a plan built from tool output can pass. |
| `parity/tools.py` | Six tools, per-role allowlists | Identical formatting and truncation (≤ 20 rows, cheapest first) for every condition. |
| `parity/agents/` | One shared ReAct loop, drafting, review, finalisation; four graphs | Only the wiring differs between conditions (fairness contract). |
| `parity/llm.py` | `LLMGateway`: the only path to a model | Exact prompt count before each call; `max_tokens` clamped to the remaining budget, so no call can push an episode past its cap; usage, reasoning tokens, cache tokens and dollars recorded per call. |
| `parity/providers/anthropic.py` | Native Claude adapter | Thinking blocks replayed unchanged on tool turns; no sampling parameters (Claude 5.5 rejects them); `output_config.effort` fixed; automatic prompt caching; per-process in-flight cap and jittered backoff for org-wide concurrency limits. |
| `parity/budget.py` | Token ledger, calibrator, spend guard | The cap counts prompt + completion (incl. thinking) of every call. The calibrator is a fallback for providers without a token-counting endpoint. |
| `parity/runner.py` | Experiment execution | Task-major, cell-balanced order: a run stopped by the spend cap still leaves complete, stratified, paired blocks. Append-only JSONL keyed by a deterministic episode id; errored episodes re-run on resume. Manifest with versions and calibration. |
| `parity/evaluation.py`, `eval_worker.py` | Official TravelPlanner checks (vendored at `98f73a4`) | Isolated process (the upstream code changes directory and loads ~2 GB). Batch mode for research, persistent `--serve` mode for the API. |
| `parity/analysis.py`, `stats.py` | Pre-registered statistics and figures | One primary endpoint, Holm over 3 planned contrasts, Cochran's Q, exact McNemar, BCa CIs, GEE, MDE. |
| `parity/service/` | Planning API | Parser, policy, engine, job store, metrics, FastAPI app, demo page. |

## Compute-parity contract

* **What counts:** every prompt and completion token of every call, including supervisor routing,
  verification, plan repair, finalisation and hidden thinking. Cache reads count as prompt tokens
  (caching lowers dollars, not compute).
* **How it is enforced:** before a call the gateway counts the prompt exactly (Claude's free
  counting endpoint; a calibrated estimate otherwise) and sets
  `max_tokens = min(requested, cap − reserve − used − prompt)`. A call that cannot get its minimum
  output is refused and the episode moves to finalisation, which may use the reserve.
* **What is held constant:** model, effort, thinking mode, tool set and output format, rule card,
  plan schema, refinement rounds (3), tool-step headroom (24 = 4 × 6), cap and reserve.

## Planning API request flow

1. `POST /v1/plans` is authenticated (`X-API-Key` or bearer token, constant-time comparison),
   rate-limited per key (token bucket), size-limited (32 KB body, 2,000-character query) and
   admitted only if the daily spend cap and the job queue allow it. It returns `202` with a job id.
2. A worker parses the request into the evaluator's structured fields with one low-effort Claude
   call (validated: origin must be a sandbox city, destination a city or state, consecutive dates
   matching the trip length), or uses the `structured` fields sent by the client.
3. The router maps (difficulty tier, trip length) to a topology using `results/policy.json`: the
   cheapest topology within 2 points of the best measured constraint satisfaction in that cell.
4. The engine runs that topology under the token cap with the same gateways as the experiment,
   then the persistent evaluator checks the plan. The job stores the plan, per-constraint results,
   tokens, dollars and latency. Callers can only read their own jobs.

## Failure handling

| Failure | Behaviour |
|---|---|
| 429 rate/concurrency limits, 5xx, timeouts | Jittered exponential backoff honouring `retry-after` (10 attempts); in-flight calls capped per process. |
| Episode exception | Recorded with the error; excluded from analysis; re-run on resume. |
| Budget exhausted | Episode finalises from the reserve; the newest valid snapshot otherwise. |
| Invalid plan JSON | One budgeted repair attempt, then the next snapshot or finalisation. |
| Evaluator crash or hang | Worker restarted once per request; timeouts on start-up (300 s) and requests (120 s). |
| Spend cap reached | Runner stops starting episodes (in-flight ones finish); API returns 429. |
| Unsupported destination | 422 with a plain-language reason (the data covers US travel in 2022). |

## Scaling notes

* One episode is CPU-light; throughput is bounded by provider concurrency, not by this process.
  `PARITY_MAX_INFLIGHT` caps in-flight calls per process; org-wide limits apply across processes.
* The API keeps jobs in memory (bounded queue, TTL). Horizontal scaling needs a shared job store
  (Redis/Postgres) and a shared spend counter; the interfaces (`JobStore`, `SpendGuard`) are the seams.
* The evaluator holds ~2 GB of tables; give the container ≥ 6 GB of memory.
