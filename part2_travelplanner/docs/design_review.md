# Design review: a skeptical CTO / principal-engineer pass

**Inputs reviewed:** project proposal (Nov 13), Prof. Rad's feedback (Nov 23), the reference code
(`TripMate-AI-Using-MCP`, a public LangGraph tutorial app), and the course poster/video brief.

**Verdict.** The research question is sound and timely. Recent work reports that, at equal
reasoning-token budgets, single agents match or beat multi-agent systems on multi-hop QA
(Tran & Kiela, arXiv:2604.02460, 2026). An audit of 9 published multi-agent studies finds that
53 of 123 paired contrasts that beat a greedy single pass become nonpositive against a sampled
baseline (PACE, arXiv:2611.17610), and a 260-configuration study finds multi-agent effects from
+80.8% to −70.0% depending on the task, with the worst results on sequential planning (Kim et
al., arXiv:2512.08296). Meanwhile multi-agent gains reported on TravelPlanner (7.5% → 25% final
pass, Ou et al., arXiv:2508.12981) report no token budgets. **But the planned
instrument could not have answered the question:** the reference system has no supervisor,
no structured output, no reliable token accounting, and live APIs that make runs
unreproducible and budgets unscorable. We rebuilt the instrument as a *compute-parity harness*:
one model, one tool set, one token cap, one output schema, one scorer. Only the coordination
topology changes.

Severity: **C** = would invalidate results, **H** = would bias or weaken them, **M** = engineering risk.

## A. Experimental validity and unclear assumptions

| ID | Finding | Sev | Decision (where) |
|---|---|---|---|
| A1 | The proposal assumes an existing **supervisor**; the reference graph is a fixed chain `flight → hotel → weather → itinerary → final` (`backend.py`). | C | Supervisor hub built from the *same* specialist nodes; the reference chain becomes the **Sequential** condition (`agents/supervisor.py`, `agents/sequential.py`). |
| A2 | Single-agent baseline limited to one pass (Prof. Rad). | C | **Single + self-refine**: gather → draft → review/revise with tool access, up to 3 rounds or the shared cap. Tool-step headroom equalised (24 = 4 specialists × 6) (`agents/single.py`). |
| A3 | "Equal compute" undefined. | C | Cap on **prompt + completion tokens across every LLM call** (routing, verification, repair included), from provider `usage_metadata`, checked *before* each call; fixed finalisation reserve; actual spend reported (`budget.py`, `llm.py`). 0 overruns in 828 scripted dry-run episodes (422 of them hit the cap). |
| A4 | H2 says cost "keeps rising" with rounds, which contradicts a binding cap. | H | Snapshot the plan after every round → **anytime quality-vs-budget curves**, validated against separate-cap runs (see I5) (`analysis.quality_vs_budget`, `analysis.anytime_check_table`). |
| A5 | Dataset size/structure unspecified (Prof. Rad). | H | **TravelPlanner validation split: 180 queries = 3 tiers × 3 durations × 20**; official scorer (8 commonsense + 5 hard constraints = 1,440 + 420 checks) (`docs/methodology.md`). |
| A6 | Free-text agent outputs cannot be scored automatically. | H | Typed final plan (TravelPlanner day format, Pydantic) + one repair attempt, counted in the budget (`schema.py`). |
| A7 | **Floor effect**: GPT-4-Turbo reached 0.6% final pass in tool-use mode (Xie et al., 2024). Final pass alone may sit near 0 and hide differences. | H | Primary endpoint = per-query **constraint-satisfaction rate** (paired across conditions); final pass rate reported as the strict headline. All conditions get the same explicit rule card (documented deviation from the benchmark protocol). |
| A8 | Scorer leakage would turn "verification" into an oracle. | H | Agents never call the scorer. LLM self-review only; the deterministic grounding guardrail exists only as a labelled ablation arm. |
| A9 | Error-injection protocol vague. | H | **Canary entity**: an attractive, non-existent stay/restaurant/attraction injected once into one specialist's findings; propagation = canary appears in the final plan (exact, automatic). Single-agent analogue: same canary in one tool result (`faults.py`). |
| A10 | Specialists not aligned with scorable work (weather has no constraint; flight "prices" are LLM estimates). | H | Four specialists re-scoped to the sandbox tool families (**transport, stay, dining, sights**), each owning specific constraints. |

## B. Defects in the reference code (evidence)

| ID | Finding | Decision |
|---|---|---|
| B1 | `llm_calls` is wrong: `hotel_agent` increments it without calling an LLM; `extract_destination`'s LLM call is never counted. | Every call goes through `LLMGateway.call`; tokens come from the provider. |
| B2 | Flight agent sends generic `list_airports`/`list_airlines` output (truncated to 3,000 chars) and asks the LLM for an "estimated airfare range"; AviationStack has no fares. | Sandbox flights with real prices, dates and numbers. |
| B3 | `asyncio.run` inside sync nodes + `nest_asyncio`; `client.get_tools()` re-opened on every aviation call. | In-process DuckDB tools; MCP stays only at the live-demo boundary. |
| B4 | Hard-coded Windows paths (`C:\Anaconda3\...`, `D:\Bappy\...`) in the MCP config. | Not used; portable paths. |
| B5 | Final agent re-sends every raw output, which inflates hand-off tokens and would handicap the multi-agent arms unfairly. | Compact `FINDINGS` contract (≤ 14 lines per specialist). |

## C. Unnecessary complexity (removed)

| Removed | Why |
|---|---|
| PostgresSaver on a remote DB | Episodes are single-shot; checkpoints add latency and a failure point. Append-only JSONL, resumable by episode id. |
| Postgres *and* MongoDB in the plan | Neither is needed for experiments; DuckDB/pandas for analysis. |
| FastAPI web UI in the experiment path | Out of scope (also per proposal). |
| Vector DB / RAG, Kafka, Kubernetes, microservices | Closed-world structured data is queried exactly; single-machine batch workload. |
| LLM destination extraction | Tools take explicit arguments from the agent. |

## D. Missing integrations (added)

Provider usage → token ledger · LangSmith tags (episode, condition, model, cap) · official
evaluator (vendored, constraint logic unmodified, subprocess-isolated) · shared RPM/TPM rate
limiter + provider retries · LangWatch Scenario smoke tests (simulated user + LLM judge,
secondary to the deterministic scorer) · pre-registered statistics: Wilcoxon + permutation +
BCa bootstrap, Cochran's Q, exact McNemar with Holm, GEE, power/MDE (`stats.py`), figures.

## E. Scalability

| Bottleneck | Mitigation |
|---|---|
| API rate limits (2,439 episodes; model A ≤ 80.8 M tokens at the caps) | Thread pool + shared RPM/TPM limiter + resume-by-id; model A main sweep first. |
| 305 MB flights CSV per process | DuckDB file with indexes (3.83 M rows), per-thread cursors. |
| Single-agent context growth | This *is* the phenomenon under study, so the truncation is identical for all (≤ 20 rows per call, cheapest first). |

## F. Security

| ID | Finding | Action |
|---|---|---|
| F1 | Live-looking credentials in the shared archive (Groq, Tavily, AviationStack, OpenWeather, LangSmith, Postgres URL). Paths suggest they belong to the original repo author. | Do not use. Rotate any that are yours. Ship `.env.example` only. |
| F2 | Tavily key in an MCP URL query string ends up in logs and traces. | Redact, or use header auth where supported. |
| F3 | `uvx aviationstack-mcp` is unpinned and fetched at runtime. | Pin or vendor; never in scored runs. |
| F4 | `str(e)` returned to HTTP clients. | Generic error messages. |
| F5 | Prompt injection through live web results. | Scored runs are closed-world (no web content); tools are least-privilege per role. |

## G. Agent reliability

Hallucinated entities (measured by *Within Sandbox*; names copied from tool lines) · loops
(≤ 8 routing decisions, per-agent step caps, recursion limit, budget governor) · malformed
JSON (one budgeted repair, otherwise a delivery failure) · budget exhaustion (reserve +
zero-token digest so a plan is still attempted) · routing errors (validated, deterministic
fallback, logged as an override) · temperature-0 non-determinism (3-seed variance subset).

## H. Product framing

**Customer:** teams deciding whether a multi-agent architecture is worth its cost.
**Deliverable:** a decision rule, e.g. "below N constraints a single agent matches the team at
lower cost; above it, a supervisor with verification pays off". **External validity:** US
domestic 2022 sandbox; our tool API adds filters, so absolute numbers are not comparable to
the leaderboard. Conclusions are relative between conditions.

## I. Second pass (Dec 3): literature and platform check

| ID | Finding | Sev | Decision |
|---|---|---|---|
| I1 | The Groq models used by the reference code and our first examples (`llama-3.3-70b-versatile`, `llama-3.1-8b-instant`) no longer exist: Groq announced the deprecation on June 17, 2026 and shut both down on August 16, 2026, naming `openai/gpt-oss-120b` / `gpt-oss-20b` as replacements. | C | Backbones were left open at this point (later settled: Claude Haiku 5.5 and Sonnet 5.5, section J). All examples and error messages updated. |
| I2 | Current backbones are reasoning models: hidden reasoning tokens are billed as output, some APIs reject `temperature`, and a low `max_tokens` can truncate a step before it answers. | H | Reasoning tokens counted in the cap and logged; reasoning effort fixed per model (`model_kwargs`, per-model allowed); `temperature: null` supported; truncated calls (`finish_reason=length`) counted per episode; pilot checks the rate. |
| I3 | Pre-call fit check used a raw character estimate; a denser tokenizer could let one call cross the cap. | M | 1.15 safety factor on the estimate, provider/estimate ratio logged per episode for recalibration. 0 overruns in 828 dry-run episodes. |
| I4 | Off-the-shelf parts do not fit: LangChain's model-call limit middleware counts calls, not tokens; `langgraph-supervisor` is no longer the recommended path. | M | Own token ledger behind one gateway; own supervisor graph on `StateGraph` (no extra dependency). Versions pinned in `requirements.txt`. |
| I5 | Anytime curves (snapshot at b tokens inside a cap-48k run) are not the same experiment as running with cap b. In our scripted dry run the two disagree, including rank flips. | H | Curves labelled "anytime performance of a cap-B run"; `anytime_check.yaml` (36 queries × 4 conditions × 3 caps) validates them before any iso-budget claim. |
| I6 | Underpowered or over-tested claims: four conditions, two endpoints, three tiers. | H | Pre-registered plan (`methodology.md` §6): one primary endpoint, 3 planned contrasts with Holm, omnibus Cochran's Q, MDE stated up front (≈ 9–11 points final pass at n = 180). |
| I7 | The 180/180 greedy result could be misread as a baseline that beats the LLMs. | M | Reframed as a **feasibility oracle**: it reads structured constraint fields the agents never see. |
| I8 | `supervisor_verify` was only in RQ3, so the main comparison had no verified hub although centralized verification is where the literature expects the gain. | H | Main sweep now runs all four conditions (1,440 episodes for two models). |

## J. Third pass (Dec 3): building it for real on Claude

Found while running real Claude 5.5 models through the harness and turning it into a service.

| ID | Finding | Sev | Decision |
|---|---|---|---|
| J1 | Claude 5.5 rejects any non-default `temperature`/`top_p`/`top_k` (400 error), so "temperature 0" is impossible. | C | No sampling parameters are ever sent; run-to-run variance is measured instead (3 repeats). |
| J2 | Thinking blocks (with signatures) must be returned unchanged after a tool call; generic wrappers flatten them. | C | Native adapter stores the raw content blocks and replays them; covered by an offline test and a live round-trip test. |
| J3 | Claude's tokenizer is ~1.76× our character estimate (p95 2.8×). The old 1.15 safety factor would have let calls cross the cap. | C | Exact prompt count from the free counting endpoint before every call; calibrated estimate as fallback; `max_tokens` clamped to the remaining budget. 0 overruns. |
| J4 | Thinking counts toward `max_tokens`: 12% of supervisor routing replies (limit 1,024) were cut off before their JSON. | H | Routing limit 4,096, same as other steps (pilot-driven fix). |
| J5 | The LLM verifier deleted lines it had not re-checked (all driving routes), and the finaliser refused to write a plan without transport, scoring 0. | H | Verifier deletes only contradicted or absent entities; every plan prompt must return the full JSON. |
| J6 | Org-wide concurrent-request limits (429) failed 18 early episodes when two sweeps ran together. | M | Per-process in-flight cap, 10-attempt jittered backoff honouring `retry-after`; errored episodes are excluded and re-run. |
| J7 | A spend cap that stops a condition-major run mid-way leaves unpaired data. | H | Task-major, cell-balanced episode order: any prefix is stratified and fully paired. |
| J8 | "New York" and "Washington" are both cities and states in the sandbox; the API parser picked the city for multi-city trips. | M | Multi-city trips resolve to the state. Parser accuracy: 179/180 exact on validation, 45/45 on held-out train queries. |
| J9 | Automatic prompt caching writes many one-shot prefixes (45% of tokens are cache writes at 1.25× price). | M | Kept: net saving ~10% on Sonnet; token accounting is unaffected. |
| J10 | The account's credit ran out mid-sweep (11:57 UTC, $99 recorded). Every later call returned 400 "credit balance is too low", and the runner kept starting episodes that failed instantly (691 errored records across four sweeps). The per-run dollar cap cannot see an account-level limit. | H | Preflight call per model before a sweep starts (fails fast on a bad key, model or empty balance); circuit breaker stops a sweep after 5 consecutive errored episodes and records it in the manifest. Errored episodes are excluded from analysis and re-run on resume. Covered by `tests/test_runner.py`. |
| J11 | Scoring is CPU-bound (~1.5 s per plan) and an interrupted 20-minute scoring pass lost all its work. | M | Two evaluator processes in parallel, writing checks line by line to `runs/<name>.checks/`; a re-run reuses every finished check. |
| J12 | With the model API unreachable, `/v1/route` hung for minutes (the sweep's 10-attempt backoff × 300 s timeouts) and then returned a bare 500. Found by running the container without network egress. | H | Interactive parser: 30 s timeout, 2 attempts; plan jobs: 4 attempts; upstream errors map to `502` with a reason. Tested offline. |

## Unchanged from the proposal

The three research questions and hypotheses, LangGraph, four specialists, the sequential
topology (as a condition), two model backbones (to be chosen), and live APIs as a qualitative
demo only.
