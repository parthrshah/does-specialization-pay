# Does Specialization Pay? Multi-agent vs single-agent travel planning under equal compute

CS 6180 Foundations for Generative AI · Northeastern University · Team: Mayura Zadane, Parth R. Shah, Ashish Jaiswal

Agent teams often look better than a single agent, but they also spend far more tokens. This
repository holds two things:

1. **A compute-parity study.** Four LangGraph topologies plan trips on the TravelPlanner
   benchmark with the same model, tools, token cap, output schema and official scorer; only the
   coordination topology changes. Real runs on Claude Haiku 5.5 and Claude Sonnet 5.5.
2. **A planning API built on the result.** It answers free-text trip requests with the cheapest
   topology that the study found good enough, checks every plan against the official
   constraints, repairs a failing plan once, and reports tokens and dollars.

| Condition | Topology |
|---|---|
| `single` | one agent, all 6 tools, draft → self-review/revise (≤ 3 rounds) under the shared cap |
| `sequential` | transport → stay → dining → sights → planner (the reference TripMate chain) |
| `supervisor` | an LLM supervisor routes four specialists; the planner can request re-dispatch |
| `supervisor_verify` | the same hub, with every hand-off verified (LLM verifier; zero-token guardrail ablation) |

<!-- RESULTS -->
## Results (Claude 5.5, shared 250k-token cap per query)

| Model · queries | Condition | Constraint satisfaction | Final pass | $ per plan | Δ final pass vs single (Holm McNemar p) |
|---|---|---|---|---|---|
| Claude Haiku 5.5 · 180 | Single + self-refine | 0.964 | 77.8% | $0.0067 | – |
| Claude Haiku 5.5 · 180 | Sequential | 0.914 | 67.2% | $0.0099 | -10.6 pts (0.004) |
| Claude Haiku 5.5 · 180 | Supervisor hub | 0.930 | 71.1% | $0.0144 | -6.7 pts (0.088) |
| Claude Haiku 5.5 · 180 | Supervisor + LLM verify | 0.907 | 65.6% | $0.0208 | -12.2 pts (0.004) |
| Claude Sonnet 5.5 · 180 | Single + self-refine | 0.992 | 95.0% | $0.0628 | – |
| Claude Sonnet 5.5 · 180 | Sequential | 0.957 | 81.7% | $0.1231 | -13.3 pts (<0.001) |
| Claude Sonnet 5.5 · 180 | Supervisor hub | 0.970 | 87.2% | $0.1769 | -7.8 pts (0.005) |
| Claude Sonnet 5.5 · 180 | Supervisor + LLM verify | 0.964 | 86.7% | $0.2581 | -8.3 pts (0.005) |

**Specialization did not pay.** With the same model, tools and token cap, the single agent with self-refinement had the highest constraint satisfaction and final pass rate on both models, at the lowest cost per plan. Every team condition was worse on the mean (largest gap: -13.3 points final pass, Sequential, Claude Sonnet 5.5) and cost 1.5–4.1× as much. The team penalty sits in longer trips: at 3 days every team is within 5 points of the single agent; at 5 and 7 days the teams fall behind (exploratory). In the RQ3 error-injection run (Claude Haiku 5.5, 63 queries per condition), one planted wrong entity reached the final plan in 40–68% of runs without a check, 1 of 63 with the LLM verifier and 0 of 63 with the rule guardrail; on clean runs the verifier did not raise quality.

Full tables, tests and caveats: [results/RESULTS.md](results/RESULTS.md). The planning API's routing policy, derived from these runs, picks the single agent for every tier and trip length.
<!-- /RESULTS -->

## Quickstart

```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m parity download          # TravelPlanner splits + 2022 travel database (~310 MB)
python -m pytest -q                # offline tests: no API calls
python -m parity stats             # 180 queries = 3 tiers x 3 trip lengths x 20
python -m parity greedy            # feasibility oracle: every query is solvable (180/180)
python -m parity power             # minimum detectable effect for 180 paired queries
```

The download fills `data/`. `third_party/travelplanner/database` is a link to `data/database`
(the official evaluator reads `../database/`), so it resolves once the download has run. Without
the data, the tests that need it are skipped with that message.

Real runs (Claude): put `ANTHROPIC_API_KEY` in `.env` (a dedicated key with a spend limit), then

```bash
set -a && . ./.env && set +a
python -m parity run configs/claude/main_haiku.yaml     # resumable; stops at max_spend_usd
python -m parity results                                # score every run, all tables and figures
python -m parity policy runs/main_haiku.jsonl runs/main_sonnet.jsonl   # routing policy for the API
python -m parity spend                                  # dollars per run file
```

Planning API:

```bash
export PLANNER_API_KEYS=change-me
python -m parity serve --port 8000          # or: docker compose up -d
curl -s -X POST localhost:8000/v1/plans -H "X-API-Key: change-me" -H "content-type: application/json" \
  -d '{"query": "Plan a 3-day trip for 2 from Sacramento to Atlanta, March 14-16, 2022, budget $3,000."}'
```

Open `http://localhost:8000/` for the demo page. See [docs/api.md](docs/api.md).

## How fairness is enforced

* **One gateway for every LLM call.** It counts the prompt exactly before sending it (Claude's
  token-counting endpoint), clamps `max_tokens` to what is left under the cap, and records
  prompt, completion, thinking and cache tokens plus dollars. No call can push an episode past
  its cap: 0 overruns in every run.
* **Same everything except topology.** Model, effort (`medium`), thinking mode, tool set and
  output format, rule card, plan schema, 3 refinement rounds, 24 tool steps (= 4 × 6), cap and reserve.
* **Held-out scorer.** The official TravelPlanner evaluator (vendored at `98f73a4`) checks
  8 commonsense + up to 5 hard constraints; agents never see it.
* **Pre-registered analysis.** One primary endpoint (constraint satisfaction per query, paired),
  3 planned contrasts with Holm correction, Cochran's Q, exact McNemar, BCa CIs, GEE, and a
  stated minimum detectable effect ([docs/methodology.md](docs/methodology.md)).

## Layout

```
parity/
  providers/anthropic.py  native Claude adapter: thinking round trip, effort, caching, backoff
  llm.py                  LLMGateway: exact counting, clamped max_tokens, usage, cost, trace
  budget.py               token ledger, calibrator, spend guard, rate limiter
  pricing.py              list prices (USD/MTok) for cost reporting and the spend cap
  sandbox.py, tools.py    official 2022 database in DuckDB; 6 tools with role allowlists
  agents/                 shared agent loop + single / sequential / supervisor graphs
  runner.py               resumable, balanced, spend-capped experiment runner + manifest
  evaluation.py, eval_worker.py   official checks (batch and persistent server modes)
  analysis.py, stats.py   pre-registered statistics, figures, cross-run results
  service/                planning API: parser, policy, engine (route, run, check, repair), jobs, app
configs/claude/           base + pilot, main (Haiku, Sonnet), RQ3, guardrail, anytime check, variance
docs/                     methodology, architecture, API, runbook, design review, evaluation card
results/                  every table, figure and summary.json from the real runs
runs/                     raw episode records (JSONL): plans, tokens, costs, events
third_party/travelplanner official evaluator (MIT), constraint logic unmodified
```

## Status and limitations

* Data covers US domestic travel in 2022 (TravelPlanner's closed world); the API rejects
  requests outside it with a reason.
* Claude 5.5 accepts no temperature setting, so runs are not deterministic; the 3-repeat
  variance subset (18 queries × 2 designs) measures how much repeated runs differ.
* **Run status.** Every planned sweep is complete: main (Haiku and Sonnet, 180 queries × 4
  designs each), RQ3 (63 queries × 4 designs) and its zero-token guardrail arm, the separate-cap
  check (36 queries × 4 designs × 3 caps) and the variance subset. Re-running a command skips
  finished episodes.
* TravelPlanner was public before these models were trained; contamination would affect
  absolute scores, not the comparison between topologies on the same model.

## Credits and licences

TravelPlanner benchmark, database and evaluator: Xie et al., ICML 2024, OSU NLP Group (code MIT,
data CC BY 4.0). Reference topology: the public TripMate-AI tutorial app. Security notes:
[SECURITY.md](SECURITY.md). Never commit `.env`.
