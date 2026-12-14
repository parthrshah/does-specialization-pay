# Does Specialization Pay?
### Decomposition, not specialization: a pre-registered, compute-matched test of when LLM agent teams beat a single agent

**Team 46** · Mayura Zadane, Parth R. Shah, Ashish Jaiswal · CS 6180 Generative AI, Khoury College of Computer
Sciences, Northeastern University · supervised by Prof. Ryan Rad · December 2026

📄 **Paper:** [`paper/main.pdf`](paper/main.pdf) (NeurIPS format) · 🧭 **Prototype:** [`prototype/`](prototype/) ·
🔬 **Data:** every run, plan and grade is in this repository

---

## The question

Multi-agent LLM systems are often reported to beat a single agent, but most comparisons give the team more
calls and more tokens. We ask: **with compute held equal, when does a team of specialist agents produce better
travel plans than one agent, and why?**

## What we found

![The answer flips with the regime](paper/figures/fig1_regimes.png)

| Regime | Models | Single agent | Best team | Verdict |
|---|---|---|---|---|
| **TravelPlanner** (180 queries, official evaluator, 250k-token cap incl. hidden reasoning) | Claude Haiku 5.5 | **77.8%** final pass | 71.1% | single agent leads, at 1.5–3.1× lower cost |
| | Claude Sonnet 5.5 | **95.0%** | 87.2% | single agent leads, at 2–4× lower cost |
| **TripMate** (our 5-agent app, 15 trips, budget 1.25× the pipeline's tokens) | Llama 3.3 70B | 76.7% valid plans | **96.7%** | team leads |
| | Llama 3.1 8B | 66.7% | **96.7%** | team leads |

**Why it flips** (pre-registered bridging experiment inside TripMate, medium + hard trips):

| Single-agent variant | Llama 3.1 8B | Claude Haiku 5.5 |
|---|---|---|
| Team (5-agent pipeline) | 95% | 60% (80% with caps ×3†) |
| Single agent, 1.25× budget | 55% | 70% (90%†) |
| Single agent, **2.5× / 5× budget** (more self-revisions) | 45% / 55% | 5×: 70% |
| **Single agent, writing its own plan day by day** (same prompt, 1.25×) | **90%** | **95%** (100%†) |

**Roles × decomposition** (new 2×2 factorial, 12 long trips of 10–14 days, Claude Haiku, 3 repeats, pre-registered):

| Valid plans | One call | Three days per call |
|---|---|---|
| Generalist (1 agent) | 39% | **100%** |
| Specialists (5 agents) | 47% | 86% |
| One-call controls | + "EVERY day" sentence: 56% · + rules restated per day: 67% | |

![Mechanism: rule decay and the factorial](paper/figures/fig5_mechanism.png)

* **Budget is not the mechanism.** 2–4× more tokens for self-revision do not help the single agent.
* **Decomposition is, roles are not.** Writing three days per call adds +50 points (12 of 12 trips better,
  Holm *p* = 0.002); specialist roles add −3 points (CI −13 to +7). With decomposition the five-agent team is
  slightly *worse* than one agent (86% vs. 100%): a hand-off tax.
* **The mechanism is visible.** Across 444 plans, one-call plans state the daily food rule on 84% of days early in
  the trip and 65% late (teams: 95% → 72%); chunked plans stay at 100%.
* **Capable models outgrow the team.** With Claude Haiku the single agent already matches the team.
* **Every design needs verification.** Without checks, one planted false fact reaches the final plan in 40–68% of
  TravelPlanner runs (single agent included) and 20–93% of TripMate pipeline runs; zero-token rule checks stop all
  of them (0/45, 0/15, 0/63), provided they fail closed.
* **The grader was audited.** Degenerate plans, a strict grader variant (127 of 1,095 verdicts change) and an
  independent Claude Sonnet judge (κ = 0.52–0.58 with our grader) reverse no conclusion
  (`analysis/part1_grader_validity.py`, `part1_strict.py`, `part1_judge.py`, `part1_robustness.py`).
* **The prototype acts on it.** TripMate Router picks the design per model; on held-out trips it produces 94.7%
  valid plans vs. 88.5% for the best fixed design (`analysis/router_eval.py`).

† post hoc: Haiku writes longer answers and hit output caps tuned for Llama; the sensitivity run scales every cap ×3.

![TripMate Router](paper/figures/fig6_prototype.png)

## Repository map

```
.
├── paper/                  NeurIPS-format report: main.tex, references.bib, figures/, tables/, main.pdf
├── prototype/              TripMate Router: FastAPI + web UI + Docker, evidence-based routing, verification, replay
├── analysis/               every table, figure and statistic in the paper (reads the saved runs only):
│                           part1_stats, part1_decay, part1_factorial, part1_strict, part1_robustness,
│                           part1_grader_validity, part1_judge, router_eval, part2_extract, figures, tables
├── docs/                   NeurIPS paper checklist with section pointers
├── scripts/                export (with secret scan) and prototype screenshot capture
├── results/                generated CSVs (part1/, part2/)
├── part1_tripmate/         Part 1: Mayura's TripMate (LangGraph agents, MCP tools, web app) + experiment harness
│   ├── core/               agents, graphs (pipeline, hub, single, single day-by-day), verifier, grader, LLM clients
│   ├── docs/               pre-registration of RQ4-RQ6 with dated amendments
│   ├── experiments/        runner, config, tasks (15 + 12 held-out + 12 long), frozen tool cache, results/, plans/
│   └── tests/              grader-fix regression tests and design tests (no API calls)
└── part2_travelplanner/    Part 2: compute-parity harness on TravelPlanner (Claude), configs, runs/, results/
```

## Quick start

```bash
git clone <this repo> && cd does-specialization-pay
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

make test        # prototype + Part 1 + Part 2 tests, no API calls
make demo        # prototype with a fake LLM on http://localhost:8000 (no key, no cost)
make paper       # re-grade saved plans, recompute every statistic, figure and table, build paper/main.pdf
```

### Run the prototype for real

```bash
cp prototype/.env.example prototype/.env     # add ANTHROPIC_API_KEY and/or OPENROUTER_API_KEY
make serve                                   # http://localhost:8000
# or with Docker, from the repository root:
docker build -f prototype/Dockerfile -t tripmate-router .
docker run -p 8000:8000 --env-file prototype/.env tripmate-router
```

The **Replay** tab works with no key: it shows the real plans, grades, tokens and costs from every recorded run.
See [`prototype/README.md`](prototype/README.md) for the API and production settings.

### Re-run the experiments (costs money)

| Part | Command | Cost |
|---|---|---|
| TripMate (Llama via OpenRouter, Claude via Anthropic) | `cd part1_tripmate && python experiments/run_experiments.py` | about $2 for all arms |
| TripMate replication (RQ5) | `... run_experiments.py --tasks experiments/tasks_replication.json --csv-name results_rq5.csv` | < $1 |
| TripMate factorial (RQ6) | `... run_experiments.py --models haiku --tasks experiments/tasks_long.json --csv-name results_rq6.csv` | about $1.30 |
| Grader validation judge | `python analysis/part1_judge.py sample && python analysis/part1_judge.py judge` | about $1.50 |
| TravelPlanner | `cd part2_travelplanner && python -m parity download && python -m parity run configs/claude/main_haiku.yaml` | see `part2_travelplanner/docs/runbook.md` |

Runs resume: finished runs are skipped, failed ones are retried.

## Reproducibility

* **Models.** Llama 3.3 70B Instruct, Llama 3.1 8B Instruct (OpenRouter, cheapest provider, temperature 0.3);
  Claude Haiku 5.5 and Claude Sonnet 5.5 (Anthropic API; no sampling parameters; Part 2: effort medium, adaptive
  thinking counted in the cap; TripMate: thinking off).
* **Equal compute.** Part 2: one hard 250k-token cap per episode for every design, enforced before each call with
  exact prompt counts (0 overruns). Part 1: the single agent and the hub get 1.25× the pipeline's mean tokens on
  the same task and model.
* **Statistics.** Pre-registered: exact McNemar (Holm over 3 contrasts), Cochran's Q, Wilson and BCa bootstrap CIs
  (Part 2); per-trip sign tests and paired bootstrap CIs, seed 0, 10,000 resamples, Holm within the RQ6 family,
  GEE robustness models (Part 1). Pre-registration and amendments: `part1_tripmate/docs/bridge_preregistration.md`.
* **Grader fix.** `part1_tripmate/experiments/regrade.py` re-grades every saved plan; it reproduces the corrected
  Part 1 numbers exactly, and `tests/test_grader_and_designs.py` checks saved grades.
* **Secrets.** No keys are in this repository; use `.env` files (ignored by git).

## Libraries and versions

Python 3.13. Top level: FastAPI 0.165, Uvicorn 0.54, Pydantic 2.13, LangGraph 1.2.25, LangChain Core 1.8.5,
LangChain OpenAI 1.8.5, Anthropic SDK 2.16, NumPy 2.5, Matplotlib 3.11, pytest 9.1 (`requirements.txt`).
Part 1 app: `part1_tripmate/requirements.txt` (LangGraph, LangChain MCP adapters, PostgreSQL checkpointer).
Part 2 harness: `part2_travelplanner/requirements.txt` (pandas, statsmodels, DuckDB, Anthropic SDK).

## Team

| | |
|---|---|
| **Mayura Zadane** | TripMate design and implementation, Part 1 Llama runs, grader correction, statistics plan |
| **Parth R. Shah** | Part 2 compute-parity harness and pilot, Claude Haiku sweep, bridging, replication and factorial experiments, validity audit, TripMate Router |
| **Ashish Jaiswal** | Claude Sonnet replication, Part 2 error-injection study |

## Citation

See [`CITATION.cff`](CITATION.cff). Licence: MIT ([`LICENSE`](LICENSE)); TravelPlanner evaluator MIT, data CC BY 4.0.
