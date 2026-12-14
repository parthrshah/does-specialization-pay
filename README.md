# Does Specialization Pay?
### Decomposition, not specialization: a pre-specified, compute-matched test of when LLM agent teams beat a single agent

**Team 46** · Parth R. Shah, Mayura Zadane, Ashish Jaiswal · CS 6180 Generative AI, Khoury College of Computer
Sciences, Northeastern University · supervised by Prof. Ryan Rad · December 2026

📄 **Course report:** [`paper/main.pdf`](paper/main.pdf) (NeurIPS template, IEEE-style numbered references, 13 pages with sections 1-5 in the first 12, 14 figures and 6 tables, answer-first structure) · 📚 **Extended manuscript:** [`paper/journal/main.pdf`](paper/journal/main.pdf) · 🧭 **Prototype:** [`prototype/`](prototype/) ·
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

**Why it flips** (pre-specified bridging experiment inside TripMate, medium + hard trips):

| Single-agent variant | Llama 3.1 8B | Claude Haiku 5.5 |
|---|---|---|
| Team (5-agent pipeline) | 95% | 60% (80% with caps ×3†) |
| Single agent, 1.25× budget | 55% | 70% (90%†) |
| Single agent, **2.5× / 5× budget** (more self-revisions) | 45% / 55% | 5×: 70% |
| **Single agent, writing its own plan day by day** (same prompt, 1.25×) | **90%** | **95%** (100%†) |

**Roles × decomposition** (pre-specified 2×2 factorial on 24 long trips of 10–14 days: 12 original + 12 replication
trips; Claude Haiku 5.5 with 3 repeats, Claude Sonnet 5.5 with 1 run per trip):

| Valid plans (reported grader / strict grader) | One call | Three days per call |
|---|---|---|
| Generalist (1 agent), Haiku | 40% / 11% | **97% / 97%** |
| Specialists (5 agents), Haiku | 38% / 18% | 83% / 83% (100% with a structural day count) |
| Generalist, Sonnet | 9/24 / 4/24 | **23/24 / 23/24** |
| Specialists, Sonnet | 9/24 / 8/24 | 24/24 / 24/24 |
| One-call controls, Haiku (reported) | + "EVERY day" sentence: 56% · + rules restated per day: 68% · + one sentence about the departure day: 78% | |

**What in "day by day" does the work** (single agent, Haiku, 24 long trips, 72 runs per row):

| After a skeleton call, the days are written… | Valid (reported / strict) | Tokens per plan |
|---|---|---|
| all in one call | 89% / 83% | 14.7k |
| 7 per call | 89% / 88% | 18.7k |
| 5 per call | 96% / 96% | 21.6k |
| 3 per call | 97% / 97% | 27.5k |
| 1 per call | 97% / 76% | 50.9k |
| 3 per turn inside one conversation (no context reset) | 96% / 96% | 73.2k |
| *whole plan in one call (baseline)* | 40% / 11% | 24.1k |

![Roles × decomposition, original, replication and pooled](paper/journal/figures/jf_factorial.png)

* **Budget is not the mechanism.** 2–4× more tokens for self-revision do not help the single agent.
* **Dedicated writing calls are; roles are not.** Writing the itinerary in dedicated calls adds +51.4 points on
  Haiku (95% CI +42.4 to +59.7; 23 of 24 trips better, 0 worse) and +60.4 points on Sonnet
  (20 better, 0 worse). Specialist roles add −8.3 points on Haiku (CI −17.4 to +0.7) and
  +2.1 on Sonnet (CI −10.4 to +14.6): no benefit; equivalence within ±15 points holds only for Sonnet.
* **One separate call is most of it; a context reset is not needed.** A skeleton call plus one call for all days
  recovers 85% of the gain with 0.61× the tokens of the one-call agent. The same day-by-day calls inside
  one conversation comply just as well (96% vs. 97%) but use 2.66× the tokens. Both results were
  repeated on 12 new trips.
* **Where one-call plans fail.** Across 1,200 plans and 13,270 written days, one-call Haiku plans state the daily
  food rule on 86% of ordinary days but 35% of last days (Sonnet: 75% and 25%); plans written in
  dedicated calls state it on ~100% of both. On ordinary days a meal is named without the dietary rule; on the
  departure day usually no meal is named at all. One added sentence about the departure day raises last-day
  compliance to 94% and strict-valid plans from 11% to 76%, so much of the last-day effect is
  under-specification; day by day still leads by +21 points without being told.
* **Recalled is not applied.** When the agent restates the rules under every day heading, the restated line
  names the rule on every day, yet the day's own text applies it on only 71% of last days.
* **Capable models outgrow the team, not the structure.** With Claude Haiku the single agent already matches
  the team, but Sonnet's one-call plans on long trips are no better than Haiku's.
* **Every design needs verification.** Without checks, one planted false fact reaches the final plan in 40–68% of
  TravelPlanner runs (single agent included) and 20–93% of TripMate pipeline runs; zero-token rule checks stop all
  of them (0/45, 0/15, 0/63), provided they fail closed. A deterministic test shows that a fail-open check passes
  every cut-off output (969 of 969); the prototype runs its checks fail-closed.
* **The grader was audited.** Degenerate plans, three stricter grader variants (185 of 1,851 verdicts change
  under the strict one), an independent Claude Sonnet judge (κ = 0.52–0.58) and a specification curve reverse no
  conclusion (`analysis/journal_stats.py`, `part1_grader_validity.py`, `part1_judge.py`).
* **The prototype acts on it.** TripMate Router picks the design per model; on held-out trips it produces 94.7%
  valid plans vs. 88.5% for the best fixed design (`analysis/router_eval.py`).

**Corrections made on 14 December 2026** (all recorded in `part1_tripmate/docs/bridge_preregistration.md`):
the RQ6 interaction test miscounted tied trips (corrected from *p* = 0.039 to 0.070; the interaction did not
recur in the replication); the clock times in the headings of the first analysis plans had been typed from memory
and were corrected from file-system timestamps; and because the plans were never deposited in a public registry
we now say *pre-specified*, not pre-registered. The "decay" of rule compliance over a trip that an earlier
version described is mostly a last-day effect.

† post hoc: Haiku writes longer answers and hit output caps tuned for Llama; the sensitivity run scales every cap ×3.

![TripMate Router](paper/figures/fig6_prototype.png)

## Repository map

```
.
├── paper/                  NeurIPS-format course report (main.tex, main.pdf) and journal/ (extended manuscript,
│                           TMLR style: main.tex, sec/, figs/ (TikZ), figures/, tables/, numbers.tex, main.pdf)
├── prototype/              TripMate Router: FastAPI + web UI + Docker, evidence-based routing, verification, replay
├── analysis/               every table, figure and statistic in the paper (reads the saved runs only):
│                           part1_stats, part1_decay, part1_factorial, part1_strict, part1_robustness,
│                           part1_grader_validity, part1_judge, router_eval, part2_extract, figures, tables;
│                           journal_stats, journal_tables, figures_journal, part1_retention (extended manuscript),
│                           figures_course (compact figures of the course report)
├── docs/                   NeurIPS paper checklist with section pointers
├── scripts/                export (with secret scan), self-contained LaTeX sources, compact bibliography, screenshots
├── results/                generated CSVs (part1/, part2/, journal/)
├── part1_tripmate/         Part 1: TripMate (LangGraph agents, MCP tools, web app) + experiment harness
│   ├── core/               agents, graphs (pipeline, hub, single, single day-by-day), verifier, grader, LLM clients
│   ├── docs/               pre-specified analysis plans for RQ4-RQ11 with dated amendments, errata and outcomes
│   ├── experiments/        runner, config, tasks (15 + 12 held-out + 24 long), frozen tool cache, results/, plans/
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
make journal     # statistics, tables, figures and PDF of the extended manuscript (paper/journal/main.pdf)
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
| TripMate factorial (RQ6) | `... run_experiments.py --models haiku --only rq6 --tasks experiments/tasks_long.json --csv-name results_rq6.csv` | about $1.30 |
| Follow-ups RQ6b–RQ11 (replication, unit size, no reset, Sonnet factorial, departure-day sentence) | commands and cost caps in `part1_tripmate/docs/bridge_preregistration.md` (Amendments 6–8) | about $20, of which $13 for Sonnet |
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
* **Statistics.** Pre-specified: exact McNemar (Holm over 3 contrasts), Cochran's Q, Wilson and BCa bootstrap CIs
  (Part 2); per-trip sign tests (ties dropped) and paired bootstrap CIs, seed 0, 10,000 resamples, Holm within each declared
  family, permutation tests and GEE models as robustness checks (Part 1). The plans are dated files in this
  repository, not registry entries. Analysis plan and amendments: `part1_tripmate/docs/bridge_preregistration.md`.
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
| **Parth R. Shah and Mayura Zadane** | TripMate design and implementation, Part 1 Llama runs, grader correction, statistics plan |
| **Parth R. Shah** | Part 2 compute-parity harness and pilot, Claude Haiku sweep, bridging, replication, factorial and follow-up experiments, validity audit, TripMate Router |
| **Ashish Jaiswal** | Claude Sonnet replication, Part 2 error-injection study |

## Citation

See [`CITATION.cff`](CITATION.cff). Licence: MIT ([`LICENSE`](LICENSE)); TravelPlanner evaluator MIT, data CC BY 4.0.
