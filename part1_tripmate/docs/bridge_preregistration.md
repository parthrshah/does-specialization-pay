# RQ4 bridging experiment: analysis plan (written before any RQ4 run)

Written 2026-12-14 12:40 UTC, before the first RQ4 run. Part 1 (TripMate, Llama, ~1.25x pipeline
tokens) and Part 2 (TravelPlanner, Claude, 250k-token cap) disagree: the pipeline team wins in
Part 1, the single agent wins in Part 2. The two settings differ in model, budget, benchmark and
tool use at once. RQ4 changes one factor at a time inside TripMate, holding tasks, tool data,
prompts and grader fixed.

## Arms (all 15 TripMate tasks, 2 repeats unless noted)

| Arm | What changes vs. RQ1 single agent | Tests |
|---|---|---|
| `single_2.5x`, `single_5x` | token budget 2.5x / 5x the pipeline's, up to 5 revisions | M1 revision headroom |
| `single_dbd` | same single agent writes a skeleton, then its own day sections 3 days per call | M2 decomposition without specialization |
| Claude Haiku 5.5 on RQ1 designs | model only (pipeline, hub, single at 1.25x; plus `single_5x`, `single_dbd`) | M3 model capability |
| `rq3v2` | RQ3 verification-on runs re-run with the fixed hotel checkpoint | verifier bug |

Llama 3.1 8B RQ1 gets a second repeat so every model has 2 repeats per task.

## Predictions

* M1 (revision headroom explains Part 1): `single_5x` closes most of the gap to the pipeline.
* M2 (output decomposition explains Part 1): `single_dbd` matches the pipeline although no
  specialist roles exist.
* M3 (model capability explains the flip): on Claude Haiku the single agent at 1.25x is at least
  as good as the pipeline.

Any combination is possible; we report all arms whatever they show.

## Analysis (fixed now)

* Primary metric: valid-plan rate (every constraint passes), graded by the corrected checker
  (`experiments/regrade.py`). Secondary: constraint pass rate, tokens per run.
* Unit of analysis: task. Per task and design, average over repeats; compare designs on the
  10 medium + hard tasks (easy tasks are at ceiling for every design in RQ1).
* Tests: exact two-sided sign test on per-task differences (ties dropped) and a paired
  bootstrap 95% CI (10,000 resamples of tasks) for the mean difference in valid-plan rate.
  Per model, no multiplicity correction (descriptive bridging evidence); pooled over models
  as the confirmatory test for each mechanism.
* Compute is reported for every arm (tokens, LLM calls, $). `single_dbd` must stay within
  1.25x pipeline tokens on average to count as equal-compute evidence; otherwise it is
  reported as "more compute".

## Amendment, 2026-12-14 ~13:00 UTC (after the Haiku RQ1 runs; not pre-registered)

Claude Haiku's pipeline failed 8 of 10 hard-trip runs, and every one of those runs produced
exactly 5,400 output tokens: the sum of the five agents' per-call output caps (500 + 700 + 500 +
1,500 + 2,200), which were tuned for Llama. Haiku writes longer answers, so its itinerary and final
agents were cut off (missing days, missing daily food rules). This is a cap x model interaction, not
evidence about specialization.

Added `rq1L` (exploratory sensitivity analysis): Claude Haiku, all four equal-compute designs
(pipeline, single, hub, single_dbd), 15 tasks x 2 repeats, with every output cap scaled x3 and the
same budget rule (1.25x the rq1L pipeline's tokens). Runs from now on also log `truncated_calls`
(calls that stopped at max_tokens). The pre-registered Haiku RQ1 results are reported unchanged;
rq1L is labelled post hoc wherever it appears.

## RQ5 replication on new trips (written before any RQ5 run, 2026-12-14 ~13:15 UTC)

RQ1 and RQ4 rest on 10 medium/hard trips per model. RQ5 tests the two mechanism claims on 12 NEW
trips (`experiments/tasks_replication.json`: 6 medium, 6 hard; built from a fixed template over
cities in the frozen tool cache, parsed into checks by the same parser that reproduces the 15
original specs exactly). Designs: pipeline, single (1.25x pipeline tokens), single_dbd; 2 repeats;
Llama 3.1 8B, Llama 3.3 70B, Claude Haiku 5.5; output caps x3 for every model so that no design is
cut off (truncated calls are logged).

Confirmatory tests (pooled over the three models, unit = trip x model, 36 pairs; exact sign test and
paired bootstrap CI as above):
* R1 decomposition: single_dbd minus single > 0.
* R2 decomposition without specialization: single_dbd minus pipeline, reported with its 95% CI (a CI
  that excludes the single agent's RQ1 deficit, about -30 points, supports "no specialization effect").
Per-model results are descriptive.

## RQ3L (exploratory, added 2026-12-14 ~13:35 UTC after seeing the Haiku RQ3 runs)

With checkpoints on, 2 of 15 Haiku pipeline runs still carried the planted fact (H03 hotel, H04
weather), both on hard trips where Haiku's specialists hit their output caps. Hypothesis: a
checkpoint that cannot parse a truncated JSON output returns it unchanged (fails open). RQ3L
re-runs Haiku RQ3 (15 trips, checkpoints off and on, 1 repeat) with output caps x3.

## Amendment 4: RQ6 factorial (written 2026-12-14 ~14:10 UTC, before any RQ6 run, pilot included)

**Why.** RQ4/RQ5 vary one factor at a time. Concurrent work (Anchan & Sen, arXiv 2610.06069) predicts
that decomposition, not the number of agents, is what helps; recent role ablations (arXiv 2611.03931,
2602.03128) vary roles only. No study crosses the two factors. We also found a wording confound in
our own design: the day-by-day chunk prompt ends with "Respect every requirement in the request on
EVERY day, including food, transport and hotel rules", which the one-call single prompt lacks.

**Design.** Claude Haiku 5.5 (thinking off, no sampling parameters), output caps x3 for every agent
(no design truncated), frozen tool cache, 12 NEW long trips (`experiments/tasks_long.json`, L01-L12:
10-14 days, 3-4 cities, three requirements each, one of them a daily food rule), 3 repeats.
A pilot trip L00 (`tasks_long_pilot.json`, 6 runs) checks the code and cost and is excluded from all
analyses. Six arms:

| Arm | Roles | Long output |
|---|---|---|
| `single` | generalist | one call (+ self-revision within 1.25x pipeline tokens, as in RQ1) |
| `single_dbd` | generalist | skeleton, then 3 days per call, assembled in code |
| `pipeline` | five specialists | Itinerary Agent writes all days; Final Agent rewrites the plan |
| `pipeline_dbd` | five specialists | Itinerary Agent outlines, then writes 3 days per call; Final Agent writes only the frame; assembled in code |
| `single_emph` | generalist | one call + the exact "on EVERY day" sentence of the chunk prompt |
| `single_restate` | generalist | one call + "Rules for today:" line restating the daily rules under every day heading |

Lines starting "Rules for today:" are removed before grading, so a restated rule cannot satisfy a
check (verified: 0 grade changes on all 879 earlier plans).

**Primary endpoint.** Valid plan (all checks pass). Unit of analysis = trip (12 clusters); trip-level
mean over repeats.

**Confirmatory hypotheses** (family F6, Holm over three tests; exact sign test on trip-level
differences, paired bootstrap 95% CI over trips, 10,000 resamples, seed 0):
* H6a decomposition main effect: mean of (single_dbd - single) and (pipeline_dbd - pipeline) > 0.
* H6b roles main effect: mean of (pipeline - single) and (pipeline_dbd - single_dbd); two-sided,
  prediction: CI includes 0.
* H6c interaction: (pipeline_dbd - pipeline) - (single_dbd - single); two-sided, prediction: CI includes 0.

**Secondary** (no correction, reported with CIs): wording confound single_dbd - single_emph > 0;
distance-to-instruction single_restate - single > 0 and single_dbd - single_restate (direction
not predicted); GEE logistic regression valid ~ roles x decomposition (cluster = trip, exchangeable)
as a robustness check; per-day rule satisfaction by day position (see below).

**Position-dependent decay** (all saved plans with a daily food rule: RQ1, RQ1L, RQ4, RQ5 hard trips
and RQ6): for each plan and each day section present, whether the daily food word appears; outcome
by relative position d/D (thirds) and absolute day; early-to-late delta = satisfaction in the first
third minus the last third; cluster bootstrap over trips. Prediction: delta > 0 for one-call designs,
about 0 for day-by-day designs.

**Cost cap.** $5 for RQ6 (runner `--max-spend`); if the cap stops the run early, only complete
trip x arm x repeat blocks are analysed and the shortfall is reported.

## Amendment 5: post-hoc validity audit and router evaluation (2026-12-14 ~14:50 UTC, after the RQ6 results)

Not pre-registered; reported as sensitivity analyses only, never as primary results.
* **Degenerate-plan tests** (`analysis/part1_grader_validity.py`) found two grader weaknesses: on easy trips a
  summary plus empty day headings passes, and the last day's section runs to the end of the plan, so a daily rule
  mentioned only in the budget or recommendation sections satisfies the last day.
* **Strict grader** (`check_plan(..., strict=True)`): a day ends at the next non-day heading and must contain
  words. Re-grading all 1,095 plans changes 127 verdicts; key contrasts under both graders are in
  `results/part1/robustness.csv`.
* **Independent judge**: Claude Sonnet 5.5 rated each requirement on a stratified sample of 200 plans (seed 0;
  invalid plans oversampled; stratum weights used for design-level rates); agreement in
  `results/part1/judge_agreement.csv`.
* **Router evaluation**: leave-one-trip-out re-derivation of the routing rule (`analysis/router_eval.py`). The rule
  now decides on the benchmark trips that every candidate design ran (paired), so held-out and long trips no longer
  tilt the comparison toward designs that ran on them; recommendations are unchanged.

### RQ6 outcome (recorded after the run)
H6a supported (+50.0 points, 12/0 trips, Holm p = 0.0015); H6b supported (-2.8 points, CI -12.5 to +6.9);
H6c not supported (interaction -22.2 points, CI -38.9 to -5.6, sign p = 0.039, Holm p = 0.078).
The day-by-day generalist used 1.27x the pipeline's tokens on the long trips (rule: 1.25x), so it is reported
as using slightly more compute, alongside the near token-matched restate control (27.2k vs. 28.2k tokens).
