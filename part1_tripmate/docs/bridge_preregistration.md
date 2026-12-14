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
