# RQ4 bridging experiment: analysis plan (written before any RQ4 run)

Written 2026-12-14 at about 12:08 UTC, before the first RQ4 run at 12:14:37 UTC (this line originally said
"12:40 UTC"; see the timestamp erratum at the end of this file). Part 1 (TripMate, Llama, ~1.25x pipeline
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

## Amendment, 2026-12-14, after the first Haiku RQ1 runs (from 12:12 UTC) and before the rq1L runs (12:22:48 UTC); not pre-registered [originally stamped "~13:00 UTC"; see erratum]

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

## RQ5 replication on new trips (written before any RQ5 run; task file created 12:28:53 UTC, first RQ5 run 12:29:29 UTC) [originally stamped "~13:15 UTC"; see erratum]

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

## RQ3L (exploratory, added 2026-12-14 after seeing the Haiku RQ3 runs and before the RQ3L runs at 12:34:26 UTC) [originally stamped "~13:35 UTC"; see erratum]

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

## Amendment 6: last-day finding, RQ6b replication, RQ8 chunk-size dissection, RQ7 capability check (written 2026-12-14 15:12 UTC, before any RQ6b, RQ7 or RQ8 run)

**Exploratory finding that motivates this amendment** (from saved plans only; analysis/part1_retention.py).
Splitting day-level compliance by days from the end shows that the late "decay" is mostly the LAST
(departure) day. One-call designs state the daily food rule on 86-96% of ordinary days but far less
often on the last day, for single agents and teams alike. RQ6 long trips, Claude Haiku (ordinary / last
day): single 85.6% / 30.6%; single + EVERY-day sentence 88.5% / 63.9%; single + rules restated
95.9% / 75.0%; pipeline 90.5% / 50.0%; day by day (generalist and team) 100% / 100%. 7-9-day trips:
Llama 8B single 65.7% / 40.0%, Llama 8B team 100% / 34.4%, Llama 70B single 69.1% / 0%, Llama 70B team
91.2% / 30.0%. Same-call persistence: P(miss | previous day ok) = 0.175, P(miss | previous day missed) =
0.497 (one-call single agent). The reported grader often did not see last-day omissions (its last day
ran to the end of the plan); the strict grader does. Open question: is the active ingredient of
day-by-day writing the small writing unit, or the separate, focused call (instruction adjacent, own
skeleton instead of raw tool data in the prompt)?

**RQ6b: direct replication of the RQ6 factorial.** 12 NEW long trips (`experiments/tasks_long_rep.json`,
L13-L24: same template, 10-14 days, new city and requirement combinations), the same six arms, Claude
Haiku 5.5, caps x3, 3 repeats (216 runs), same unit (trip) and tests as RQ6. Confirmatory family (Holm
over three): R6a decomposition main effect > 0; R6b roles main effect: 95% CI inside +/-15 points (the
equivalence margin, fixed now: under a third of the RQ6 decomposition effect); R6c, now directional
from RQ6: pipeline_dbd minus single_dbd < 0. A pooled analysis over all 24 long trips is also reported.

**RQ8: chunk-size dissection.** Claude Haiku 5.5, trips L01-L12, caps x3, 3 repeats. New arms: the
day-by-day single agent with 1, 5, 7 and ALL days per call (`single_k1`, `single_k5`, `single_k7`,
`single_kall` = skeleton call, then every day in one call); same prompts as `single_dbd` (3 days per
call), which with the one-call `single` arm from RQ6 serves as reference. Per-call output allowance:
1,500 tokens for k <= 3 and 2,400 for larger units (x3). Competing predictions, fixed now:
* P-unit (length of the writing unit): valid plans and last-day compliance fall as the unit grows, and
  `single_kall` is at least 20 points below `single_dbd` on valid plans.
* P-call (a separate, focused call is enough): every chunked arm, including `single_kall`, is within
  10 points of `single_dbd`.
Decision rule (trip-level paired bootstrap, 10,000 resamples, seed 0): P-unit is supported if
valid(single_dbd) - valid(single_kall) >= 20 points with a 95% CI excluding 0; P-call is supported if
the difference is below 10 points and the CI excludes 20; otherwise inconclusive. Both graders are
reported (reported grader primary; the strict grader is the better last-day measure). Secondary:
ordinary-day and last-day compliance per arm, tokens and calls per arm.

**RQ7: capability check on Claude Sonnet 5.5** (thinking off, caps x3, trips L01-L12, 1 repeat, token
budget 1.25x the Haiku RQ6 pipeline's mean tokens on the same trip). Stage 1: `single` (one call plus
self-revision), 12 runs. Stage 2 (`single_dbd`, 12 runs) only if fewer than 10 of the 12 stage-1 plans
are valid under the strict grader (otherwise the possible gain is at most 17 points and the budget is
saved). Descriptive only: valid plans under both graders, ordinary-day and last-day compliance with
Wilson intervals. Prediction: Sonnet's last-day compliance is above Haiku's 31% and below its own
ordinary-day compliance.

**Cost cap.** $6.00 in total for RQ6b, RQ7 and RQ8 (runner `--max-spend` per run); if a cap stops a
run, only complete trip x arm blocks are analysed and the shortfall is reported.

## Timestamp erratum (2026-12-14 15:21 UTC, read from the system clock)

While building a timeline of plans and runs we found that four times written in this file were wrong.
They had been typed as estimates instead of being read from the clock, and they were LATER than the
runs they were said to precede: the original plan was stamped 12:40 UTC, the post-hoc caps amendment
~13:00, the RQ5 plan ~13:15 and RQ3L ~13:35, while the run logs (the `timestamp` column of
`experiments/results/*.csv`, UTC) show the first RQ4 run at 12:14:37, the first rq1L run at 12:22:48,
the first RQ5 run at 12:29:29 and the first RQ3L run at 12:34:26. The headings above now give what can
be verified:
* this file's directory (`docs/`, which holds only this file) was created at 12:08:18 UTC, six minutes
  before the first RQ4 run;
* the RQ5 task file was created at 12:28:53 UTC, before the first RQ5 run;
* Amendments 4, 5 and 6 were stamped from the system clock (14:10, 14:50 and 15:12 UTC); the RQ6 pilot
  ran at 14:11:00, the first RQ6 run at 14:12:43, and the first RQ6b, RQ7 and RQ8 runs at 15:13:08.
The exact minute at which the first three amendments were appended cannot be reconstructed, only the
bounds given in their headings. These plans were written in the project repository before the runs;
they were not deposited in a public registry, so the papers describe them as "pre-specified" analysis
plans, not as a third-party-verified pre-registration.

## Correction to the RQ6 outcome record (15:32 UTC, Dec 14)

The sign-test counts for two composite RQ6 contrasts in Amendment 5 were affected by a floating-point
comparison (trip means are thirds, so an exact tie in a difference of differences came out as about
1e-17 and was counted as a loss). With ties detected by a tolerance (`analysis/part1_factorial.py`):
H6b roles: 4 trips better, 4 worse, 4 tied (was reported as 4 / 5 / 3; p = 1.0 unchanged);
H6c interaction: 1 better, 7 worse, 4 tied, sign test p = 0.070, Holm p = 0.141 (was reported as
1 / 8 / 3, p = 0.039, Holm p = 0.078). Point estimates and bootstrap intervals are unchanged
(interaction -22.2 points, 95% CI -38.9 to -5.6). Simple paired contrasts and all two-repeat
experiments are unaffected (their trip means are exact in binary floating point).

## Amendment 7: RQ9, day by day without a context reset (written 2026-12-14 15:37 UTC, before any RQ9 run)

**Why.** RQ8 (complete; outcomes recorded below) showed that a separate call for the days recovers most
of the gain. A day-by-day call differs from the one-call plan in three ways at once: the instruction is
restated next to the days, the context is reset (the call sees the request and the agent's own skeleton,
not the raw tool data or earlier days), and the plan takes more calls. RQ9 removes the reset only.

**Design.** Claude Haiku 5.5, trips L01-L12, caps x3, 3 repeats, one new arm `single_conv`: the skeleton
call and the day calls (3 days per call) form ONE conversation, so the first prompt with the raw tool data,
the skeleton and every day written so far stay in context. Each turn restates the trip request and gives
the same instruction text as the day-by-day prompt (`SINGLE_CONV_DAYS_USER`). Reference arms from RQ6:
`single_dbd` (context reset) and `single` (whole plan in one call).

**Competing predictions and decision rule** (trip-level paired bootstrap, 10,000 resamples, seed 0;
reported grader primary, strict grader alongside):
* P-reset (the fresh context is needed): valid(single_dbd) - valid(single_conv) >= 20 points with a 95% CI
  excluding 0.
* P-prox (restating the instruction next to the days is enough): the difference is below 10 points and
  the CI excludes 20.
* Otherwise inconclusive. Secondary: ordinary-day and last-day compliance, tokens and calls.

**Cost cap.** $0.60 (runner `--max-spend`).

### Outcomes of RQ6b, RQ7 and RQ8 (recorded 2026-12-14 15:37 UTC, after those runs; cost $5.55 of the $6.00 cap)
* R6a supported: decomposition main effect +52.8 points (95% CI +40.3 to +62.5; 11 trips better, 0 worse;
  Holm p = 0.003).
* R6b not supported as an equivalence claim: roles main effect -13.9 points (95% CI -29.2 to +1.4), not
  inside +/-15. Roles showed no benefit and a possible cost.
* R6c same direction as RQ6 but not significant on its own: pipeline_dbd minus single_dbd -13.9 points
  (95% CI -33.3 to +5.6; one-sided sign test p = 0.23; Holm p = 0.45). The RQ6 interaction did not
  replicate (0.0 points, 95% CI -27.8 to +27.8).
* RQ8 inconclusive by the pre-specified rule: single_dbd minus single_kall = +11.1 points (95% CI 0.0 to
  +25.0) with the reported grader and +16.7 (+5.6 to +30.6) with the strict grader. All days in one call
  after a skeleton call gave 88.9% valid plans (strict 83.3%) against 38.9% (8.3%) for the whole plan in
  one call, with fewer tokens (15.0k vs 24.8k).
* RQ7: Claude Sonnet 5.5 one call 6/12 valid (strict 3/12), last day stated the rule in 5/12 plans; stage 2
  was triggered; day by day 12/12 valid under both graders.

### Outcome of RQ9 (recorded 2026-12-14 15:46 UTC, after the run; 36 runs, 0 errors, $0.23 of the $0.60 cap)
* P-prox supported by the rule above: valid(single_dbd) - valid(single_conv) = +2.8 points (95% CI 0.0 to
  +8.3) with the reported, strict and structural graders; the difference is below 10 points and the CI
  excludes 20. single_conv: 35 of 36 plans valid (97.2%); the daily rule was stated on 100% of ordinary
  days and 100% of last days. The context reset is not needed for compliance on these trips.
* Compute: single_conv used 74.8k tokens per plan (2.65x single_dbd, 3.37x the pipeline) because every
  turn re-reads the conversation; all 36 runs are above the 1.25x token rule, so RQ9 is a mechanism probe
  and not an equal-compute design. With prompt caching the dollar cost was similar ($0.0065 vs $0.0061).
* Post-hoc additions made after seeing the data (labelled as such in the papers): a fourth grader
  (strict, departure day exempt from the daily rule), the split of missed days by whether the day names
  any meal, the recalled-versus-applied table for the "rules restated" control, paired permutation
  p-values next to the sign tests, and a deterministic cut-off test of the checkpoints in fail-open and
  fail-closed mode (no model calls).

## Amendment 8: replication of RQ8 and RQ9 on new trips, a departure-day control (RQ11) and a Sonnet factorial (RQ10) (written 2026-12-14 16:15 UTC, before any of these runs)

**Why.** (i) The chunk-size and no-reset results (RQ8, RQ9) rest on the 12 trips L01-L12. (ii) The day-level
analysis (post hoc) shows that most last-day misses of one-call plans are departure days with no meal at
all; this may be under-specification of the request rather than a limit of one-call writing. (iii) The
factorial ran on Claude Haiku 5.5 only. The team approved up to $20 of further Claude spend at this point.

**RQ8b / RQ9b (replication, Claude Haiku 5.5, new trips L13-L24, caps x3, 3 repeats).** Arms single_k1,
single_k5, single_k7, single_kall (RQ8b) and single_conv (RQ9b); reference arms single and single_dbd from
RQ6b. Replication criteria (trip-level paired bootstrap, 10,000 resamples, seed 0, reported grader primary):
* R8: valid(single_kall) - valid(single) >= 30 points with a 95% CI excluding 0.
* R9: valid(single_dbd) - valid(single_conv) < 10 points with a 95% CI excluding 20.
Pooled 24-trip estimates are descriptive.

**RQ11 (departure-day sentence, Claude Haiku 5.5, 24 long trips, caps x3, 3 repeats).** New one-call arm
`single_lastday`: the one-call single agent plus the sentence "Every day from Day 1 to the final day must
name at least one meal that follows the food rule in the request. This includes the last day: add a meal
before the departure." Decision rule on last-day compliance (share of plans whose last day states the
daily rule, trip-cluster bootstrap):
* P-spec (the omission is under-specification): last-day compliance >= 90%.
* P-cap (one-call writing cannot hold it): last-day compliance <= 60%.
* otherwise mixed. Secondary: strict-valid plans against single (RQ6 + RQ6b) and against single_dbd;
  ordinary-day compliance.

**RQ10 (roles x decomposition on Claude Sonnet 5.5, 24 long trips, caps x3, 1 repeat).** Arms single,
single_dbd, pipeline, pipeline_dbd. The single and single_dbd runs on L01-L12 are the RQ7 runs (already
seen: 6/12 and 12/12 valid); all other cells are new. Single-agent arms keep the RQ7 budget rule
(1.25x the Claude Haiku pipeline's tokens on the same trip). Confirmatory family (Holm over three tests,
exact two-sided sign tests over trips, paired bootstrap 95% CIs):
* S10a: decomposition main effect > 0. Because 12 single-agent cells were seen before this amendment,
  the main effect on the 12 new trips alone is reported next to the 24-trip estimate.
* S10b: roles main effect; "no benefit" if the upper CI bound is below +15 points; equivalence only if
  the whole CI is inside +/-15.
* S10c: pipeline_dbd - single_dbd (reported and structural graders).
Secondary: single_kall on L01-L12 against single and single_dbd.

**Cost caps (runner --max-spend).** RQ8b $1.00, RQ9b $0.40, RQ11 $0.60, RQ10 $13.50; total at most
$15.50 of the $20 approved.

### Outcomes of Amendment 8: RQ8b, RQ9b, RQ11 and RQ10 (recorded 2026-12-14 17:45 UTC, after those runs and after the papers were written; 336 runs, 0 errors, $14.60 of the $15.50 cap)
Runs took place between 16:15:08 and 16:38:46 UTC on 2026-12-14. Numbers are read from
`results/journal/*.csv`, which `make journal-data` rebuilds from the raw result files.
* **R8 met (RQ8b, new trips L13-L24).** valid(single_kall) - valid(single) = +47.2 points (95% CI +33.3
  to +61.1; 11 trips better, 0 worse; sign test p = 0.001) with the reported grader and +69.4 (+55.6 to
  +83.3; 12-0) with the strict grader. All days in one call after a skeleton call gave 88.9% valid plans
  (strict 83.3%) at 14.5k tokens per plan, against 41.7% (13.9%) at 23.4k for the whole plan in one call.
  Other arms, reported / strict: 1 day per call 97.2 / 75.0, 3 days 94.4 / 94.4, 5 days 97.2 / 97.2,
  7 days 86.1 / 83.3.
* **R9 met (RQ9b, new trips).** valid(single_dbd) - valid(single_conv) = 0.0 points (95% CI -11.1 to
  +11.1); the difference is below 10 points and the CI excludes 20. single_conv: 94.4% valid at 71.7k
  tokens per plan (2.67x single_dbd), so the no-reset arm remains a mechanism probe outside the
  equal-compute rule.
* **RQ11: P-spec supported.** With the departure-day sentence, the last day states the daily rule in
  94.4% of one-call plans (trip-cluster 95% CI 87.5 to 100; the point estimate meets the >= 90% rule,
  the lower bound does not), against 34.7% without it; ordinary days 95.1%. Valid plans: 77.8% reported
  and 76.4% strict, against 40.3% and 11.1% for the one-call agent (+37.5 points, CI +23.6 to +50.0,
  20-1; strict +65.3, CI +52.8 to +77.8, 22-0). Day by day stays ahead of the repaired one-call prompt:
  +19.4 points (CI +9.7 to +30.6; 11-0; p = 0.001) reported and +20.8 (+11.1 to +31.9; 11-0) strict.
* **RQ10 (Claude Sonnet 5.5, 24 trips, one run per cell).** Valid plans, reported (strict): single 9/24
  (4/24), single_dbd 23/24 (23/24), pipeline 9/24 (8/24), pipeline_dbd 24/24 (24/24).
  * S10a supported: decomposition main effect +60.4 points (95% CI +45.8 to +75.0; 20 trips better,
    0 worse; Holm p < 0.001). On the 12 new trips alone: +66.7 (CI +45.8 to +87.5; 10-0; p = 0.002).
  * S10b: roles main effect +2.1 points (95% CI -10.4 to +14.6) with the reported grader: no benefit,
    and the CI is inside +/-15. With the strict grader +10.4 (0.0 to +20.8): not inside +/-15, so
    equivalence is not claimed.
  * S10c: pipeline_dbd - single_dbd = +4.2 points (95% CI 0.0 to +12.5; 1 trip better, 0 worse) with
    the reported and the structural grader.
  * Secondary (L01-L12): single_kall 11/12 valid; single_kall - single = +41.7 points (CI +16.7 to
    +66.7; 5-0; p = 0.0625) reported and +66.7 (+41.7 to +91.7; 8-0; p = 0.008) strict.
* **Cost.** RQ8b $0.74 of $1.00, RQ9b $0.23 of $0.40, RQ11 $0.37 of $0.60, RQ10 $13.27 of $13.50.
* **Status of these results.** RQ8b and RQ9b had replication criteria fixed in advance; RQ11 had a
  decision rule fixed in advance; in RQ10 half of the single-agent cells (L01-L12, from RQ7) had been
  seen before the amendment, which is why the new-trip estimate is reported next to the 24-trip one.
  The pooled 24-trip estimates for RQ8 and RQ9 are descriptive.
