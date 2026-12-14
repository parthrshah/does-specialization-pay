# Evaluation card

A compact record of what was compared, how compute was matched, and what could bias the result,
following the reporting practice recommended by the PACE audit of multi-agent evaluations
(Sajjadi Mohammadabadi, arXiv:2611.17610).

## Result in one line

At an equal 250k-token cap, the single agent with self-refinement had the highest final-pass rate,
ahead of all three team topologies on both Claude Haiku 5.5 and Claude Sonnet 5.5 (180 queries each;
5 of the 6 Holm-corrected contrasts significant), at the lowest cost per plan. Numbers, tests and
caveats: `results/RESULTS.md`.

## Claim under test

On TravelPlanner, does a multi-agent topology (sequential pipeline, supervisor hub, hub with
verification) produce better plans than a single agent when both get the same compute?

## Baselines and matching

| Rung | What it controls for | Here |
|---|---|---|
| Single greedy pass | nothing | not used as the comparison (too weak) |
| Single agent with self-refinement to the same cap | extra calls and tokens | **the baseline**: same model, tools, 24 tool steps, 3 revision rounds, same cap and reserve |
| Matched budget (same token cap for every condition) | total compute | cap 250k tokens (pilot p90 of natural spend), counted over every call incl. thinking |
| Quality across budgets (anytime curves + separate caps 40k / 80k / 160k) | budget choice | Haiku, 36 queries × 4 conditions × 3 caps |
| Quality vs. measured spend (tokens and dollars per plan) | efficiency | reported for every condition and model |

## Compute accounting

Prompt tokens (uncached + cache reads + cache writes) and completion tokens (including hidden
thinking) of every LLM call: specialists, supervisor routing, planner, review, verification,
repair, finalisation. Exact prompt counts before each call; `max_tokens` clamped to the budget;
0 cap overruns. Dollars at list prices, for reporting only.

## Data

TravelPlanner validation split: 180 queries, 3 tiers × 3 trip lengths × 20. Official evaluator
(vendored at upstream commit `98f73a4`), 8 commonsense + up to 5 hard constraints per plan.
Possible contamination: the benchmark predates both models' training data; this would inflate
absolute scores but affects every condition on the same model equally.

## Models and settings

Claude Haiku 5.5 (all 180 queries, plus the RQ3 error-injection, separate-cap and run-to-run
variance runs) and Claude Sonnet 5.5 (all 180 queries, run in a cell-balanced order). Effort `medium`, adaptive thinking,
no sampling parameters (not accepted by these models), automatic prompt caching.

## Statistics (fixed before any LLM run)

Primary endpoint: per-query constraint satisfaction, paired across conditions; Wilcoxon signed-rank
with Holm correction over 3 planned contrasts vs. the single agent; BCa 95% CIs (10,000 resamples).
Final pass: Cochran's Q, then exact McNemar with Holm. RQ1: GEE logistic (skipped under
separation). Minimum detectable final-pass difference at n = 180: 9.3 points (α = 0.05) / 10.7
(Holm) with 20% discordant pairs.

## Deviations from the plan

1. Three pilot-driven fixes before the main sweep (verifier deletion policy, always-return-a-plan,
   routing output limit), applied to all conditions; see methodology §8.
2. Sonnet ran the 180 queries in a cell-balanced order under a dollar cap (methodology §9); all 180 completed.
3. Early 429 errors from org-wide concurrency limits: affected episodes excluded and re-run.
4. Latency is not comparable across conditions (shared concurrency limits) and is not analysed.
5. All planned sweeps finished (main on both models, RQ3 with the guardrail arm, separate caps, variance).

## Release

Raw episode records (`runs/*.jsonl`: plans, per-call tokens, dollars, events), configs with
deterministic episode ids, run manifests (package versions, calibration), and every table and
figure (`results/`) ship with the code. `python -m parity results` rebuilds all of them.
