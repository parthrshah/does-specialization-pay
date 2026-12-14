# Results

Everything here is generated from `runs/*.jsonl` by `python -m parity results` and
`python scripts/results_markdown.py results`. No number is typed by hand.

**Start with [RESULTS.md](RESULTS.md)**: main comparison, RQ1–RQ3, caveats.

| Path | What it holds |
|---|---|
| `RESULTS.md` | All headline tables, rendered from the CSVs below |
| `summary.json` | Machine-readable headline numbers (episode counts, per-condition means, contrasts) |
| `main/` | Claude Haiku 5.5 and Sonnet 5.5 (180 queries each) at the 250k cap: summaries by tier and trip length, planned contrasts vs. the single agent (Wilcoxon, McNemar, Holm, BCa CIs), Cochran's Q, cost vs. quality, anytime curves, GEE output, power table |
| `main_haiku/`, `main_sonnet/` | RQ1 bars by tier and RQ2 anytime-curve figures per model |
| `rq3/` | Canary propagation per topology, plus the rule-guardrail arm (Claude Haiku 5.5, 63 queries per condition) |
| `anytime/` | Separate-cap runs at 40k / 80k / 160k (Claude Haiku 5.5, 36 queries × 4 conditions × 3 caps) and the check of anytime curves against them |
| `variance/` | Run-to-run variance (Claude Haiku 5.5, 18 queries × 3 repeats, two conditions) |
| `policy.json` | Routing policy for the planning API, derived from the main runs (`python -m parity policy`) |
| `parser_accuracy.json`, `parser_accuracy_heldout_train.json` | The API's request parser against the benchmark's structured fields: 179/180 validation, 45/45 held-out train |
| `evaluator_gold_validation.json` | Official checks on the 45 human-annotated training plans: 44/45 pass (#42 is an upstream annotation error) |
| `greedy_feasibility.json` | A rule-based planner solves all 180 validation queries through our tool API: every task is feasible and the scorer accepts correct plans |
| `dataset_stats.json` | 180 queries = 3 tiers × 3 lengths × 20 |
| `dryrun_pilot/`, `dryrun_rq3/`, `dryrun_anytime/` | Scripted stand-in model through all four graphs (plumbing check before any LLM run). Watermarked: these say nothing about LLMs |

All sweeps are complete (main, RQ3 + guardrail, separate caps, variance); `RESULTS.md` is regenerated
from these files by `scripts/results_markdown.py`.
