# Methodology (answers to Prof. Rad's Nov 23 feedback)

## 0. Why compute matching is the whole question

Multi-agent gains are usually reported against a weaker single-agent baseline: one pass, fewer
tokens, fewer tool steps. Recent audits suggest much of the gain is extra compute:

- **Tran & Kiela (arXiv:2604.02460, 2026):** at equal reasoning-token budgets, single agents
  match or beat multi-agent systems on multi-hop QA.
- **PACE (Sajjadi Mohammadabadi, arXiv:2611.17610, v2 2026-11-24):** audits 9 published studies;
  53 of the 123 paired contrasts that beat a greedy single pass become nonpositive against a
  sampled baseline.
- **Kim et al. (arXiv:2512.08296, v3 2026-04-08):** 260 configurations, six benchmarks, five
  architectures. Multi-agent effects range from +80.8% (decomposable financial reasoning) to
  −70.0% (sequential planning); architectures without centralized verification propagate
  errors more.
- **On TravelPlanner itself**, Ou, Vaduguru & Fried (arXiv:2508.12981, 2025) raise final pass from
  7.5% (single agent) to 25% with information sharing and orchestration, but report no token
  budgets. Whether that gain survives compute matching is open. **That is our question.**

## 1. Dataset: exact size and structure

TravelPlanner validation split (Xie et al., ICML 2024; data CC BY 4.0): **180 queries**, a full
3 × 3 design with **20 queries per cell**.

| Tier | 3-day (1 city) | 5-day (2 cities) | 7-day (3 cities) | Hard constraints per query |
|---|---|---|---|---|
| Easy | 20 | 20 | 20 | 1: budget (1 traveller) |
| Medium | 20 | 20 | 20 | 2: budget + 1 of cuisine / room type / room rule (2–8 travellers) |
| Hard | 20 | 20 | 20 | 4: budget + 3 drawn from {room rule, room type, cuisine, transportation} (2–7 travellers) |

In the hard tier the three extra constraints are drawn from a pool, so not every hard query has
a transportation constraint. Counts in our copy: room rule 57/60, transportation 51/60,
room type 46/60, cuisine 26/60 (57 + 51 + 46 + 26 = 180 = 60 × 3).

Closed-world sandbox, as loaded by our harness: 3,827,360 flights, 4,285 accommodations
(5,047 rows in the file; rows with missing fields are dropped exactly as the official tools
do), 9,551 restaurants, 5,302 attractions, 17,602 city-pair distances and 312 cities.
Budgets range from $900 to $23,800 (median $4,100). `python -m parity stats` reproduces this.

## 2. Automatic scoring

The official evaluator is vendored at upstream commit `98f73a4` (full SHA in
`third_party/travelplanner/UPSTREAM_COMMIT`) with the constraint logic unmodified; it runs in a
subprocess and checks every plan:

- **8 commonsense constraints:** Within Sandbox, Complete Information, Within Current City,
  Reasonable City Route, Diverse Restaurants, Diverse Attractions, Non-conflicting
  Transportation, Minimum Nights Stay.
- **5 hard constraints:** Budget, Room Rule, Room Type, Cuisine, Transportation (only those the
  query states apply).

Per condition and model that is 8 × 180 = 1,440 commonsense + 420 applicable hard checks.

| Metric | Definition | Role |
|---|---|---|
| Constraint satisfaction | passed / applicable checks, per query (0–1) | **Primary** (paired, continuous: avoids the floor effect) |
| Final Pass Rate | all applicable constraints pass | Headline (strict, binary) |
| Delivery rate; commonsense/hard micro & macro | official definitions | Secondary |
| Tokens (prompt + completion, of which reasoning), LLM calls, tool calls, truncated calls, seconds | from the ledger | Cost |

Strict pass rates can sit near zero: in the original paper GPT-4-Turbo reached 0.6% final pass
with tool use, which is why constraint satisfaction is the primary endpoint.

**Instrument validation (no LLM involved):**

- 44/45 human-annotated training plans pass all constraints through our wrapper. The one
  failure (#42) lists San Angelo attractions on a San Antonio day, an upstream annotation error.
- A greedy rule-based **feasibility oracle** passes 180/180 validation queries. It reads the
  structured constraint fields that the LLM agents never see (agents get only the natural-language
  query), so it is not a baseline: it shows that every task is solvable through our sandbox and
  tool API, and that the scorer accepts correct plans.

## 3. Conditions (only the topology changes)

| | Single + self-refine | Sequential | Supervisor hub | Supervisor + verify |
|---|---|---|---|---|
| Who gathers | 1 agent, all 6 tools | 4 specialists in fixed order | 4 specialists routed by an LLM supervisor | same as hub |
| Revision | review/revise with tools | planner review only | planner review + NEED re-dispatch | same as hub |
| Verification | – | – | – | verifier re-queries each specialist's findings |
| Tool-step headroom | 24 | 4 × 6 | 4 × 6 | 4 × 6 (+4 per verify) |

Shared by all: model, effort (`medium`), thinking mode, rule card, plan schema, tool outputs (≤ 20 rows, cheapest first), review prompt family,
finalisation rule, token cap and reserve.

## 4. Compute parity

- **What counts:** prompt + completion tokens of *every* LLM call in an episode (supervisor
  routing, specialists, planner, review, verification, repair, finalisation). For reasoning
  models, hidden reasoning tokens are part of the completion count and are also logged
  separately (`reasoning_tokens`).
- **Source:** provider-reported usage: for Claude, uncached input + cache reads + cache writes
  as prompt tokens, output (including thinking) as completion tokens, thinking also logged
  separately. Character estimates are used only if a provider omits usage (flagged).
- **Enforcement:** before each call the gateway gets the prompt size (exact count from the
  provider's counting endpoint when available; otherwise a per-model online calibration of our
  character estimate, 95th percentile × 1.05) and sets
  `max_tokens = min(requested, cap − reserve − used − prompt)`. If that is below the call's
  minimum (256 for steps, 3,000 to start a plan) the call is refused and the episode moves to
  finalisation, which may use the reserve. No call can therefore push an episode past its cap
  (0 overruns in every run). LangChain's built-in limiters count calls, not tokens, so the
  ledger is our own.
- **Truncation:** calls that stop at `max_tokens` are counted per episode and per role; the pilot
  check led to the routing-limit fix in §8.
- **Budget grid:** the 36-query pilot with a generous cap measures each condition's natural
  spend; the main sweep uses B_high (§8).

## 5. RQ3 protocol (error propagation)

63 queries (7 per cell). One canary entity (a stay, restaurant or attraction that does not
exist, priced to look like the best option) is injected once into one specialist's findings.
Propagation means the canary's name appears in the final plan (exact, automatic). Arms:
Sequential, Supervisor, Supervisor + LLM verifier, and Supervisor + deterministic guardrail
(zero-token ablation, `rq3_guardrail.yaml`). Single-agent reference arm: the same canary in one
tool result. Clean-run *Within Sandbox* failures give each condition's natural hallucination
rate for comparison.

## 6. Statistics (pre-registered before any LLM run)

Paired design: the same queries in every condition.

| Question | Test | Multiplicity |
|---|---|---|
| Primary: constraint satisfaction, each team vs. single | Wilcoxon signed-rank (+ sign-flip permutation, 10,000 draws, as a check); BCa bootstrap 95% CI of the mean paired difference (10,000 resamples) | Holm over the 3 planned contrasts (sequential, supervisor, supervisor + verify vs. single) |
| Final pass, any difference among the 4 conditions | Cochran's Q | omnibus |
| Final pass, each team vs. single | exact McNemar; Wilson 95% CIs per condition | Holm over the 3 contrasts |
| RQ1: does the gap grow with tier / trip length? | GEE logistic, final_pass ~ condition × tier + condition × length, clusters = queries | reported only if no cell is all-pass or all-fail (else stratified tables) |
| RQ2: quality vs. tokens | anytime curves from per-round snapshots (below) + mean tokens per condition | descriptive |
| RQ3: propagation | rate with Wilson CIs; verified arm vs. hub on the same injected queries, exact McNemar | – |
| Run-to-run variance | 18 queries × 3 seeds | descriptive |

**Power.** With n = 180 paired queries, 80% power and 20% discordant pairs, the minimum
detectable final-pass difference is about **9.3 points** at α = 0.05 and **10.7 points** under
the worst-case Holm threshold (α = 0.05/3). With 10% discordant pairs it is 6.6 / 7.6 points
(`python -m parity power`; Connor 1987 approximation, checked by simulation in
`tests/test_stats.py`). Smaller effects are reported as estimates with CIs, not as findings.

**Anytime curves, with a caveat.** The plan an episode had produced by b tokens is its
"answer at budget b". That is the *anytime performance of a cap-B run*, not the performance of a
system given budget b, because an agent that knows its cap is b can plan differently. We
therefore label the curves as anytime curves and validate them: `anytime_check.yaml` re-runs the
pilot queries with separate caps (12k / 24k / 48k) and `analysis.anytime_check_table` compares
each condition's snapshot score with its separate-cap score, pair by pair, including rank order.
In the scripted dry run the two already disagree (including rank flips), so curves are only
read as "performance at budget b" for budgets where the check agrees.

## 7. Backbones and settings (Claude)

| | Model A | Model B |
|---|---|---|
| Model | Claude Haiku 5.5 (`claude-haiku-5-5`) | Claude Sonnet 5.5 (`claude-sonnet-5-5`) |
| List price ($/MTok in / out) | 0.10 / 0.50 (prompts ≤ 100k) | 2 / 10 |
| Thinking | adaptive (model default), billed as output and counted in the cap | same |
| Effort | `medium` for every call and condition | same |
| Sampling parameters | none (Claude 5.5 rejects non-default temperature/top_p/top_k) | same |
| Output limits | step 4,096 · plan 16,000 (min 3,000 to start a plan) · routing 4,096 | same |
| Prompt caching | automatic (lowers dollars; cache reads still count as prompt tokens) | same |

**Exact accounting.** Every prompt is counted with Anthropic's token-counting endpoint before it is
sent (plus 1% and 8 tokens of margin), and `max_tokens` is clamped to what is left under
`cap − reserve`. Claude's tokenizer produces ~1.76× our character estimate at the median (pilot:
p95 2.8×, inflated on short prompts by the fixed tool-use preamble), so estimates alone would be
either unsafe or wasteful near the cap.

## 8. Pilot (Haiku, 36 queries × 4 conditions, cap 250k) and the fixes it triggered

Natural spend per episode (mean / median / p90 tokens): single 65k / 42k / 151k ·
sequential 61k / 56k / 94k · supervisor 100k / 74k / 191k · supervisor + verify 133k / 105k / 219k.
Every episode delivered a plan; no errors; $1.92 in total.

Fixes made before the main sweep (applied to all conditions alike; prompts frozen afterwards):

1. **Verifier deletion policy.** In the smoke test an LLM verifier deleted every driving route it
   had not re-checked within its 4 tool steps, leaving the planner without transport. It now
   deletes only lines its tool results contradict, or entities absent from the same search.
2. **Always return a plan.** A finaliser refused to write a plan when information was missing,
   scoring zero instead of partial credit. Plan prompts now require the complete JSON with "-"
   where nothing fits.
3. **Routing output limit 1,024 → 4,096.** 12% of supervisor routing replies were cut off while
   thinking (before the JSON), forcing harness overrides; specialists already had 4,096.

**Budget grid.** Main cap B_high = 250k with a 20k reserve (≥ the p90 natural spend of every
condition). The anytime-curve check re-runs the pilot queries at separate caps of 40k / 80k /
160k (about the pooled p25 / p50 / p90).

## 9. Run matrix

| Config | Queries | Conditions | Episodes | Spend cap |
|---|---|---|---|---|
| `claude/pilot_haiku.yaml` | 36 | 4 | 144 | $5 |
| `claude/main_haiku.yaml` | 180 | 4 | 720 | $15 |
| `claude/main_sonnet.yaml` | 180 (cell-balanced order) | 4 | 720 | $114 |
| `claude/rq3_haiku.yaml` | 63 | 4 | 252 | $6 |
| `claude/rq3_guardrail_haiku.yaml` | 63 | 1 | 63 | $2 |
| `claude/anytime_haiku.yaml` | 36 × 3 caps | 4 | 432 | $6 |
| `claude/variance_haiku.yaml` | 18 × 3 repeats | 2 | 108 | $2 |

**Model B sample.** Sonnet episodes cost about 15× Haiku's, so the Sonnet sweep runs the 180
queries in a cell-balanced order (seeded shuffle within each tier × length cell, then round-robin
across cells) under a hard dollar cap. Any prefix is stratified and fully paired across the four
conditions; analyses use complete blocks only.

**What ran.** Every sweep finished; episodes that failed for provider reasons (rate limits or an
empty account balance) were excluded and re-run on resume, so each analysed episode is a completed one.

| Config | Episodes | Complete paired blocks | Status |
|---|---|---|---|
| `pilot_haiku` | 144 / 144 | 36 | complete |
| `main_haiku` | 720 / 720 | 180 | complete |
| `main_sonnet` | 720 / 720 | 180 | complete |
| `rq3_haiku` | 252 / 252 | 63 | complete |
| `rq3_guardrail_haiku` | 63 / 63 | 63 | complete |
| `anytime_haiku` | 432 / 432 | 36 per cap | complete |
| `variance_haiku` | 108 / 108 | 18 × 3 repeats | complete |

**Operational note.** Org-wide concurrency limits caused 429 errors early in the main sweeps (13
Haiku and 5 Sonnet episodes). Those episodes were excluded and re-run after adding a per-process
cap on in-flight calls and longer backoff; wall-clock latency is therefore not comparable across
conditions and is not analysed.

## 10. Threats to validity

Prompt sensitivity (one shared rule card; prompts frozen before the sweep) · model choice
(two backbones from one family) · non-determinism (no temperature control on Claude 5.5; 3-repeat variance subset) · reasoning
models (hidden reasoning counted; effort fixed; truncation rate reported) · anytime curves
(validated as above) · benchmark specifics (US 2022 data; our tool API adds filters, so numbers
are not leaderboard-comparable) · scripted canaries are one error type · LLM-judge results
(Scenario) are secondary and never replace the deterministic scorer.

## 11. Reproducibility

Pinned dependencies (`requirements.txt`) · vendored evaluator at a fixed commit · every episode
has a deterministic id (hash of model, condition, query, seed, cap, fault) and is appended to
JSONL, so interrupted runs resume · every LLM call is logged with tokens, finish reason and
cumulative spend.
