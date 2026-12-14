# Runbook

## Set up

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
python -m parity download            # TravelPlanner splits + 2022 travel database (~310 MB)
cp .env.example .env                 # add ANTHROPIC_API_KEY (a dedicated key with a spend limit)
set -a && . ./.env && set +a
python -m pytest -q                  # offline: no API calls
ruff check parity tests scripts
```

## Run experiments

Every config under `configs/claude/` extends `base.yaml` (effort, output limits, concurrency) and
sets its own `max_spend_usd`. Runs append to `runs/<name>.jsonl` and resume by episode id.

```bash
python -m parity run configs/claude/pilot_haiku.yaml      # 144 episodes, natural spend per condition
python -m parity run configs/claude/main_haiku.yaml       # 720 episodes
python -m parity run configs/claude/main_sonnet.yaml      # balanced prefix of 720, stops at the cap
python -m parity run configs/claude/rq3_haiku.yaml        # canary injection
python -m parity run configs/claude/rq3_guardrail_haiku.yaml
python -m parity run configs/claude/anytime_haiku.yaml    # separate caps 40k / 80k / 160k
python -m parity run configs/claude/variance_haiku.yaml   # 3 repeats
python -m parity spend                                    # dollars per run file and in total
python -m parity report runs/main_haiku.jsonl --out results/main_haiku
python -m parity results                                  # score every run file, write results/
python scripts/results_markdown.py results               # results/RESULTS.md
python -m parity policy runs/main_haiku.jsonl runs/main_sonnet.jsonl --out results/policy.json
```

* **Interrupted run:** run the same command again. Finished episodes are skipped; errored ones re-run.
* **Spend cap reached:** the runner prints how many episodes it did not start. Raise
  `max_spend_usd` deliberately and re-run to continue. Overshoot is bounded by the episodes in
  flight (`concurrency` × the most expensive episode).
* **"Credit balance is too low" / preflight failed:** the account (not the run) is out of
  money. The runner's preflight refuses to start, and a running sweep stops after
  `max_consecutive_errors` (default 5) failed episodes in a row (`circuit_breaker` in the
  manifest). Add credit, then re-run the same command: errored episodes are re-run.
* **429 "concurrent requests":** the limit is organisation-wide, across processes and models.
  Lower `PARITY_MAX_INFLIGHT` (per process, default 16) or `concurrency` in the config.
  Calls retry with jittered backoff (10 attempts, honouring `retry-after`).
* **Changing prompts or settings after a sweep started** invalidates the comparison. Freeze them
  before the main sweep; record any change in `docs/methodology.md` (pilot-driven fixes).

## Deploy the API

```bash
docker compose run --rm planner python -m parity download   # once, into ./data
docker compose up -d
curl -s localhost:8000/readyz                                  # 503 while loading (~1 min), then 200
```

Required environment: `ANTHROPIC_API_KEY`, `PLANNER_API_KEYS`. Useful limits:
`PLANNER_DAILY_SPEND_USD`, `PLANNER_REQUESTS_PER_MINUTE`, `PLANNER_MAX_CONCURRENT_JOBS`,
`PLANNER_DEFAULT_CAP`. The routing policy is `results/policy.json`; regenerate it with
`python -m parity policy …` after new runs and restart the service.

### Operate

| Signal | Where | Action |
|---|---|---|
| Not ready | `GET /readyz` returns `failed` with the error | Usually missing data: run the download step. |
| Spend | `planner_spend_usd_today` in `/metrics` | Raise or lower `PLANNER_DAILY_SPEND_USD`; resets at 00:00 UTC. |
| Queue | `planner_jobs_queued` / `planner_jobs_running` | Raise `PLANNER_MAX_CONCURRENT_JOBS` within the provider's concurrency limit. |
| Quality | `planner_plans_total{passed="false"}` share | Review recent failures; consider `model=sonnet` or a stronger topology for that cell. |
| Latency | `planner_plan_seconds` histogram | Plans take 30–150 s; clients should poll every 3–5 s. |

### Rotate keys

1. Create the new key, add it to `PLANNER_API_KEYS` alongside the old one, restart.
2. Move clients to the new key, then remove the old key and restart.
3. For `ANTHROPIC_API_KEY`: create the new key in the Claude Console, update `.env`, restart, revoke the old key.
