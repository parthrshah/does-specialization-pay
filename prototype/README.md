# TripMate Router

A working travel planner that applies the paper's findings. For each request it:

1. **parses** the request into the checks the plan will be graded on (days, cities, budget, hotel / transport /
   food rules), with the same rules as the benchmark grader;
2. **routes** to the agent design that produced the most valid plans for the chosen model and difficulty on the
   benchmark trips every design ran (`policy.json`, generated from the experiments by `analysis/make_policy.py`),
   and explains why with the evidence table; held-out evaluation (leave one trip out): 94.7% valid plans averaged
   over the three models vs. 88.5% for the best fixed design (`analysis/router_eval.py`);
3. **plans** with the exact agents, prompts and token-budget rule used in the experiments (single agent and hub
   capped at 1.25× the pipeline's tokens);
4. **verifies** every hotel and weather claim against the raw tool data with zero-token checkpoints;
5. **grades** the plan with the strict checks (a day ends at the next section heading and must have content; see
   the paper's validity audit) and reports tokens, calls, dollars and latency.

Designs available: single agent, single agent day by day, specialist pipeline, specialist pipeline day by day
(the RQ6 factorial cell) and supervisor hub.

A **Compare** button runs the single agent and the pipeline on the same request side by side, and the **Replay**
tab shows the real plans, grades and costs from every recorded experiment run, with no API key, including the
fault-injection runs (a planted false hotel or weather fact, highlighted where it reaches the plan, and the
checkpoint that removed it) and the RQ6 long-trip runs. `scripts/capture_prototype.py` captures the paper's
screenshots from a running server.

```
browser ──▶ FastAPI (app/main.py) ──▶ request_parser ──▶ router (policy.json) ──▶ planner
                                                                                   │
                         part1_tripmate/core: agents, graphs, verifier, grader ◀───┘
                         tool data: frozen cache (21 cities) or live MCP tools
```

## Run

```bash
pip install -r requirements.txt
TRIPMATE_MOCK=1 uvicorn app.main:app --port 8000      # fake LLM, no key, no cost
cp .env.example .env && uvicorn app.main:app --port 8000   # real models (add keys to .env)
python -m pytest -q                                    # 32 tests, no API calls
```

Docker (from the repository root): `docker build -f prototype/Dockerfile -t tripmate-router .` then
`docker run -p 8000:8000 --env-file prototype/.env tripmate-router`.

## API

| Method | Path | Body / result |
|---|---|---|
| GET | `/healthz` | `{"status": "ok"}` |
| GET | `/api/meta` | models (and whether their key is set), designs, offline cities, spend today |
| POST | `/api/parse` | `{"request", "model", "design"}` → checks the plan will face + router decision with evidence |
| POST | `/api/plan` | `{"request", "model": "haiku"\|"llama70b"\|"llama8b", "design": "auto"\|..., "verify": true}` → plan, checks, compute, verification log |
| POST | `/api/compare` | same + `"designs": ["single", "pipeline"]` → both results |
| GET | `/api/replay`, `/api/replay/{run_id}` | recorded experiment runs (offline) |

## Production settings

| Variable | Default | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY` | – | model access (Claude Haiku 5.5; Llama 3.3 70B / 3.1 8B) |
| `TRIPMATE_API_KEYS` | unset | comma-separated; when set, `/api/plan` and `/api/compare` need `X-API-Key` |
| `TRIPMATE_DAILY_SPEND_USD` | 2.00 | refuse paid requests once today's spend reaches this |
| `TRIPMATE_RATE_PER_MIN` | 6 | paid requests per client IP per minute |
| `TRIPMATE_MAX_CONCURRENT` | 4 | planning jobs at once |
| `TRIPMATE_LIVE_TOOLS` | 0 | 1 = fetch hotels and weather live (needs `TAVILY_API_KEY`, `OPENWEATHER_API_KEY`) |
| `TRIPMATE_MOCK` | 0 | 1 = fake LLM for demos and tests |

Provider errors are logged server-side and never returned to clients; request bodies are capped at 1,500
characters; the container runs as a non-root user with a health check.

## Known limits

* Offline tool data covers the 21 benchmark cities; other cities need live tools.
* Claude runs with every output cap ×3 (the setting its routing evidence comes from); at the original caps its
  team's plans were cut off and a checkpoint that cannot parse a truncated output passes it through.
* The router's evidence comes from 15–39 trips per model; treat it as a strong prior, not a guarantee. On Llama 3.1
  8B the held-out evaluation prefers always-pipeline (96.7%) over the router (90.0%).
* Grades check that requirements are present, not that claims are true; an independent LLM judge is stricter.
