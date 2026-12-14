# Planning API reference

Base URL: `http://127.0.0.1:8000` (local). Authenticate every `/v1` call with `X-API-Key: <key>`
or `Authorization: Bearer <key>`. Keys come from `PLANNER_API_KEYS`.

The data covers US domestic travel in 2022 (the TravelPlanner sandbox): requests outside it are
rejected with `422` and a reason.

## Submit a plan

`POST /v1/plans` → `202 Accepted`

```json
{
  "query": "Plan a 3-day trip for 2 people from Sacramento to Atlanta, March 14-16, 2022, budget $3,000. Entire room, Italian food.",
  "strategy": "auto",
  "model": "haiku",
  "max_tokens": 160000
}
```

| Field | Type | Default | Notes |
|---|---|---|---|
| `query` | string, 10–2,000 chars | required | Plain-English request. |
| `strategy` | `auto` \| `single` \| `sequential` \| `supervisor` \| `supervisor_verify` | `auto` | `auto` uses the routing policy. |
| `model` | `haiku` \| `sonnet` | server default | |
| `max_tokens` | 20,000–400,000 | `PLANNER_DEFAULT_CAP` | Token cap for all agents and calls. |
| `structured` | object | none | Skip parsing by sending the trip fields directly (see below). |

`structured` fields: `org`, `dest` (city, or state for multi-city trips), `days`, `visiting_city_number`,
`dates` (consecutive `YYYY-MM-DD`, one per day), `people_number`, `budget`, and
`local_constraint` with `house_rule` (`parties` · `smoking` · `children under 10` · `pets` · `visitors`),
`cuisine` (list of `Chinese` · `American` · `Italian` · `Mexican` · `Indian` · `Mediterranean` · `French`),
`room_type` (`entire room` · `private room` · `shared room` · `not shared room`),
`transportation` (`no flight` · `no self-driving`).

```bash
curl -s -X POST http://127.0.0.1:8000/v1/plans \
  -H "X-API-Key: $KEY" -H "content-type: application/json" \
  -d '{"query": "Plan a 3-day trip for 2 from Sacramento to Atlanta, March 14-16, 2022, budget $3,000."}'
```

## Poll a plan

`GET /v1/plans/{id}` → `200` with `status` = `queued` · `running` · `succeeded` · `failed`.

```json
{
  "id": "4f0c…", "status": "succeeded",
  "parsed": {"org": "Sacramento", "dest": "Atlanta", "days": 3, "people_number": 2, "budget": 3000, "...": "..."},
  "route": {"strategy": "single", "cell": "medium-3",
            "reason": "cheapest topology within 2% of the best constraint satisfaction in this cell (...)",
            "evidence": {"candidates": [{"condition": "single", "n": 20, "micro": 0.96, "cost_usd": 0.007}, "..."]}},
  "result": {
    "plan": [{"days": 1, "current_city": "from Sacramento to Atlanta", "transportation": "Flight Number: F…", "...": "..."}],
    "checks": {"final_pass": true, "constraint_satisfaction": 1.0,
               "constraints": {"Within Sandbox": true, "Budget": true, "Room Type": true, "...": true}},
    "usage": {"total_tokens": 41234, "reasoning_tokens": 3120, "llm_calls": 5, "cost_usd": 0.0061,
              "parse_cost_usd": 0.0002, "cap": 160000},
    "stop_reason": "final", "seconds": 38.4, "strategy": "single", "model": "anthropic:claude-haiku-5-5"
  }
}
```

Only the key that created a job can read it (`404` otherwise). Jobs expire after `PLANNER_JOB_TTL_S`.

## Other endpoints

| Endpoint | Purpose |
|---|---|
| `POST /v1/route` | Parse a query and return the routing decision, without planning (one cheap call). |
| `GET /v1/policy` | The routing policy with per-cell evidence (n, constraint satisfaction, pass rate, tokens, dollars). |
| `GET /healthz` | Liveness. |
| `GET /readyz` | Readiness: `503` while the database and evaluator load (about a minute), with the error if start-up failed. |
| `GET /metrics` | Prometheus: requests by path and status, latency histograms, plans by strategy and outcome, tokens, queue depth, spend today. |
| `GET /` | Demo page. |

## Errors

| Status | When |
|---|---|
| 401 | Missing or wrong API key. |
| 404 | Unknown job, or a job created by another key. |
| 413 | Body over 32 KB. |
| 422 | Invalid fields, or a request the parser cannot place in the 2022 US sandbox (the reason is in `detail`). |
| 429 | Per-key rate limit, full queue, or daily spend cap (`Retry-After` is set). |
| 502 | The planning model could not be reached in time (`/v1/route` on free-text queries; the parser gives up after about a minute). Plan jobs report the same as a failed job. |
| 503 | Still starting up. |
