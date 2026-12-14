# Results summary (results_pilot.csv)

Successful runs analysed: **6**

## RQ1: plan quality by difficulty (equal compute)

| model_key | condition | tier | runs | valid_rate | constraint_pass | tokens |
|---|---|---|---|---|---|---|
| llama70b | hub | easy | 1 | 1.000 | 1.000 | 4840.000 |
| llama70b | hub | hard | 1 | 0.000 | 0.889 | 9989.000 |
| llama70b | pipeline | easy | 1 | 1.000 | 1.000 | 4913.000 |
| llama70b | pipeline | hard | 1 | 0.000 | 0.889 | 9415.000 |
| llama70b | single | easy | 1 | 1.000 | 1.000 | 5177.000 |
| llama70b | single | hard | 1 | 0.000 | 0.889 | 10376.000 |

## Compute per condition (is compute matched?)

| model_key | condition | runs | tokens | llm_calls | cost_usd | latency_s | budget_hit | valid_rate |
|---|---|---|---|---|---|---|---|---|
| llama70b | hub | 2 | 7414.500 | 7.000 | 0.002 | 53.350 | 0.000 | 0.500 |
| llama70b | pipeline | 2 | 7164.000 | 5.000 | 0.002 | 62.350 | 0.000 | 0.500 |
| llama70b | single | 2 | 7776.500 | 2.000 | 0.001 | 54.850 | 0.000 | 0.500 |

## Totals

| model_key | runs | total_cost_usd | total_tokens |
|---|---|---|---|
| llama70b | 6 | 0.009 | 44710 |

_Small samples: report these as pilot-study signals, not proven effects._