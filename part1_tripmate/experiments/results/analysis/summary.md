# Results summary (results.csv)

Successful runs analysed: **255**

## RQ1: plan quality by difficulty (equal compute)

| model_key | condition | tier | runs | valid_rate | constraint_pass | tokens |
|---|---|---|---|---|---|---|
| llama70b | hub | easy | 10 | 0.800 | 0.960 | 4948.900 |
| llama70b | hub | hard | 10 | 0.500 | 0.933 | 9820.100 |
| llama70b | hub | medium | 10 | 0.500 | 0.900 | 7322.400 |
| llama70b | pipeline | easy | 10 | 1.000 | 1.000 | 4713.600 |
| llama70b | pipeline | hard | 10 | 0.700 | 0.967 | 9555.800 |
| llama70b | pipeline | medium | 10 | 0.800 | 0.967 | 7175.600 |
| llama70b | single | easy | 10 | 1.000 | 1.000 | 5059.700 |
| llama70b | single | hard | 10 | 0.300 | 0.922 | 10892.900 |
| llama70b | single | medium | 10 | 0.500 | 0.916 | 8068.400 |
| llama8b | hub | easy | 5 | 1.000 | 1.000 | 5627.800 |
| llama8b | hub | hard | 5 | 0.400 | 0.933 | 11658.200 |
| llama8b | hub | medium | 5 | 0.800 | 0.967 | 8622.000 |
| llama8b | pipeline | easy | 5 | 1.000 | 1.000 | 5628.200 |
| llama8b | pipeline | hard | 5 | 0.800 | 0.978 | 11148.200 |
| llama8b | pipeline | medium | 5 | 0.600 | 0.933 | 8074.200 |
| llama8b | single | easy | 5 | 1.000 | 1.000 | 5932.000 |
| llama8b | single | hard | 5 | 0.400 | 0.889 | 11098.200 |
| llama8b | single | medium | 5 | 0.400 | 0.900 | 8008.600 |

## Compute per condition (is compute matched?)

| model_key | condition | runs | tokens | llm_calls | cost_usd | latency_s | budget_hit | valid_rate |
|---|---|---|---|---|---|---|---|---|
| llama70b | hub | 30 | 7363.800 | 7.000 | 0.002 | 61.850 | 0.000 | 0.600 |
| llama70b | pipeline | 30 | 7148.333 | 5.000 | 0.001 | 146.707 | 0.000 | 0.833 |
| llama70b | single | 30 | 8007.000 | 2.000 | 0.002 | 38.153 | 0.000 | 0.600 |
| llama8b | hub | 15 | 8636.000 | 7.000 | 0.000 | 24.680 | 0.000 | 0.733 |
| llama8b | pipeline | 15 | 8283.533 | 5.000 | 0.000 | 23.520 | 0.000 | 0.800 |
| llama8b | single | 15 | 8346.267 | 2.067 | 0.000 | 10.940 | 0.067 | 0.600 |

## RQ2: supervisor hub, quality and cost vs. review rounds (hard tasks)

| model_key | max_rounds | runs | constraint_pass | valid_rate | rounds_used | tokens | cost_usd |
|---|---|---|---|---|---|---|---|
| llama70b | 1 | 10 | 0.922 | 0.500 | 1.000 | 12915.400 | 0.003 |
| llama70b | 2 | 10 | 0.967 | 0.700 | 1.500 | 15701.800 | 0.003 |
| llama70b | 3 | 10 | 0.933 | 0.500 | 1.600 | 15847.100 | 0.003 |

## RQ3: does an injected error reach the final plan?

| model_key | verification | runs | error_reached_final | verify_steps | checks_failed | valid_rate | tokens |
|---|---|---|---|---|---|---|---|
| llama70b | off | 30 | 0.200 | 0.000 | 0.000 | 0.800 | 7066.700 |
| llama70b | on | 30 | 0.000 | 4.000 | 1.100 | 0.900 | 7051.567 |
| llama8b | off | 15 | 0.667 | 0.000 | 0.000 | 0.400 | 8305.200 |
| llama8b | on | 15 | 0.000 | 4.000 | 1.067 | 0.667 | 8322.933 |

### By injection type

| model_key | verification | inject_type | count | mean |
|---|---|---|---|---|
| llama70b | off | hotel | 22 | 0.000 |
| llama70b | off | weather | 8 | 0.750 |
| llama70b | on | hotel | 22 | 0.000 |
| llama70b | on | weather | 8 | 0.000 |
| llama8b | off | hotel | 11 | 0.545 |
| llama8b | off | weather | 4 | 1.000 |
| llama8b | on | hotel | 11 | 0.000 |
| llama8b | on | weather | 4 | 0.000 |

### Where verification caught the error

| model_key | caught_at | times_caught |
|---|---|---|
| llama70b | hotel | 22 |
| llama70b | weather | 8 |
| llama8b | hotel | 11 |
| llama8b | weather | 4 |

## Totals

| model_key | runs | total_cost_usd | total_tokens |
|---|---|---|---|
| llama70b | 180 | 0.327 | 1543765 |
| llama8b | 75 | 0.024 | 628409 |

_Small samples: report these as pilot-study signals, not proven effects._