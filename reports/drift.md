## Input drift

The reference consists of 9,568 training orders. Both comparisons use 2,392 test orders.
The stress test adds 4 km to each observed distance and changes 414 weather readings to heavy rain, sampling from every other category including missing values with seed 42. The resulting share is 25.00%.

| Weather | Train | Test | Shifted |
| --- | --- | --- | --- |
| clear | 6566 | 1670 | 1353 |
| rain | 2053 | 492 | 400 |
| heavy_rain | 756 | 184 | 598 |
| missing | 193 | 46 | 41 |

Numeric comparisons exclude missing values. The two-sample Kolmogorov–Smirnov test uses the observed values. PSI uses training deciles, removing duplicate edges and extending the outer bins to capture extremes. Each zero share receives 0.0001 before taking logs. For binary promo usage only one bin remains, so PSI is always zero and the KS statistic is more informative. Weather uses the four categories above.

A PSI below 0.1 indicates no drift, 0.1 through 0.2 triggers monitoring and a value above 0.2 signals significant drift.

### Test against training

| Input | Usage | Bins | KS statistic | KS p-value | PSI | Flag |
| --- | --- | --- | --- | --- | --- | --- |
| items | model feature | 6 | 0.008048 | 0.99962 | 0.000744 | no drift |
| order_value_inr | model feature | 10 | 0.013273 | 0.88611 | 0.001676 | no drift |
| distance_km | model feature | 10 | 0.014177 | 0.84707 | 0.003085 | no drift |
| prep_time_min | not a model feature | 10 | 0.014361 | 0.83238 | 0.002971 | no drift |
| rider_load | model feature | 5 | 0.004769 | 1 | 0.000899 | no drift |
| promo_used | model feature | 1 | 0.008048 | 0.99962 | 0.000000 | no drift |
| weather | model feature | 4 | — | — | 0.000682 | no drift |

### Shifted test against training

| Input | Usage | Bins | KS statistic | KS p-value | PSI | Flag |
| --- | --- | --- | --- | --- | --- | --- |
| items | model feature | 6 | 0.008048 | 0.99962 | 0.000744 | no drift |
| order_value_inr | model feature | 10 | 0.013273 | 0.88611 | 0.001676 | no drift |
| distance_km | model feature | 10 | 0.617845 | 3.4091e-321 | 4.894525 | significant drift |
| prep_time_min | not a model feature | 10 | 0.014361 | 0.83238 | 0.002971 | no drift |
| rider_load | model feature | 5 | 0.004769 | 1 | 0.000899 | no drift |
| promo_used | model feature | 1 | 0.008048 | 0.99962 | 0.000000 | no drift |
| weather | model feature | 4 | — | — | 0.232559 | significant drift |

### Retraining rule

Investigate any significant drift for upstream collection errors and check recent labelled ETA errors and cancellation costs by segment. Retrain if significant drift persists across two weekly windows and either metric worsens, then promote the candidate only after it passes the release gates and improves on the current model on recent held-out orders.
