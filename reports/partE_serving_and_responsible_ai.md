# Part E · Serving, monitoring and responsible AI

## API and deployment

FastAPI loads both pipelines at startup. The first transformation carries the restaurant counts from training. Request validation rejects missing weather and invalid counts. The offline models can still impute incomplete historical orders. The API exposes a health check, model metadata, delivery estimates, risk flags and policy support. See docs/verification_log.md for the actual requests, error checks and timings.

## Release checks

Reject a release if a training feature is constant, its dimension changes, a transformed value is missing, the target is malformed or a model misses the quality or output checks. The configurable 5% minority floor allows a naturally rare cancellation rate near 6.5% and can still catch an unexpected loss of labels. A deliberately constant item count tests the rejection path.

## Monitoring

Each worker tracks request and error counts, the flagged fraction among the last 100 successful cancellation requests, and latency percentiles from up to 10,000 calls. Middleware time includes validation and inference but excludes network transit. P99 reveals the slow requests hidden by the average. Logs retain only outcomes and operational metadata. ETA confidence is the validation fraction within ten minutes, shared by all requests. Classification confidence is the model score assigned to the selected class and is uncalibrated. Support decisions and invalid submissions have no numerical confidence. The sequential test does not estimate capacity under concurrent load.

### Reading the logs

The risk score helps rank orders for follow-up. The calibration table in `reports/partB_calibration.md` shows why a score of 0.65 should never be described to a customer as a 65% chance of cancellation. Among 181 orders scoring from 0.60 to below 0.70, only 12.15% were cancelled. The logged confidence for an unflagged order is one minus the score and inherits the same limitation.

A single worker serialises local language generation to bound memory use. The metrics lock protects log writes, counters and rolling samples. Each snapshot copies the latency window before computing percentiles, so a percentile calculation cannot delay updates while holding that lock. Error records omit predictions and confidence. A policy refusal with HTTP 200 is a completed support decision.

Run the 200-call benchmark in isolation so other traffic cannot append unrelated entries to the log during verification. It alternates ETA and cancellation calls, checks every record against its API response and recomputes all three percentiles from the log. The separate four-thread test mixes valid predictions and invalid inputs to check accounting. A temporary log keeps synthetic gauge tests out of the benchmark. For multiple workers, aggregate metrics and log streams centrally before interpreting them as service-wide totals.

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

## Cancellation risk by city

A selection means the model scores the order at or above 0.59.
TPR measures the share of actual cancellations flagged. FPR measures the share of
completed orders flagged. AP is average precision over all score cutoffs.

| City | Orders | Positives | Selection | TPR | FPR | Precision | AP | INR per 1,000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Overall | 2392 | 157 | 0.18018 | 0.59873 | 0.15078 | 0.2181 | 0.34276 | 5273.82943 |
| Bengaluru | 518 | 33 | 0.17761 | 0.51515 | 0.15464 | 0.18478 | 0.21358 | 5878.37838 |
| Delhi | 450 | 25 | 0.16222 | 0.6 | 0.13647 | 0.20548 | 0.43171 | 4600.0 |
| Hyderabad | 426 | 29 | 0.17606 | 0.65517 | 0.14106 | 0.25333 | 0.34091 | 4788.73239 |
| Mumbai | 525 | 29 | 0.2019 | 0.68966 | 0.17339 | 0.18868 | 0.36491 | 4514.28571 |
| Pune | 473 | 41 | 0.1797 | 0.56098 | 0.14352 | 0.27059 | 0.44385 | 6532.76956 |

* Demographic parity difference (maximum minus minimum selection rate) = 0.03968.
* Equal opportunity difference (maximum minus minimum TPR) = 0.17450.
* Selection ratio (Delhi divided by Mumbai) = 0.80346.
  The 0.80 screening rule does not trigger an alert.

With just 25–41 actual cancellations per city,
one more correctly flagged cancellation in Delhi would change that
city's TPR by 4.00 percentage points. The selection ratio
alone cannot establish fair treatment. City also cannot stand in for all demographic groups.

Before changing outreach, compare recall across cities on a larger labelled sample.
If a gap persists, pilot reweighting the training examples for cities with poorer recall.
Measure extra false alerts and staff time alongside the change in recall.

## Human oversight

The lower cutoff minimises out-of-fold training cost. To reserve calls for higher
scores, the second cutoff minimises the same cost among thresholds at least 0.10
above the first. This spacing is an operational assumption. Neither cutoff uses
the test labels. The table shows orders in each band. The high band gives the maximum number of calls because the data contain no customer replies.

| Score p | Action | Test orders | Orders per 1,000 | Error costs in test sample | INR per 1,000 |
| --- | --- | --- | --- | --- | --- |
| p < 0.59 | No action | 1961 | 819.82 | 63 missed cancellations × INR 120 | 3160.54 |
| 0.59 ≤ p < 0.69 | Proactive confirmation message | 187 | 78.18 | 165 unnecessary messages × INR 15 | 1034.70 |
| p ≥ 0.69 | Confirmation message, then a human support call if unanswered | 244 | 102.01 | 172 false flags × INR 15 | 1078.60 |

Total estimated error cost is INR 5273.83 per 1,000 orders. The exercise assigns
INR 15 to each false flag and INR 120 to each missed cancellation. The same proxy
applies to unnecessary messages and calls here because separate channel costs
are unavailable. I would first send a confirmation message. For a high-risk order,
I would have a support agent call only if the customer did not respond. I would
never cancel an order automatically because the model could be wrong.

The cost calculation counts each false flag once. A pilot would need to measure
response rates and the actual cost of messages and follow-up calls.

## Privacy inventory

These are synthetic examples. Direct identifiers here resolve to a specific
account, partner or transaction via an operational lookup. Quasi-identifiers
can narrow matches when combined with external information. Ticket text can
also contain direct identifiers in production, so treat incoming text as
sensitive even though these examples are templated. Public policy keys and
generic evaluation questions identify no customer.

| Generator output | Column or key | Classification |
| --- | --- | --- |
| restaurants.csv | restaurant_id | Direct identifier |
| restaurants.csv | cuisine | Quasi-identifier |
| restaurants.csv | rating | Quasi-identifier |
| restaurants.csv | avg_prep_min | Quasi-identifier |
| restaurants.csv | price_tier | Quasi-identifier |
| customers.csv | customer_id | Direct identifier |
| customers.csv | city | Quasi-identifier |
| customers.csv | monthly_orders | Quasi-identifier |
| customers.csv | avg_order_value_inr | Quasi-identifier |
| customers.csv | promo_share | Quasi-identifier |
| customers.csv | late_night_share | Quasi-identifier |
| orders.csv | order_id | Direct identifier |
| orders.csv | customer_id | Direct identifier |
| orders.csv | restaurant_id | Direct identifier |
| orders.csv | order_ts | Quasi-identifier |
| orders.csv | city | Quasi-identifier |
| orders.csv | items | Quasi-identifier |
| orders.csv | order_value_inr | Quasi-identifier |
| orders.csv | distance_km | Quasi-identifier |
| orders.csv | prep_time_min | Quasi-identifier |
| orders.csv | rider_load | Quasi-identifier |
| orders.csv | weather | Non-identifying |
| orders.csv | payment_mode | Quasi-identifier |
| orders.csv | promo_used | Non-identifying |
| orders.csv | delivery_time_min | Quasi-identifier |
| orders.csv | cancelled | Non-identifying |
| orders.csv | refund_issued | Non-identifying |
| anomaly_truth.csv | order_id | Direct identifier |
| interactions.csv | user_id | Direct identifier |
| interactions.csv | restaurant_id | Direct identifier |
| interactions.csv | rating | Non-identifying |
| tickets.csv | ticket_id | Direct identifier |
| tickets.csv | text | Quasi-identifier |
| tickets.csv | category | Non-identifying |
| help_center.json | doc_id | Non-identifying |
| help_center.json | text | Non-identifying |
| golden_set.json | expected_doc_id | Non-identifying |
| golden_set.json | question | Non-identifying |

The split files inherit the orders classifications. The additional outlier flag
is a quasi-identifier because it singles out a small group of unusual baskets.
The out-of-scope evaluation questions are generic, non-identifying text.

Pseudonymisation replaces identifiers with tokens that can still be linked
back using separate information. Anonymisation makes identification by
reasonably available means infeasible.

Exclude identifiers entirely from prediction logs, including stable pseudonyms.
Latency, error counts and flag rates need no cross-request identity. A stable
token would allow activity histories to be reconstructed. Limit access to
timestamps and scores because combinations may still be linkable to other records.
