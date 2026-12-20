# Cancellation risk · XGBoost

## Intended use

Prioritise voluntary order confirmations. Flag orders at a score of
0.59 or above, selected on training out-of-fold cost.
Only human reviewers may decide whether to intervene further.
The training set contains 626 cancellations.

## Data and scope

The synthetic January–April 2026 orders cover five Indian cities.
The split stratified on cancellation with seed 42. Training used 9,568
orders and evaluation used the same 2,392 held-out orders for both pipelines.
The split is random, so users may occur on both sides and these results cannot
establish future performance.

Request fields are restaurant_id, order_ts, city, items, order_value_inr, distance_km, rider_load, weather, payment_mode, promo_used. Restaurant metadata supplies historical
mean preparation time. The implementation assumes a current rider-load snapshot
is available when scoring. Actual preparation time and refunds are excluded.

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

## Limitations and ethical considerations

The score ranks risk and may be poorly calibrated after imbalance handling.
Costs assume fixed penalties, and the synthetic data contain no evidence
that contacting a customer prevents cancellation. Avoid repeated unsolicited
contact and honour opt-outs. Never deny service on a score alone.
