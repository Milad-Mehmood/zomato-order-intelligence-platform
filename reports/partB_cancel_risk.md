# Cancellation risk at checkout

## A decision about dispatch

The positive class is an order that ends in cancellation (`cancelled = 1`). A false negative
wastes INR 120 on a dispatch. A false positive costs INR 15 for an unnecessary call.

| split | completed | cancelled | never-cancel accuracy | no-skill AP |
| --- | --- | --- | --- | --- |
| training | 8942 | 626 | 0.934574 | 0.065426 |
| test | 2235 | 157 | 0.934365 | 0.065635 |

A rule that always predicts completion gets high accuracy while missing every cancellation.
ROC-AUC can disguise the number of false alarms among many completed orders, so the ranking
metric here is PR-AUC measured by average precision (AP), which directly tracks the precision
achieved as recall increases.

## What is available at checkout?

| Field | Treatment | Reason |
| --- | --- | --- |
| order_id | Exclude | Transaction identifier |
| customer_id | Exclude | Personal identifier with no customer history engineered here |
| restaurant_id | Lookup only | Static restaurant attributes and frequency in the training split, with zero for unknown IDs |
| order_ts | Transform | Retain hour, peak and cyclical features |
| prep_time_min | Exclude | Actual kitchen duration is observed later. The restaurant's historical average is available. |
| rider_load | Include | Assume the dispatch service provides a live workload snapshot at checkout. Missing values use the training median. |
| cancelled | Target only | Final outcome |
| delivery_time_min | Exclude | Elapsed delivery time is unknown at checkout |
| refund_issued | Exclude | Post-outcome accounting event |
| is_value_outlier | Exclude | Audit flag derived in Part A. Keep the original amounts. |

A diagnostic logistic model with both refund and elapsed delivery information scored
**0.997911 test ROC-AUC**. The same model using checkout information scored
**0.805352**. The generator issues a refund for every cancelled
order, so that first score measures access to the outcome. The diagnostic never entered selection.

## Logistic regression at 0.50

Rows of the confusion matrix correspond to actual completed and cancelled orders. The first
row is TN, FP and the second is FN, TP. Costs are INR per 1,000 orders.

| model | TN | FP | FN | TP | precision | recall | F1 | cost_per_1000 | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic | 2229 | 6 | 144 | 13 | 0.684211 | 0.082803 | 0.147727 | 7261.705686 | 0.805352 |
| Balanced logistic | 1656 | 579 | 41 | 116 | 0.166906 | 0.738854 | 0.272300 | 5687.709030 | 0.807481 |

Balanced logistic weights each class by the sample size divided by twice the class count.
Precision = TP / (TP + FP), recall = TP / (TP + FN) and F1 = 2TP / (2TP + FP + FN).
All three calculations agreed with scikit-learn to within 1e-12 for both models.

### Five test predictions

Scores are the positive column of `predict_proba`. The class column is the binary
`predict` decision. Reweighting changes the fitted scores, so they need calibration
before they can be read as absolute chances of cancellation.

| order_id | cancelled | Logistic score | Logistic class | Balanced logistic score | Balanced logistic class |
| --- | --- | --- | --- | --- | --- |
| 100376 | 0 | 0.019346 | 0 | 0.189399 | 0 |
| 105045 | 0 | 0.206257 | 0 | 0.787609 | 1 |
| 105272 | 0 | 0.011092 | 0 | 0.130489 | 0 |
| 104708 | 0 | 0.007456 | 0 | 0.096083 | 0 |
| 101619 | 1 | 0.529921 | 1 | 0.938832 | 1 |

## Model selection

All candidates used the same five shuffled stratified training folds (seed 42) and
the same feature function as the ETA pipeline. The only shared statistic across folds
is the permitted target-free restaurant count from the full training set. Each fold
fits imputation, scaling and encoding on its training portion. Linear models drop one
dummy per category and trees keep every category. The imbalanced-learn pipeline applies
SMOTE after preprocessing only during fit. The forest uses balanced class weights,
and XGBoost derives the negative-to-positive weight ratio within each fit.

The table gives fold means at 0.50 for precision, recall and F1. Both AUCs use continuous
scores. AP SD is the population standard deviation across the five validation folds.

| model | precision | recall | F1 | PR-AUC | ROC-AUC | AP SD |
| --- | --- | --- | --- | --- | --- | --- |
| XGBoost | 0.166250 | 0.651759 | 0.264647 | 0.270868 | 0.780878 | 0.032835 |
| Logistic | 0.499610 | 0.047898 | 0.086888 | 0.263461 | 0.779886 | 0.034372 |
| SMOTE logistic | 0.155788 | 0.698159 | 0.254662 | 0.250148 | 0.775499 | 0.029965 |
| Balanced forest | 0.274783 | 0.340305 | 0.303313 | 0.250083 | 0.772905 | 0.031709 |
| Balanced logistic | 0.153080 | 0.686959 | 0.250277 | 0.249661 | 0.777450 | 0.029909 |

**XGBoost** leads by 0.007407 AP. The leader's fold SD is 0.032835.
This is a near-tie under the one-SD rule. The larger mean determines the winner.
The test set played no role in this decision.

## Interpretable tree diagnostic

| tree | train AP | test AP | gap | root Gini |
| --- | --- | --- | --- | --- |
| Full | 1.000000 | 0.080395 | 0.919605 | 0.122292 |
| Pruned | 0.203325 | 0.204139 | -0.000815 | 0.122292 |

The root impurity, 1 minus the sum of squared training class proportions, is
0.1222916096. Both Gini trees matched this calculation within 1e-9. Restricting depth
to four and requiring 50 samples per leaf changed the training minus test AP gap from
0.919605 to -0.000815.

Numeric split points use the fitted scaler's standard deviations from the training mean.
Binary dummy splits refer to absence or presence. The two leaf weights count completed
and cancelled training examples, respectively.

```text
|--- distance_km <= 1.52
|   |--- payment_mode_cod <= 0.50
|   |   |--- order_value_inr <= 0.02
|   |   |   |--- rider_load <= 0.36
|   |   |   |   |--- weights: [3617.00, 61.00] class: 0
|   |   |   |--- rider_load >  0.36
|   |   |   |   |--- weights: [1564.00, 82.00] class: 0
|   |   |--- order_value_inr >  0.02
|   |   |   |--- rider_load <= 1.07
|   |   |   |   |--- weights: [1423.00, 92.00] class: 0
|   |   |   |--- rider_load >  1.07
|   |   |   |   |--- weights: [220.00, 44.00] class: 0
|   |--- payment_mode_cod >  0.50
|   |   |--- rider_load <= 1.78
|   |   |   |--- order_value_inr <= 0.05
|   |   |   |   |--- weights: [1181.00, 102.00] class: 0
|   |   |   |--- order_value_inr >  0.05
|   |   |   |   |--- weights: [232.00, 64.00] class: 0
|   |   |--- rider_load >  1.78
|   |   |   |--- weights: [55.00, 37.00] class: 0
|--- distance_km >  1.52
|   |--- rider_load <= 0.36
|   |   |--- payment_mode_cod <= 0.50
|   |   |   |--- order_value_inr <= -0.00
|   |   |   |   |--- weights: [285.00, 22.00] class: 0
|   |   |   |--- order_value_inr >  -0.00
|   |   |   |   |--- weights: [104.00, 23.00] class: 0
|   |   |--- payment_mode_cod >  0.50
|   |   |   |--- weights: [75.00, 24.00] class: 0
|   |--- rider_load >  0.36
|   |   |--- order_value_inr <= -0.16
|   |   |   |--- avg_prep_min <= 0.05
|   |   |   |   |--- weights: [39.00, 11.00] class: 0
|   |   |   |--- avg_prep_min >  0.05
|   |   |   |   |--- weights: [44.00, 6.00] class: 0
|   |   |--- order_value_inr >  -0.16
|   |   |   |--- hour <= -0.76
|   |   |   |   |--- weights: [40.00, 13.00] class: 0
|   |   |   |--- hour >  -0.76
|   |   |   |   |--- weights: [63.00, 45.00] class: 0
```

## Choosing when to intervene

Each training order receives one held-out fold score. At each of the 91 thresholds
from 0.05 to 0.95 in increments of 0.01, a score at or above the threshold triggers a flag.
Cost per 1,000 orders = 1,000 × (120 × FN + 15 × FP) / order count. The first minimum
in ascending order fixes the threshold at **0.59**.
The complete training sweep is in `experiments/cancel_cost_sweep.csv`.

| threshold | TN | FP | FN | TP | precision | recall | F1 | cost_per_1000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.050000 | 98 | 8844 | 0 | 626 | 0.066103 | 1.000000 | 0.124010 | 13864.966555 |
| 0.500000 | 6893 | 2049 | 218 | 408 | 0.166056 | 0.651757 | 0.264677 | 5946.383779 |
| 0.590000 | 7677 | 1265 | 289 | 337 | 0.210362 | 0.538339 | 0.302513 | 5607.755017 |
| 0.690000 | 8308 | 634 | 391 | 235 | 0.270426 | 0.375399 | 0.314381 | 5897.784281 |
| 0.950000 | 8941 | 1 | 625 | 1 | 0.500000 | 0.001597 | 0.003185 | 7840.196488 |

The separate oversight cutoff 0.69 is the lowest-cost grid
point at least 0.10 above the main cutoff, reserving follow-up calls for high scores when customers do not reply. This is
an operational constraint. The two-error cost model cannot establish the effect of calling
instead of messaging.

### Locked test evaluation

Test AP is **0.342756**.

| threshold | TN | FP | FN | TP | precision | recall | F1 | cost_per_1000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.590000 | 1898 | 337 | 63 | 94 | 0.218097 | 0.598726 | 0.319728 | 5273.829431 |
| 0.500000 | 1727 | 508 | 47 | 110 | 0.177994 | 0.700637 | 0.283871 | 5543.478261 |

Compared with 0.50, the selected rule changes the false-positive count by
-171, the number of missed cancellations by
+16 and cost by INR
-269.65 per 1,000 orders.
These are estimated error costs under the supplied assumptions.

I would accept the trade-off at 0.59. Avoiding 171 unnecessary calls to customers saves INR 2,565 across the test cohort. The 16 additional missed cancellations cost INR 1,920, leaving a net saving of INR 645. With the same call cost, the advantage disappears at INR 160.31 per missed cancellation.

## What drove XGBoost's test scores?

TreeSHAP uses the raw log-odds margin. Mean absolute contributions over all test rows rank
features by the magnitude of their effect on model scores.

| feature | mean absolute SHAP |
| --- | --- |
| rider_load | 0.433796 |
| distance_km | 0.417605 |
| payment_mode_cod | 0.394727 |
| order_value_inr | 0.380267 |
| promo_used | 0.220828 |

The three terms below are the largest by absolute contribution for each order. The
reconstruction uses the base and **all** terms. Every absolute error passed the 1e-4 check.

| risk | order | score | base | margin | sum incl. base | absolute error | term 1 | term 2 | term 3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Highest | 107570 | 0.941731 | 0.000258 | 2.782644 | 2.782644 | 3.28e-07 | distance_km +0.7793 | weather_heavy_rain +0.7292 | payment_mode_cod +0.4979 |
| Median | 101525 | 0.311693 | 0.000258 | -0.792214 | -0.792214 | 3.25e-07 | payment_mode_cod +0.9842 | order_value_inr -0.6421 | distance_km -0.5893 |
| Lowest | 104266 | 0.023968 | 0.000258 | -3.706768 | -3.706768 | 5.86e-08 | rider_load -1.1333 | promo_used -0.8068 | restaurant_frequency -0.4795 |

- For order 107570, delivery distance (10.66 km), heavy rain and cash on delivery raised the score.
- For order 101525, cash on delivery raised the score, while basket value (INR 170) and delivery distance (0.86 km) lowered the score.
- For order 104266, rider workload (0 assigned orders), use of a promotion and the restaurant’s order frequency lowered the score.

Contributions describe the model's associations. Acting on a feature may have a different
effect on real behaviour.

## Saved outputs

`models/cancel_pipeline.joblib` (33,769 bytes) contains the feature function, fitted
preprocessor and classifier. The evaluation above uses the reloaded file. Only load trusted
joblib artefacts. The operating rule is in `models/cancel_threshold.json`.
