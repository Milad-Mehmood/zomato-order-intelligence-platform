# Can the cancellation score be read as a probability?

The fixed XGBoost pipeline scored 2,392 test orders. Its mean score was
36.17%, against an observed cancellation rate of 6.56%.
The difference was +29.61 percentage points.

**Brier score 0.16242, ten-bin expected calibration error 0.29620.** The Brier score averages squared errors against binary outcomes.
Expected calibration error averages the absolute gap in each bin, weighted by its
share of orders. Lower values are better for both. Small bins give noisy estimates.

| Score interval | Orders | Mean score | Cancellation rate |
| --- | ---: | ---: | ---: |
| [0.0, 0.1) | 175 | 0.0742 | 0.0171 |
| [0.1, 0.2) | 489 | 0.1520 | 0.0082 |
| [0.2, 0.3) | 490 | 0.2505 | 0.0286 |
| [0.3, 0.4) | 344 | 0.3477 | 0.0407 |
| [0.4, 0.5) | 276 | 0.4479 | 0.0435 |
| [0.5, 0.6) | 209 | 0.5460 | 0.0909 |
| [0.6, 0.7) | 181 | 0.6466 | 0.1215 |
| [0.7, 0.8) | 136 | 0.7523 | 0.2132 |
| [0.8, 0.9) | 78 | 0.8415 | 0.3462 |
| [0.9, 1.0] | 14 | 0.9182 | 0.9286 |

Positive-class weighting increased the influence of cancellations during training.
Use the score to prioritise contacts at the locked threshold of 0.59.
Avoid quoting it as an individual customer's chance of cancellation.

This diagnostic uses test outcomes for reporting only. Do not tune the threshold
or fit a calibrator on these rows. A future calibration study should use separate
training-fold predictions and evaluate on a fresh holdout.
