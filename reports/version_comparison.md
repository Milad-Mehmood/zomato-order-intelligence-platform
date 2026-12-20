# Model and prompt comparison

The original run is archived in `experiments/baseline/`. Both versions use the same order split and the same 100 ticket IDs. The original results were already known, so this is a repeated benchmark. No model or prompt was chosen from the updated test scores.

| Measure | Original | Updated | Change |
| --- | ---: | ---: | ---: |
| Five-fold RMSE (minutes) | 5.41402 | 5.38644 | -0.02758 |
| Test RMSE (minutes) | 5.58199 | 5.55610 | -0.02589 |
| Test MAE (minutes) | 4.15063 | 4.14621 | -0.00442 |
| Test R² | 0.85676 | 0.85809 | +0.00133 |
| Zero-shot accuracy | 54% | 100% | +46 percentage points |
| Few-shot accuracy | 88% | 100% | +12 percentage points |

Training folds selected Ridge over the original Lasso. The relative reduction in test RMSE was 0.46%. The small difference does not justify a narrower delivery promise.

The original 0.5B model generated the complete reply freely. The updated 1.5B model restricts the reply to a single legal category. The development report compares models and prompts under the same decoding rule. The original and revised evaluations share complaint templates, so fresh customer wording may give different results.
