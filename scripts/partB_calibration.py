"""Read-only calibration audit of the locked Stage 2 classifier."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from src.features import RAW_FEATURES


def main():
    test = pd.read_csv("data/test.csv")
    pipeline = joblib.load("models/cancel_pipeline.joblib")
    policy = json.loads(Path("models/cancel_threshold.json").read_text())
    scores = pipeline.predict_proba(test[RAW_FEATURES])[:, 1]
    y = test.cancelled.to_numpy()
    assert np.all((scores >= 0) & (scores <= 1))
    brier = brier_score_loss(y, scores)
    np.testing.assert_allclose(brier, np.mean((scores - y) ** 2))

    # The last bin includes exactly 1. Empty bins carry no weight.
    bins = np.minimum((scores * 10).astype(int), 9)
    rows = []
    error = 0.0
    for i in range(10):
        mask = bins == i
        n = int(mask.sum())
        label = f"[{i / 10:.1f}, {(i + 1) / 10:.1f}" + ("]" if i == 9 else ")")
        if n:
            predicted = scores[mask].mean(dtype=float)
            observed = y[mask].mean()
            error += n * abs(predicted - observed) / len(y)
            rows.append(f"| {label} | {n} | {predicted:.4f} | {observed:.4f} |")
        else:
            rows.append(f"| {label} | 0 | — | — |")
    summary = f"Brier score {brier:.5f}, ten-bin expected calibration error {error:.5f}"
    report = f"""# Can the cancellation score be read as a probability?

The fixed {policy['model']} pipeline scored {len(y):,} test orders. Its mean score was
{scores.mean():.2%}, against an observed cancellation rate of {y.mean():.2%}.
The difference was {100 * (scores.mean() - y.mean()):+.2f} percentage points.

**{summary}.** The Brier score averages squared errors against binary outcomes.
Expected calibration error averages the absolute gap in each bin, weighted by its
share of orders. Lower values are better for both. Small bins give noisy estimates.

| Score interval | Orders | Mean score | Cancellation rate |
| --- | ---: | ---: | ---: |
{chr(10).join(rows)}

Positive-class weighting increased the influence of cancellations during training.
Use the score to prioritise contacts at the locked threshold of {policy['threshold']:.2f}.
Avoid quoting it as an individual customer's chance of cancellation.

This diagnostic uses test outcomes for reporting only. Do not tune the threshold
or fit a calibrator on these rows. A future calibration study should use separate
training-fold predictions and evaluate on a fresh holdout.
"""
    Path("reports/partB_calibration.md").write_text(report)
    print(report)
    print(summary)


if __name__ == "__main__":
    main()
