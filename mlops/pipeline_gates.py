"""Offline release checks against the frozen Part A split and Part B models."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.features import RAW_FEATURES


def data_gate(train, pipelines, min_share=0.05):
    issues = []
    details = []
    target = train["cancelled"]
    if set(target.unique()) != {0, 1}:
        issues.append("cancelled must contain both binary labels and nothing else")
    minority = target.value_counts(normalize=True).min()
    if not np.isfinite(minority) or minority < min_share:
        issues.append(f"minority share {minority:.3%} below {min_share:.3%}")
    details.append(f"minority share {minority:.3%} (minimum {min_share:.3%})")

    for name, pipeline in pipelines.items():
        values = pipeline[:2].transform(train[RAW_FEATURES])
        if hasattr(values, "toarray"):
            values = values.toarray()
        # Linear models omit one reference level for each of five categories.
        encoder = pipeline[1].named_transformers_["cat"]["encode"]
        expected = 30 if encoder.drop == "first" else 35
        details.append(f"{name} features {values.shape[1]}/{expected}")
        if values.shape[1] != expected or pipeline[-1].n_features_in_ != expected:
            issues.append(f"{name} feature count mismatch")
        if not np.isfinite(values).all():
            issues.append(f"{name} missing or non-finite value after imputation")
        names = pipeline[1].get_feature_names_out()
        constants = names[np.ptp(values, axis=0) == 0]
        if len(constants):
            issues.append(f"{name} constant features: {', '.join(constants)}")
    return not issues, issues or details


def model_gate(train, test, eta, probability):
    issues = []
    actual = test.delivery_time_min.to_numpy()
    baseline = np.sqrt(np.mean((actual - train.delivery_time_min.mean()) ** 2))
    rmse = np.sqrt(np.mean((actual - eta) ** 2))
    if not np.isfinite(rmse) or rmse > 0.7 * baseline:
        issues.append(f"ETA RMSE {rmse:.5f} must be at most {0.7 * baseline:.5f}")
    if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
        issues.append("non-finite or out-of-range cancellation probabilities")
        return False, issues
    ap = average_precision_score(test.cancelled, probability)
    required = 2 * test.cancelled.mean()
    if not np.isfinite(ap) or ap < required:
        issues.append(f"PR-AUC {ap:.5f} below {required:.5f}")
    return not issues, issues or [
        f"ETA RMSE {rmse:.5f} (baseline {baseline:.5f}, limit {0.7 * baseline:.5f})",
        f"PR-AUC {ap:.5f} (minimum {required:.5f}), probabilities finite",
    ]


def output_gate(eta, labels):
    issues = []
    if not np.isin(labels, [0, 1]).all():
        issues.append("non-binary cancellation label")
    if not np.isfinite(eta).all() or np.any(eta <= 0):
        issues.append("ETA must be finite and positive")
    return not issues, issues or [f"{len(eta)} positive ETAs and binary cancellation labels"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fail-demo", action="store_true")
    parser.add_argument("--min-share", type=float, default=0.05)
    args = parser.parse_args()
    if not 0 <= args.min_share <= 0.5:
        parser.error("minority share must be between 0 and 0.5")
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    if args.fail_demo:
        print("Failure demo: forcing items to 1 in memory only")
        train = train.assign(items=1)
    pipelines = {k: joblib.load(f"models/{k}_pipeline.joblib") for k in ("eta", "cancel")}
    threshold = json.loads(Path("models/cancel_threshold.json").read_text())["threshold"]
    eta = pipelines["eta"].predict(test[RAW_FEATURES])
    prob = pipelines["cancel"].predict_proba(test[RAW_FEATURES])[:, 1]
    results = {
        "Data quality": data_gate(train, pipelines, args.min_share),
        "Model": model_gate(train, test, eta, prob),
        "Output": output_gate(eta, (prob >= threshold).astype(int)),
    }
    for name, (passed, reasons) in results.items():
        print(name, "PASS" if passed else "FAIL", " | ".join(reasons))
    return 0 if all(passed for passed, _ in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
