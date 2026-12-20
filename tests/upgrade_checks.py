"""Read-only paired comparison. No model downloads, training or test-set tuning."""
from hashlib import sha256
import json
from pathlib import Path
import re

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from src.features import RAW_FEATURES, build_features

BASE = Path("experiments/baseline")
LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def eta(archive, train, test):
    models = BASE if archive else Path("models")
    report = (BASE if archive else Path("reports")) / "partB_eta_model.md"
    log = pd.read_csv((BASE if archive else Path("experiments")) / "experiment_log.csv")
    assert log.data_version.eq(digest("data/train.csv")).all()
    mask = log.run_id.eq("FINAL")
    assert mask.sum() == 1 and log.run_id.is_unique
    metrics = ["test_rmse", "test_mae", "test_r2"]
    assert log.loc[~mask, metrics].isna().all().all()
    winner = log.loc[~mask].sort_values("cv_rmse_mean", kind="stable").iloc[0]
    final = log[mask].iloc[0]
    assert winner.run_id in final.notes
    for key in ["model", "params_json", "cv_rmse_mean", "cv_rmse_std", "val_rmse"]:
        assert winner[key] == final[key], key
    artifact = models / "eta_pipeline.joblib"
    version = digest(artifact)
    assert version in report.read_text()
    pipeline = joblib.load(artifact)
    assert pipeline[0].func is build_features
    assert pipeline[0].kw_args["freq_counts"] == train.restaurant_id.value_counts().to_dict()
    assert type(pipeline[-1]).__name__ == final.model
    for key, value in json.loads(final.params_json).items():
        assert pipeline[-1].get_params()[key] == value
    x = test[RAW_FEATURES]
    pred = pipeline.predict(x)
    # Neighbouring requests and post-outcome columns must not alter a prediction.
    indices = [0, 12, 61, 99, 170]
    alone = [pipeline.predict(x.iloc[[i]])[0] for i in indices]
    np.testing.assert_allclose(alone, pred[indices], atol=1e-9, rtol=0)
    changed = test.assign(cancelled=1-test.cancelled, delivery_time_min=-1, refund_issued=0)
    np.testing.assert_allclose(pipeline.predict(changed), pred, atol=1e-9, rtol=0)
    y = test.delivery_time_min
    observed = [root_mean_squared_error(y, pred), mean_absolute_error(y, pred), r2_score(y, pred)]
    np.testing.assert_allclose(observed, final[metrics].astype(float), atol=1e-9, rtol=0)
    confidence = json.loads((models / "eta_confidence.json").read_text())["within_10_min"]
    assert 0 <= confidence <= 1 and f"{confidence:.3%}" in report.read_text()
    print(artifact, version[:12], final.model, "CV RMSE", round(winner.cv_rmse_mean, 6),
          "test RMSE", round(observed[0], 6))
    return observed[0]


def triage(archive, sample):
    report = (BASE if archive else Path("reports")) / "partD_support_assistant.md"
    prompts = BASE if archive else Path("prompts")
    results = []
    for variant in ("zero", "few"):
        path = prompts / f"triage_{variant}_shot.txt"
        prompt = path.read_text()
        assert "{text}" in prompt
        examples = [line.split(" => ") for line in prompt.splitlines() if " => " in line]
        assert len(examples) == (6 if variant == "few" else 0)
        normalize = lambda s: " ".join(s.casefold().split())
        held_out = {normalize(text) for text in sample.text}
        assert all(normalize(text) not in held_out for text, _ in examples)
        if examples:
            assert sorted(json.loads(raw)["category"] for _, raw in examples) == sorted(LABELS)
        block = report.read_text().split(f"### {variant.title()}-shot", 1)[1].split("\n##", 1)[0]
        accuracy, invalid = re.search(r"Accuracy ([\d.]+)%\. Invalid outputs (\d+)/100", block).groups()
        table = block.split("| True / predicted |", 1)[1].splitlines()
        assert [s.strip() for s in table[0].strip("| ").split("|")] == LABELS
        rows = [[cell.strip() for cell in line.strip("| ").split("|")] for line in table[2:8]]
        assert [row[0] for row in rows] == LABELS
        matrix = np.array([row[1:] for row in rows], dtype=int)
        support = sample.category.value_counts().reindex(LABELS).to_numpy()
        assert matrix.shape == (6, 6) and (matrix >= 0).all()
        missing = support - matrix.sum(axis=1)
        assert (missing >= 0).all() and missing.sum() == int(invalid)
        if not archive:
            saved = pd.read_csv("experiments/ticket_predictions.csv")
            pd.testing.assert_frame_equal(saved[["ticket_id", "category"]],
                                          sample[["ticket_id", "category"]].reset_index(drop=True))
            assert saved[variant].isin(LABELS + ["invalid"]).all()
            assert (saved[variant] == "invalid").sum() == int(invalid)
            counts = pd.crosstab(saved.category, saved[variant])
            np.testing.assert_array_equal(matrix, counts.reindex(index=LABELS, columns=LABELS, fill_value=0))
        assert matrix.trace() == float(accuracy)  # 100 tickets
        results.append(int(matrix.trace()))
        print(path, digest(path)[:12], "correct", matrix.trace(), "invalid", invalid)
    return np.array(results)


def main():
    train, test = (pd.read_csv(f"data/{name}.csv") for name in ("train", "test"))
    assert set(train.order_id).isdisjoint(test.order_id)
    assert not {"cancelled", "delivery_time_min", "refund_issued", "order_id"} & set(RAW_FEATURES)
    assert digest("data/test.csv") == "c9b273b49aee6395abb4954a8c412ada18b5db92154db6dcb6a67ecde2bec858"
    assert digest("data/tickets.csv") == "ca8371669cdc407f30f6e829bd7e7332a3fbb8c3c09b239774764069d91449bc"
    assert digest(BASE / "eta_pipeline.joblib") == "fb4fdddc91d94b0d70c4e19bea2edc6d746ab418604fe0b1513b838f648557b1"
    assert digest(BASE / "partD_support_assistant.md") == "109b75dc63a3a0d33eae70fcd62a44b9965cbd28a396db90be59ec6a45384a8c"
    old, new = [eta(archive, train, test) for archive in (True, False)]
    sample = pd.read_csv("data/tickets.csv").sample(100, random_state=42)
    before, after = [triage(archive, sample) for archive in (True, False)]
    print(f"Current minus archived RMSE {new-old:+.6f} minutes")
    print("Current minus archived accuracy in percentage points (zero, few)", (after-before).tolist())
    print("Same evaluation cohorts. This comparison is not a fresh holdout.")


if __name__ == "__main__":
    main()
