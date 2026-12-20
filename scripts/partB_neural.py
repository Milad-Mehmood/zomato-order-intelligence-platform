"""Compare the PyTorch challenger against the saved Stage 2 model."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from src.features import RAW_FEATURES
from src.neural import evaluate, parameter_count, train

CHECKPOINT = Path("models/cancel_mlp.pt")
REPORT = Path("reports/partB_neural_challenger.md")


def inputs(pipeline, frame):
    values = pipeline[:2].transform(frame[RAW_FEATURES])
    if hasattr(values, "toarray"):
        values = values.toarray()
    result = torch.tensor(values, dtype=torch.float32)
    assert torch.isfinite(result).all()
    return result


def cost(labels, probabilities, threshold):
    flagged = probabilities >= threshold
    fn = np.count_nonzero((labels == 1) & ~flagged)
    fp = np.count_nonzero((labels == 0) & flagged)
    return (120 * fn + 15 * fp) * 1000 / len(labels)


def test_row(name, y, prob, threshold):
    flags = prob >= threshold
    return (f"| {name} | {threshold:.2f} | {average_precision_score(y, prob):.5f} "
            f"| {recall_score(y, flags):.5f} | {precision_score(y, flags, zero_division=0):.5f} "
            f"| {cost(y, prob, threshold):,.2f} |")


def main():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    pipeline = joblib.load("models/cancel_pipeline.joblib")
    choice = json.loads(Path("models/cancel_threshold.json").read_text())
    orders = pd.read_csv("data/train.csv")
    fit, val = train_test_split(orders, test_size=0.2, random_state=42,
                                stratify=orders["cancelled"])
    x_fit, x_val = inputs(pipeline, fit), inputs(pipeline, val)
    y_fit = torch.tensor(fit.cancelled.to_numpy(), dtype=torch.float32)
    y_val = torch.tensor(val.cancelled.to_numpy(), dtype=torch.float32)
    model, history, best, delta = train(x_fit, y_fit, x_val, y_val, CHECKPOINT)
    assert CHECKPOINT.stat().st_size < 25_000_000
    val_prob = evaluate(model, x_val).sigmoid().numpy()
    thresholds = np.arange(5, 96) / 100
    costs = [cost(y_val.numpy(), val_prob, t) for t in thresholds]
    threshold = thresholds[np.argmin(costs)]

    # No test order is loaded until both models and thresholds are fixed.
    test = pd.read_csv("data/test.csv")
    labels = test.cancelled.to_numpy()
    base_prob = pipeline.predict_proba(test[RAW_FEATURES])[:, 1]
    mlp_prob = evaluate(model, inputs(pipeline, test)).sigmoid().numpy()
    comparison = [
        test_row(choice["model"], labels, base_prob, choice["threshold"]),
        test_row("PyTorch MLP", labels, mlp_prob, threshold),
    ]
    width = x_fit.shape[1]
    count = sum(p.numel() for p in model.parameters())
    reason = "eight epochs without an improvement" if len(history) - best >= 8 else "the 60-epoch cap"
    rows = [
        "# Cancellation risk · neural challenger",
        "",
        f"The stratified split (seed 42) gives {len(fit):,} fitting and {len(val):,} validation orders. "
        "The feature and preprocessing steps are frozen from Stage 2. Their unsupervised statistics "
        "therefore include the validation inputs, but no test orders.",
        "",
        "## Architecture and training",
        "",
        f"The {width} inputs feed layers of 64 and 32 units, each with batch normalisation "
        "before ReLU. A single linear output gives the logit. Linear weights use He initialisation.",
        "",
        f"Linear weights and biases plus batch norm scale and shift give "
        f"({width} + 1) × 64 + (64 + 1) × 32 + 33 + 2 × (64 + 32) = {parameter_count(width):,}. "
        f"PyTorch counted {count:,} trainable parameters. The equality assertion passed.",
        "",
        f"Adam minimises weighted binary cross-entropy with logits in shuffled batches of 256. "
        f"The positive weight is {int((y_fit == 0).sum())}/{int(y_fit.sum())} "
        f"= {float((y_fit == 0).sum() / y_fit.sum()):.5f}. "
        "ReduceLROnPlateau halves the learning rate after three unimproved validation scores. "
        "PR-AUC uses average precision. The table shows the learning rate used during each epoch.",
        "",
        "| Epoch | Training loss | Validation PR-AUC | Learning rate |",
        "|---:|---:|---:|---:|",
        *[f"| {i} | {loss:.6f} | {ap:.6f} | {lr:.8g} |" for i, loss, ap, lr in history],
        "",
        f"Epoch {best} had the highest validation PR-AUC. Training stopped at epoch {len(history)} "
        f"after {reason}. Reloading the best weights in a new network changed validation logits "
        f"by at most {delta:.3g} (assertion passed at 1e-6).",
        "",
        "## Held-out comparison",
        "",
        "Each model uses its own minimum-cost threshold from 0.05 through 0.95 in steps of 0.01. "
        "A score at or above the threshold triggers a flag. Costs are INR 120 per missed cancellation "
        "and INR 15 per false alarm. Stage 2 uses out-of-fold scores. The network uses the validation "
        f"set, choosing {threshold:.2f} at INR {min(costs):,.2f} per 1,000. "
        "The weighted network scores should not be read as calibrated probabilities.",
        "",
        f"Both rows cover the same {len(test):,} test orders.",
        "",
        "| Model | Threshold | PR-AUC | Recall | Precision | INR per 1,000 |",
        "|---|---:|---:|---:|---:|---:|",
        *comparison,
        "",
    ]
    # Preserve the author's recommendation when reproducing the numerical tables.
    heading = "## Serving recommendation"
    if REPORT.exists() and heading in REPORT.read_text():
        rows.extend([heading + REPORT.read_text().split(heading, 1)[1]])
    REPORT.write_text("\n".join(rows))
    print("\n".join(rows))


if __name__ == "__main__":
    main()
