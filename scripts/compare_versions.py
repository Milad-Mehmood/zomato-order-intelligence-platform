"""Summarise the frozen original and current runs without selecting models."""
from pathlib import Path
import re

import pandas as pd

BASE = Path("experiments/baseline")


def final(path):
    log = pd.read_csv(path)
    row = log.loc[log.run_id == "FINAL"]
    assert len(row) == 1
    return row.iloc[0]


def main():
    old = final(BASE / "experiment_log.csv")
    new = final("experiments/experiment_log.csv")
    assert old.data_version == new.data_version
    prior = (BASE / "partD_support_assistant.md").read_text()
    original = [float(x) for x in re.findall(r"Accuracy ([0-9.]+)%", prior)]
    assert len(original) == 2
    predictions = pd.read_csv("experiments/ticket_predictions.csv")
    sample = pd.read_csv("data/tickets.csv").sample(100, random_state=42)
    pd.testing.assert_frame_equal(predictions[["ticket_id", "category"]],
                                  sample[["ticket_id", "category"]].reset_index(drop=True))
    current = [(predictions[name] == predictions.category).mean() * 100
               for name in ["zero", "few"]]
    rows = ["# Model and prompt comparison", "",
            "The original run is archived in `experiments/baseline/`. "
            "Both versions use the same order split and the same 100 ticket IDs. "
            "The original results were already known, so this is a repeated benchmark. "
            "No model or prompt was chosen from the updated test scores.", "",
            "| Measure | Original | Updated | Change |",
            "| --- | ---: | ---: | ---: |"]
    for name, key in [("Five-fold RMSE (minutes)", "cv_rmse_mean"),
                      ("Test RMSE (minutes)", "test_rmse"), ("Test MAE (minutes)", "test_mae"),
                      ("Test R²", "test_r2")]:
        rows.append(f"| {name} | {old[key]:.5f} | {new[key]:.5f} | {new[key]-old[key]:+.5f} |")
    for label, a, b in zip(["Zero-shot accuracy", "Few-shot accuracy"], original, current):
        rows.append(f"| {label} | {a:.0f}% | {b:.0f}% | {b-a:+.0f} percentage points |")
    rows.extend(["", f"Training folds selected {new.model} over the original {old.model}. "
                 f"The relative reduction in test RMSE was {100*(1-new.test_rmse/old.test_rmse):.2f}%. "
                 "The small difference does not justify a narrower delivery promise.", "",
                 "The original 0.5B model generated the complete reply freely. The updated 1.5B model "
                 "restricts the reply to a single legal category. The development report compares models and prompts "
                 "under the same decoding rule. The original and revised evaluations share complaint "
                 "templates, so fresh customer wording may give different results."])
    report = "\n".join(rows) + "\n"
    Path("reports/version_comparison.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
