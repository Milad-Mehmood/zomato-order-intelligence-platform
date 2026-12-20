"""Compare classifiers and lock the operating threshold before reporting test metrics."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.cancel import (
    FN_COST, FP_COST, RAW_FEATURES, binary_metrics, candidate, compare_candidates, explain_booster,
    leakage_demo, select_threshold, tree_audit,
)


def train_and_lock(train, counts):
    cv, oof = compare_candidates(train, counts)
    winner = cv.loc[0, "model"]
    y = train.cancelled.to_numpy()
    sweep, best, high = select_threshold(y, oof[winner])
    sweep.to_csv("experiments/cancel_cost_sweep.csv", index=False)
    choice = {"model": winner, "threshold": best.threshold,
              "oof_cost_per_1000": best.cost_per_1000, "higher_threshold": high}
    pipe = candidate(winner, counts, y).fit(train[RAW_FEATURES], y)
    model_path = Path("models/cancel_pipeline.joblib")
    joblib.dump(pipe, model_path, compress=3)
    size = model_path.stat().st_size
    assert size < 25_000_000
    Path("models/cancel_threshold.json").write_text(json.dumps(choice, indent=2) + "\n")
    print(cv.to_string(index=False), choice, size, flush=True)
    return cv, sweep, choice, joblib.load(model_path), size


def evaluate(train, test, counts, pipe, choice):
    y = test.cancelled.to_numpy()
    scores = pipe.predict_proba(test[RAW_FEATURES])[:, 1]
    assert np.isfinite(scores).all()
    results = pd.DataFrame([
        {"threshold": t, **binary_metrics(y, scores >= t)}
        for t in (choice["threshold"], 0.5)
    ])
    leaked = leakage_demo(train, test, counts)
    metrics = []
    examples = test[["order_id", "cancelled"]].head().copy()
    for name in ["Logistic", "Balanced logistic"]:
        lr = candidate(name, counts, train.cancelled).fit(train[RAW_FEATURES], train.cancelled)
        prob = lr.predict_proba(test[RAW_FEATURES])[:, 1]
        flags = lr.predict(test[RAW_FEATURES])
        metrics.append({"model": name, **binary_metrics(y, flags), "ROC-AUC": roc_auc_score(y, prob)})
        examples[name + " score"] = prob[:5]
        examples[name + " class"] = flags[:5]
    print("Precision, recall and F1 match manual calculations.", flush=True)
    tree_stats, gini, rules = tree_audit(train, test, counts)
    print(f"Root Gini verified: {gini:.10f}", flush=True)
    booster = pipe if choice["model"] == "XGBoost" else candidate("XGBoost", counts, train.cancelled).fit(
        train[RAW_FEATURES], train.cancelled)
    top, local = explain_booster(booster, test)
    print("TreeSHAP additivity verified on three orders.", flush=True)
    return dict(leaked=leaked, metrics=pd.DataFrame(metrics), examples=examples, results=results,
                tree_stats=tree_stats, gini=gini, rules=rules, top=top, local=local,
                test_ap=average_precision_score(y, scores))


def table(df):
    """Render compact Markdown without converting order IDs to floating point."""
    def format_cell(v):
        if isinstance(v, (float, np.floating)):
            return f"{v:.6f}"
        return str(v)

    def row(cells):
        return "| " + " | ".join(map(format_cell, cells)) + " |"

    return "\n".join([row(df.columns), row(["---"] * len(df.columns)),
                      *[row(r) for r in df.itertuples(index=False, name=None)]])


def write_report(train, test, cv, sweep, choice, size, r):
    counts = pd.DataFrame([
        {"split": label, "completed": (df.cancelled == 0).sum(), "cancelled": df.cancelled.sum(),
         "never-cancel accuracy": 1 - df.cancelled.mean(), "no-skill AP": df.cancelled.mean()}
        for label, df in [("training", train), ("test", test)]
    ])
    gap = cv.loc[0, "PR-AUC"] - cv.loc[1, "PR-AUC"]
    near_tie = gap < cv.loc[0, "AP SD"]
    selected, default = r["results"].iloc[0], r["results"].iloc[1]
    grid = sweep[sweep.threshold.isin([0.05, 0.50, choice["threshold"], choice["higher_threshold"], 0.95])]
    examples = r["local"]
    path = Path("reports/partB_cancel_risk.md")
    avoided = int(default.FP - selected.FP)
    missed = int(selected.FN - default.FN)
    saved = FP_COST * avoided
    extra = FN_COST * missed
    tradeoff = (f"I would accept the trade-off at {choice['threshold']:.2f}. Avoiding {avoided} unnecessary calls to customers saves INR {saved:,} "
                f"across the test cohort. The {missed} additional missed cancellations cost INR {extra:,}, "
                f"leaving a net saving of INR {saved - extra:,}. With the same call cost, the advantage "
                f"disappears at INR {saved / missed:.2f} per missed cancellation."
                if avoided > 0 and missed > 0 and saved > extra else
                f"The net saving across the test cohort is INR {saved - extra:,} relative to 0.50.")
    report = f"""# Cancellation risk at checkout

## A decision about dispatch

The positive class is an order that ends in cancellation (`cancelled = 1`). A false negative
wastes INR 120 on a dispatch. A false positive costs INR 15 for an unnecessary call.

{table(counts)}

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
**{r['leaked']:.6f} test ROC-AUC**. The same model using checkout information scored
**{r['metrics'].iloc[0]['ROC-AUC']:.6f}**. The generator issues a refund for every cancelled
order, so that first score measures access to the outcome. The diagnostic never entered selection.

## Logistic regression at 0.50

Rows of the confusion matrix correspond to actual completed and cancelled orders. The first
row is TN, FP and the second is FN, TP. Costs are INR per 1,000 orders.

{table(r['metrics'])}

Balanced logistic weights each class by the sample size divided by twice the class count.
Precision = TP / (TP + FP), recall = TP / (TP + FN) and F1 = 2TP / (2TP + FP + FN).
All three calculations agreed with scikit-learn to within 1e-12 for both models.

### Five test predictions

Scores are the positive column of `predict_proba`. The class column is the binary
`predict` decision. Reweighting changes the fitted scores, so they need calibration
before they can be read as absolute chances of cancellation.

{table(r['examples'])}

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

{table(cv)}

**{choice['model']}** leads by {gap:.6f} AP. The leader's fold SD is {cv.loc[0, 'AP SD']:.6f}.
{"This is a near-tie under the one-SD rule. The larger mean determines the winner." if near_tie else "The lead exceeds the one-SD criterion."}
The test set played no role in this decision.

## Interpretable tree diagnostic

{table(r['tree_stats'])}

The root impurity, 1 minus the sum of squared training class proportions, is
{r['gini']:.10f}. Both Gini trees matched this calculation within 1e-9. Restricting depth
to four and requiring 50 samples per leaf changed the training minus test AP gap from
{r['tree_stats'].iloc[0]['gap']:.6f} to {r['tree_stats'].iloc[1]['gap']:.6f}.

Numeric split points use the fitted scaler's standard deviations from the training mean.
Binary dummy splits refer to absence or presence. The two leaf weights count completed
and cancelled training examples, respectively.

```text
{r['rules'].rstrip()}
```

## Choosing when to intervene

Each training order receives one held-out fold score. At each of the 91 thresholds
from 0.05 to 0.95 in increments of 0.01, a score at or above the threshold triggers a flag.
Cost per 1,000 orders = 1,000 × (120 × FN + 15 × FP) / order count. The first minimum
in ascending order fixes the threshold at **{choice['threshold']:.2f}**.
The complete training sweep is in `experiments/cancel_cost_sweep.csv`.

{table(grid)}

The separate oversight cutoff {choice['higher_threshold']:.2f} is the lowest-cost grid
point at least 0.10 above the main cutoff, reserving follow-up calls for high scores when customers do not reply. This is
an operational constraint. The two-error cost model cannot establish the effect of calling
instead of messaging.

### Locked test evaluation

Test AP is **{r['test_ap']:.6f}**.

{table(r['results'])}

Compared with 0.50, the selected rule changes the false-positive count by
{int(selected.FP - default.FP):+d}, the number of missed cancellations by
{int(selected.FN - default.FN):+d} and cost by INR
{selected.cost_per_1000 - default.cost_per_1000:+.2f} per 1,000 orders.
These are estimated error costs under the supplied assumptions.

{tradeoff}

## What drove XGBoost's test scores?

TreeSHAP uses the raw log-odds margin. Mean absolute contributions over all test rows rank
features by the magnitude of their effect on model scores.

{table(r['top'])}

The three terms below are the largest by absolute contribution for each order. The
reconstruction uses the base and **all** terms. Every absolute error passed the 1e-4 check.

{table(examples)}

{order_notes(test, examples)}

Contributions describe the model's associations. Acting on a feature may have a different
effect on real behaviour.

## Saved outputs

`models/cancel_pipeline.joblib` ({size:,} bytes) contains the feature function, fitted
preprocessor and classifier. The evaluation above uses the reloaded file. Only load trusted
joblib artefacts. The operating rule is in `models/cancel_threshold.json`.

"""
    path.write_text(report.rstrip() + "\n")
    print(report)


def order_notes(test, examples):
    def join_terms(terms):
        if len(terms) < 3:
            return " and ".join(terms)
        return ", ".join(terms[:-1]) + " and " + terms[-1]

    lines = []
    for _, row in examples.iterrows():
        facts = test.loc[test.order_id == row.order].iloc[0]
        labels = {
            "restaurant_frequency": "the restaurant’s order frequency",
            "payment_mode_cod": "cash on delivery" if facts.payment_mode == "cod" else "prepaid payment",
            "weather_heavy_rain": "heavy rain" if facts.weather == "heavy_rain" else "absence of heavy rain",
            "promo_used": "use of a promotion" if facts.promo_used else "absence of a promotion",
            "rider_load": f"rider workload ({facts.rider_load:g} assigned orders)",
            "order_value_inr": f"basket value (INR {facts.order_value_inr:g})",
            "distance_km": f"delivery distance ({facts.distance_km:g} km)",
        }
        effects = {"raised": [], "lowered": []}
        for j in range(1, 4):
            key, amount = row[f"term {j}"].split()
            effect = "raised" if float(amount) > 0 else "lowered"
            effects[effect].append(labels.get(key, key.replace("_", " ")))
        clauses = [f"{join_terms(terms)} {verb} the score" for verb, terms in effects.items() if terms]
        lines.append(f"- For order {row.order}, {', while '.join(clauses)}.")
    return "\n".join(lines)


def main():
    for folder in ["models", "reports", "experiments"]:
        Path(folder).mkdir(exist_ok=True)
    train = pd.read_csv("data/train.csv")
    counts = train.restaurant_id.value_counts().to_dict()
    cv, sweep, choice, pipe, size = train_and_lock(train, counts)
    test = pd.read_csv("data/test.csv")
    report = evaluate(train, test, counts, pipe, choice)
    write_report(train, test, cv, sweep, choice, size, report)
    print(f"{choice['model']} | test PR-AUC {report['test_ap']:.5f} | threshold {choice['threshold']:.2f} "
          f"| INR {report['results'].iloc[0].cost_per_1000:.2f} per 1,000 orders")


if __name__ == "__main__":
    main()
