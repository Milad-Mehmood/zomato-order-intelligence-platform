"""Create the city audit, intervention estimates and model cards from locked pipelines."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_absolute_error, r2_score

from src.features import RAW_FEATURES


def table(headers, rows):
    def line(cells):
        return "| " + " | ".join(map(str, cells)) + " |"
    return "\n".join([line(headers), line(["---"] * len(headers)), *map(line, rows)])


def by_city(frame):
    yield "Overall", frame
    yield from frame.groupby("city", sort=True)


def city_metrics(test):
    records = []
    for name, group in by_city(test):
        actual = group.cancelled.eq(1)
        selected = group.flag
        tp = (actual & selected).sum()
        fp = (~actual & selected).sum()
        fn = (actual & ~selected).sum()
        records.append({
            "City": name, "Orders": len(group), "Positives": actual.sum(),
            "Selection": selected.mean(), "TPR": tp / actual.sum(),
            "FPR": fp / (~actual).sum(),
            "Precision": tp / selected.sum() if selected.any() else np.nan,
            "AP": average_precision_score(actual, group.score),
            "INR per 1,000": (120 * fn + 15 * fp) * 1000 / len(group),
        })
    return pd.DataFrame(records).set_index("City")


def fairness(metrics, threshold):
    cities = metrics.drop(index="Overall")
    assert len(cities) == 5
    selection = cities.Selection
    parity = selection.max() - selection.min()
    opportunity = cities.TPR.max() - cities.TPR.min()
    ratio = selection.min() / selection.max()
    status = "flags a disparity" if ratio < .8 else "does not trigger an alert"
    numeric = metrics.reset_index().round(5)
    return f"""## Cancellation risk by city

A selection means the model scores the order at or above {threshold:.2f}.
TPR measures the share of actual cancellations flagged. FPR measures the share of
completed orders flagged. AP is average precision over all score cutoffs.

{table(numeric.columns, numeric.itertuples(index=False, name=None))}

* Demographic parity difference (maximum minus minimum selection rate) = {parity:.5f}.
* Equal opportunity difference (maximum minus minimum TPR) = {opportunity:.5f}.
* Selection ratio ({selection.idxmin()} divided by {selection.idxmax()}) = {ratio:.5f}.
  The 0.80 screening rule {status}.

With just {cities.Positives.min()}–{cities.Positives.max()} actual cancellations per city,
one more correctly flagged cancellation in {cities.Positives.idxmin()} would change that
city's TPR by {100 / cities.Positives.min():.2f} percentage points. The selection ratio
alone cannot establish fair treatment. City also cannot stand in for all demographic groups.

Before changing outreach, compare recall across cities on a larger labelled sample.
If a gap persists, pilot reweighting the training examples for cities with poorer recall.
Measure extra false alerts and staff time alongside the change in recall."""


def oversight(test, choice):
    sweep = pd.read_csv("experiments/cancel_cost_sweep.csv")
    low, high = choice["threshold"], choice["higher_threshold"]
    assert low == sweep.loc[sweep.cost_per_1000.idxmin(), "threshold"]
    eligible = sweep[sweep.threshold >= round(low + 0.10, 2)]
    assert high == eligible.loc[eligible.cost_per_1000.idxmin(), "threshold"]
    assert 0 < low < high < 1
    policies = [
        (f"p < {low:.2f}", "No action", test.score < low, 1, 120, "missed cancellations"),
        (f"{low:.2f} ≤ p < {high:.2f}", "Proactive confirmation message",
         (test.score >= low) & (test.score < high), 0, 15, "unnecessary messages"),
        (f"p ≥ {high:.2f}", "Confirmation message, then a human support call if unanswered", test.score >= high, 0, 15, "false flags")
    ]
    rows, total, volume = [], 0, 0
    for band, action, mask, error_label, price, error in policies:
        count = mask.sum()
        errors = (mask & (test.cancelled == error_label)).sum()
        cost = errors * price * 1000 / len(test)
        rows.append([band, action, count, f"{count*1000/len(test):.2f}",
                     f"{errors} {error} × INR {price}", f"{cost:.2f}"])
        total += cost
        volume += count
    assert volume == len(test)
    assert np.isclose(total, city_metrics(test).loc["Overall", "INR per 1,000"])
    headers = ["Score p", "Action", "Test orders", "Orders per 1,000",
               "Error costs in test sample", "INR per 1,000"]
    return f"""## Human oversight

The lower cutoff minimises out-of-fold training cost. To reserve calls for higher
scores, the second cutoff minimises the same cost among thresholds at least 0.10
above the first. This spacing is an operational assumption. Neither cutoff uses
the test labels. The table shows orders in each band. The high band gives the maximum number of calls because the data contain no customer replies.

{table(headers, rows)}

Total estimated error cost is INR {total:.2f} per 1,000 orders. The exercise assigns
INR 15 to each false flag and INR 120 to each missed cancellation. The same proxy
applies to unnecessary messages and calls here because separate channel costs
are unavailable. I would first send a confirmation message. For a high-risk order,
I would have a support agent call only if the customer did not respond. I would
never cancel an order automatically because the model could be wrong.

The cost calculation counts each false flag once. A pilot would need to measure
response rates and the actual cost of messages and follow-up calls."""


def privacy():
    direct = "Direct identifier"
    quasi = "Quasi-identifier"
    other = "Non-identifying"
    fields = {
        "restaurants.csv": {
            direct: "restaurant_id", quasi: "cuisine rating avg_prep_min price_tier"},
        "customers.csv": {
            direct: "customer_id", quasi: "city monthly_orders avg_order_value_inr promo_share late_night_share"},
        "orders.csv": {
            direct: "order_id customer_id restaurant_id",
            quasi: "order_ts city items order_value_inr distance_km prep_time_min rider_load payment_mode delivery_time_min",
            other: "weather promo_used cancelled refund_issued"},
        "anomaly_truth.csv": {direct: "order_id"},
        "interactions.csv": {direct: "user_id restaurant_id", other: "rating"},
        "tickets.csv": {direct: "ticket_id", quasi: "text", other: "category"},
        "help_center.json": {other: "doc_id text"},
        "golden_set.json": {other: "question expected_doc_id"}
    }
    rows = []
    for file, classes in fields.items():
        path = Path("data") / file
        if path.suffix == ".csv":
            columns = pd.read_csv(path, nrows=0).columns
        else:
            columns = sorted({key for item in json.loads(path.read_text()) for key in item})
        classification = {name: label for label, names in classes.items() for name in names.split()}
        assert set(columns) == set(classification), file
        rows.extend([file, column, classification[column]] for column in columns)
    assert len(fields) == 8
    return f"""## Privacy inventory

These are synthetic examples. Direct identifiers here resolve to a specific
account, partner or transaction via an operational lookup. Quasi-identifiers
can narrow matches when combined with external information. Ticket text can
also contain direct identifiers in production, so treat incoming text as
sensitive even though these examples are templated. Public policy keys and
generic evaluation questions identify no customer.

{table(["Generator output", "Column or key", "Classification"], rows)}

The split files inherit the orders classifications. The additional outlier flag
is a quasi-identifier because it singles out a small group of unusual baskets.
The out-of-scope evaluation questions are generic, non-identifying text.

Pseudonymisation replaces identifiers with tokens that can still be linked
back using separate information. Anonymisation makes identification by
reasonably available means infeasible.

Exclude identifiers entirely from prediction logs, including stable pseudonyms.
Latency, error counts and flag rates need no cross-request identity. A stable
token would allow activity histories to be reconstructed. Limit access to
timestamps and scores because combinations may still be linkable to other records."""


def write_cards(train, test, eta, choice, audit):
    common = f"""## Data and scope

The synthetic January–April 2026 orders cover five Indian cities.
The split stratified on cancellation with seed 42. Training used {len(train):,}
orders and evaluation used the same {len(test):,} held-out orders for both pipelines.
The split is random, so users may occur on both sides and these results cannot
establish future performance.

Request fields are {', '.join(RAW_FEATURES)}. Restaurant metadata supplies historical
mean preparation time. The implementation assumes a current rider-load snapshot
is available when scoring. Actual preparation time and refunds are excluded."""
    rows = []
    for city, group in by_city(test):
        y, pred = group.delivery_time_min, group.eta
        rows.append([city, len(group), f"{np.sqrt(np.mean((y-pred)**2)):.4f}",
                     f"{mean_absolute_error(y, pred):.4f}", f"{r2_score(y, pred):.4f}"])
    eta_metrics = table(["City", "Orders", "RMSE (min)", "MAE (min)", "R²"], rows)
    eta_card = f"""# Delivery time · {type(eta.steps[-1][1]).__name__}

## Intended use

Estimate delivery time in minutes when the order is placed. Use as guidance
for customers. Do not use the estimate to penalise a restaurant or rider.

{common}

## Model inputs

The API accepts a common order schema for both prediction endpoints. The ETA
regressor uses these transformed columns after the shared feature step.

{', '.join(eta[1].get_feature_names_out())}

Restaurant ID supplies the historical preparation estimate. The order time
determines the peak indicator. The full design remains in the experiment log.

## Held-out metrics

{eta_metrics}

## Limitations and ethical considerations

Missing distances are replaced by a typical training value, which obscures
unusually long trips. The generator also assigns delivery times to cancelled
orders. In live service, audit completed orders separately. Show an uncertainty
range and check errors on long trips before presenting narrow delivery windows.
"""
    risk_card = f"""# Cancellation risk · {choice['model']}

## Intended use

Prioritise voluntary order confirmations. Flag orders at a score of
{choice['threshold']:.2f} or above, selected on training out-of-fold cost.
Only human reviewers may decide whether to intervene further.
The training set contains {int(train.cancelled.sum())} cancellations.

{common}

{audit}

## Limitations and ethical considerations

The score ranks risk and may be poorly calibrated after imbalance handling.
Costs assume fixed penalties, and the synthetic data contain no evidence
that contacting a customer prevents cancellation. Avoid repeated unsolicited
contact and honour opt-outs. Never deny service on a score alone.
"""
    Path("docs/model_card_eta.md").write_text(eta_card, encoding="utf-8")
    Path("docs/model_card_cancel_risk.md").write_text(risk_card, encoding="utf-8")
    print(eta_metrics)


def main():
    Path("docs").mkdir(exist_ok=True)
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    choice = json.loads(Path("models/cancel_threshold.json").read_text())
    risk = joblib.load("models/cancel_pipeline.joblib")
    eta = joblib.load("models/eta_pipeline.joblib")
    test["score"] = risk.predict_proba(test[RAW_FEATURES])[:, 1]
    test["eta"] = eta.predict(test[RAW_FEATURES])
    assert np.isfinite(test[["score", "eta"]]).all().all()
    test["flag"] = test.score >= choice["threshold"]
    audit = fairness(city_metrics(test), choice["threshold"])
    write_cards(train, test, eta, choice, audit)
    operations = Path("reports/operations.md")
    drift = Path("reports/drift.md").read_text(encoding="utf-8")
    sections = ["# Part E · Serving, monitoring and responsible AI",
                operations.read_text(encoding="utf-8") if operations.exists() else "",
                drift, audit, oversight(test, choice), privacy()]
    output = "\n\n".join(section.strip() for section in sections if section) + "\n"
    Path("reports/partE_serving_and_responsible_ai.md").write_text(output, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
