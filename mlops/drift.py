"""Compare raw input distributions with fixed reference bins, before imputation."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.features import RAW_FEATURES


NUMERIC = ("items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used")
WEATHER = ("clear", "rain", "heavy_rain", "missing")


def psi(expected_counts, actual_counts):
    def shares(counts):
        p = np.asarray(counts, dtype=float) / np.sum(counts)
        return np.where(p == 0, 1e-4, p)

    expected, actual = shares(expected_counts), shares(actual_counts)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def numeric_drift(train, current):
    reference = train.dropna().to_numpy()
    sample = current.dropna().to_numpy()
    statistic, pvalue = ks_2samp(reference, sample)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, 11)))
    if len(edges) == 1:
        edges = np.array([-np.inf, np.inf])
    # Include values beyond training extrema in the first and last quantile bins.
    edges[0], edges[-1] = -np.inf, np.inf
    expected = np.histogram(reference, edges)[0]
    actual = np.histogram(sample, edges)[0]
    assert expected.sum() == len(reference) and actual.sum() == len(sample)
    return len(edges) - 1, statistic, pvalue, psi(expected, actual)


def weather_counts(series):
    counts = series.fillna("missing").value_counts().reindex(WEATHER, fill_value=0)
    assert counts.sum() == len(series)
    return counts.to_numpy()


def shift(test):
    shifted = test.copy()
    shifted["distance_km"] += 4.0
    heavy = shifted.weather.fillna("missing").eq("heavy_rain")
    target = round(0.25 * len(test))
    choose = np.random.default_rng(42).choice(
        shifted.index[~heavy], size=target - heavy.sum(), replace=False
    )
    shifted.loc[choose, "weather"] = "heavy_rain"
    assert shifted.weather.eq("heavy_rain").sum() == target
    return shifted


def status(value):
    if value < 0.1:
        return "no drift"
    if value <= 0.2:
        return "monitor"
    return "significant drift"


def compare(train, sample):
    rows = [
        "| Input | Usage | Bins | KS statistic | KS p-value | PSI | Flag |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    values = {}
    for col in NUMERIC:
        bins, statistic, pvalue, value = numeric_drift(train[col], sample[col])
        usage = "model feature" if col in RAW_FEATURES else "not a model feature"
        values[col] = value
        rows.append(
            f"| {col} | {usage} | {bins} | {statistic:.6f} | {pvalue:.5g} | {value:.6f} | {status(value)} |"
        )
    weather = psi(weather_counts(train.weather), weather_counts(sample.weather))
    values["weather"] = weather
    rows.append(f"| weather | model feature | 4 | — | — | {weather:.6f} | {status(weather)} |")
    return "\n".join(rows), values


def main():
    train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
    shifted = shift(test)
    ordinary, base = compare(train, test)
    stressed, drift = compare(train, shifted)
    assert max(base.values()) <= 0.2 and drift["distance_km"] > 0.2
    assert base["promo_used"] == drift["promo_used"] == 0
    counts = [weather_counts(frame.weather) for frame in (train, test, shifted)]
    weather_rows = "\n".join(
        f"| {name} | {a} | {b} | {c} |"
        for name, a, b, c in zip(WEATHER, *counts)
    )
    report = f"""## Input drift

The reference consists of {len(train):,} training orders. Both comparisons use {len(test):,} test orders.
The stress test adds 4 km to each observed distance and changes {counts[2][2] - counts[1][2]} weather readings to heavy rain, sampling from every other category including missing values with seed 42. The resulting share is {counts[2][2]/len(test):.2%}.

| Weather | Train | Test | Shifted |
| --- | --- | --- | --- |
{weather_rows}

Numeric comparisons exclude missing values. The two-sample Kolmogorov–Smirnov test uses the observed values. PSI uses training deciles, removing duplicate edges and extending the outer bins to capture extremes. Each zero share receives 0.0001 before taking logs. For binary promo usage only one bin remains, so PSI is always zero and the KS statistic is more informative. Weather uses the four categories above.

A PSI below 0.1 indicates no drift, 0.1 through 0.2 triggers monitoring and a value above 0.2 signals significant drift.

### Test against training

{ordinary}

### Shifted test against training

{stressed}

### Retraining rule

Investigate any significant drift for upstream collection errors and check recent labelled ETA errors and cancellation costs by segment. Retrain if significant drift persists across two weekly windows and either metric worsens, then promote the candidate only after it passes the release gates and improves on the current model on recent held-out orders."""
    Path("reports").mkdir(exist_ok=True)
    Path("reports/drift.md").write_text(report + "\n", encoding="utf-8")
    print(report)
    print(f"Distance PSI {base['distance_km']:.6f} before shift and {drift['distance_km']:.6f} after shift.")


if __name__ == "__main__":
    main()
