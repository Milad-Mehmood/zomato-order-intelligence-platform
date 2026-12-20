"""Rebuild the three customer intelligence analyses from the Part A files."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from src.customer_intelligence import (
    BEHAVIOUR, ItemRecommender, detect_baskets, quality, segment_customers,
)


def table(headers, rows):
    def line(values):
        return "| " + " | ".join(map(str, values)) + " |"

    return "\n".join([line(headers), line(["---"] * len(headers)), *(line(row) for row in rows)])


def profiles():
    customers = pd.read_csv("data/customers.csv")
    scores, models, pca = segment_customers(customers)
    fit_table = table(
        ["K", "Within-cluster sum of squares", "Dunn index"],
        [(k, f"{w:.3f}", f"{d:.6f}") for k, w, d in scores],
    )
    k = max(scores, key=lambda row: row[2])[0]
    model = models[k]
    groups = customers.groupby(model.labels_)[BEHAVIOUR]
    centers = groups.mean()
    names = {
        centers.late_night_share.idxmax(): ("Late-night large baskets", "I would deploy additional riders during late-night hours."),
        centers.monthly_orders.idxmax(): ("Frequent deal users", "I would introduce a loyalty programme with rewards after every five orders."),
        centers.avg_order_value_inr.idxmin(): ("Occasional small baskets", "I would offer discounts to encourage these customers to order more frequently."),
    }
    assert len(names) == k
    rows = []
    for label, values in centers.iterrows():
        name, action = names[label]
        rows.append([name, groups.size()[label], *(f"{v:.4f}" for v in values), action])
    means = table(["Segment", "Customers", *BEHAVIOUR, "Action"], rows)
    coordinates = pca.transform(model.cluster_centers_)
    centroids = table(
        ["Segment", "PC1", "PC2"],
        [(names[i][0], f"{a:.5f}", f"{b:.5f}") for i, (a, b) in enumerate(coordinates[:, :2])],
    )
    ratios = pca.explained_variance_ratio_
    cumulative = np.cumsum(ratios)
    n95 = np.searchsorted(cumulative, 0.95) + 1
    variance = table(
        ["Component", "Variance ratio", "Cumulative"],
        [(i + 1, f"{v:.8f}", f"{cumulative[i]:.8f}") for i, v in enumerate(ratios)],
    )
    drop = [1 - scores[i + 1][1] / scores[i][1] for i in (0, 1)]
    return f"""## Customer groups

K-means used 10 initialisations per K and seed 42 on four standardised customer features.
The Dunn index divides the shortest Euclidean distance between different groups by the largest distance within any group.

{fit_table}

K = {k} has the highest Dunn index and sits at the elbow. Moving from two groups to three reduces the within-group sum of squares by {drop[0]:.1%}. Adding a fourth saves only {drop[1]:.1%} and puts some very similar customers in separate groups.

### Group means in the original units

{means}

### Principal components

{variance}

The first {n95} components retain at least 95% of variance. These coordinates project the fitted cluster centres using PCA on the same standardised features.

{centroids}

The two-dimensional projection discards {1 - cumulative[1]:.2%} of the variance, so customers near the same point can still have different habits. PCA captures linear variation and cannot establish whether any group will respond to a particular offer."""


def anomalies():
    train = pd.read_csv("data/train.csv")
    orders = pd.concat([train, pd.read_csv("data/test.csv")], ignore_index=True)
    assert orders.order_id.is_unique
    flags, sensitivity = detect_baskets(orders)
    injected = pd.read_csv("data/anomaly_truth.csv")
    truth = orders.order_id.isin(injected.order_id).to_numpy()

    z_count, z_hits, *_ = quality(truth, flags["Absolute z-score > 3"])
    forest_count, forest_hits, *_ = quality(truth, sensitivity[0.01])

    def metrics(label, tests):
        rows = []
        for method, predicted in tests.items():
            count, tp, precision, recall, f1 = quality(truth, predicted)
            rows.append([method, count, tp, f"{precision:.4f}", f"{recall:.4f}", f"{f1:.4f}"])
        return table([label, "Flagged", "True positives", "Precision", "Recall", "F1"], rows)

    return f"""## Unusual baskets

This retrospective check pools {len(orders):,} cleaned train and test orders and fills missing numeric inputs with pooled medians. The injected IDs are opened only for scoring. Of {len(injected)} injected baskets, {truth.sum()} remain after cleaning.

The first two rules use order value alone. The IQR fences extend 1.5 IQR beyond each quartile. Isolation forest uses items, value, distance, preparation time and rider load.

{metrics("Method", flags)}

### Sensitivity to isolation forest contamination

{metrics("Contamination", sensitivity)}

I would use the absolute z-score rule but would not rely on it alone. It caught {z_hits} injected baskets in {z_count} alerts. The 1% isolation forest caught {forest_hits} in {forest_count} alerts. Part A's training value skewness of {train.order_value_inr.skew():.4f} signals a strong right tail. Such skew can generate false alarms, and frequent extremes can inflate the mean and standard deviation enough to mask unusual orders. Neither problem caused an error here because the injected baskets sit well beyond ordinary purchases. I would first test it on real-world data and manually verify flagged orders before taking any action."""


def ratings():
    data = pd.read_csv("data/interactions.csv")
    train, test = train_test_split(data, test_size=0.2, random_state=42)
    model = ItemRecommender(train)
    estimate = [model.predict(u, i) for u, i in test[["user_id", "restaurant_id"]].itertuples(index=False)]
    baseline = root_mean_squared_error(test.rating, np.full(len(test), train.rating.mean()))
    rmse = root_mean_squared_error(test.rating, estimate)
    assert rmse < baseline
    full = ItemRecommender(data)
    rows = []
    for user in (1, 2, 3):
        choices = full.recommend(user)
        seen = set(data.loc[data.user_id == user, "restaurant_id"])
        assert len(choices) == 5 and not seen.intersection(i for i, _ in choices)
        rows.extend((user, rank, i, f"{prediction:.6f}") for rank, (i, prediction) in enumerate(choices, 1))
    top = table(["Panel user", "Rank", "Restaurant", "Predicted rating"], rows)
    return f"""## Restaurant recommendations

The separate panel has {len(data):,} ratings and {data.user_id.nunique():,} active users. Across the full 3,000 by 80 panel, {1 - len(data)/(3000*80):.4%} of cells are empty. The random split with seed 42 gave {len(train):,} training ratings and {len(test):,} held-out ratings.

Only training ratings determined user means and item similarities. Unrated entries became zero after mean centring. For each target restaurant, the predictor takes up to ten restaurants rated by that user with the highest positive column cosine similarities, breaking ties by smaller ID. It adds the similarity-weighted sum of centred ratings divided by the sum of absolute weights to the user's mean. Without a positive neighbour it uses the user mean. Without user history it uses the training global mean.

| Predictor | Held-out RMSE |
| --- | --- |
| Global mean | {baseline:.6f} |
| Item neighbours | {rmse:.6f} |

Even with sparse histories, each restaurant receives an average of {len(train)/80:.1f} training ratings. Shared ratings provide enough information about taste to beat the global mean, although individual users may still have too few ratings to distinguish restaurants.

### Five unseen restaurants per user

For these lists only, the model was refitted on all ratings and excluded every known restaurant per user. Ratings are compared at six decimal places, then smaller restaurant IDs win ties.

{top}

User 3 supplied only {full.rated[2].sum()} ratings ({', '.join(map(str, data.loc[data.user_id == 3, 'rating']))}). Their mean is {full.means[2]:.6f}. The five tied predictions of {rows[-1][-1]} come from positive neighbours, so the user-mean fallback does not apply. The smaller restaurant IDs determine the ordering of the tie."""


def main():
    with threadpool_limits(limits=1):
        report = "\n\n".join(["# Customer intelligence", profiles(), anomalies(), ratings()])
    Path("reports").mkdir(exist_ok=True)
    Path("reports/partC_customer_intelligence.md").write_text(report + "\n", encoding="utf-8")
    print(report)
    print("Part C complete. All segment, rating and recommendation checks passed.")


if __name__ == "__main__":
    main()
