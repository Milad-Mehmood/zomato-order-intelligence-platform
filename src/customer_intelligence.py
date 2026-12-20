"""Customer profiles, basket diagnostics and an independent restaurant rating panel."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import zscore
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_fscore_support
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler


BEHAVIOUR = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
BASKET = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]


def segment_customers(customers):
    x = StandardScaler().fit_transform(customers[BEHAVIOUR])
    # Every unordered pair occurs once in pdist, in the same order for both arrays.
    distances = pdist(x)
    runs, scores = {}, []
    for k in range(2, 8):
        model = KMeans(n_clusters=k, n_init=10, random_state=42).fit(x)
        same_cluster = pdist(model.labels_[:, None], metric="hamming") == 0
        dunn = distances[~same_cluster].min() / distances[same_cluster].max()
        scores.append((k, model.inertia_, dunn))
        runs[k] = model

    pca = PCA(svd_solver="full", random_state=42).fit(x)
    assert np.isclose(pca.explained_variance_ratio_.sum(), 1, atol=1e-6, rtol=0)
    return scores, runs, pca


def detect_baskets(orders):
    x = orders[BASKET].fillna(orders[BASKET].median())
    value = x["order_value_inr"]
    q1, q3 = value.quantile([0.25, 0.75])
    width = 1.5 * (q3 - q1)
    flags = {
        "Absolute z-score > 3": np.abs(zscore(value.to_numpy())) > 3,
        "IQR fences": ~value.between(q1 - width, q3 + width).to_numpy(),
    }
    sensitivity = {}
    for contamination in (0.005, 0.01, 0.02):
        forest = IsolationForest(contamination=contamination, random_state=42, n_jobs=1)
        sensitivity[contamination] = forest.fit_predict(x) == -1
    flags["Isolation forest (0.01)"] = sensitivity[0.01]
    return flags, sensitivity


def quality(truth, flags):
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, flags, average="binary", zero_division=0
    )
    return flags.sum(), (truth & flags).sum(), precision, recall, f1


class ItemRecommender:
    """Index users and restaurants by their one-based IDs in the synthetic panel."""

    def __init__(self, ratings, n_users=3000, n_restaurants=80):
        table = ratings.pivot(index="user_id", columns="restaurant_id", values="rating")
        table = table.reindex(index=range(1, n_users + 1), columns=range(1, n_restaurants + 1))
        global_mean = ratings.rating.mean()
        self.means = table.mean(axis=1).fillna(global_mean).to_numpy()
        self.rated = table.notna().to_numpy()
        self.centered = table.sub(self.means, axis=0).fillna(0).to_numpy()
        self.similarity = cosine_similarity(self.centered.T)

    def predict(self, user_id, restaurant_id):
        u, i = user_id - 1, restaurant_id - 1
        scores = self.similarity[i]
        eligible = np.flatnonzero(self.rated[u] & (scores > 0))
        if not eligible.size:
            return self.means[u]
        # flatnonzero returns increasing IDs, so stable sorting resolves similarity ties.
        best = eligible[np.argsort(-scores[eligible], kind="stable")[:10]]
        weights = scores[best]
        adjustment = weights @ self.centered[u, best] / np.abs(weights).sum()
        return self.means[u] + adjustment

    def recommend(self, user_id):
        unseen = np.flatnonzero(~self.rated[user_id - 1]) + 1
        predictions = [(i, self.predict(user_id, i)) for i in unseen]
        return sorted(predictions, key=lambda row: (-round(row[1], 6), row[0]))[:5]
