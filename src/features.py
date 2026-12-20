"""Order-time features shared by the training scripts and the API."""

from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RAW_FEATURES = [
    "restaurant_id", "order_ts", "city", "items", "order_value_inr",
    "distance_km", "rider_load", "weather", "payment_mode", "promo_used",
]
NUMERIC = [
    "items", "order_value_inr", "distance_km", "rider_load", "promo_used",
    "rating", "avg_prep_min", "price_tier", "hour", "peak", "hour_sin",
    "hour_cos", "restaurant_frequency", "wet_distance",
]
CATEGORICAL = ["city", "weather", "payment_mode", "cuisine", "distance_band"]


@lru_cache(maxsize=1)
def _restaurants():
    # This lookup table is static throughout a run.
    return pd.read_csv("data/restaurants.csv").set_index("restaurant_id", verify_integrity=True)


def distance_band(km):
    return pd.cut(km, [-np.inf, 3, 7, np.inf], labels=["short", "medium", "long"])


def build_features(df, freq_counts):
    """Preserve row order, including unseen restaurants and single API requests."""
    out = df.join(_restaurants(), on="restaurant_id", validate="many_to_one")
    hour = pd.to_datetime(out["order_ts"], format="ISO8601", errors="raise").dt.hour
    out["hour"] = hour
    out["peak"] = hour.between(19, 21).astype(int)
    angle = 2 * np.pi * hour / 24
    out["hour_sin"] = np.sin(angle)
    out["hour_cos"] = np.cos(angle)
    out["restaurant_frequency"] = out["restaurant_id"].map(freq_counts).fillna(0)
    wet = out["weather"].map({"clear": 0, "rain": 1, "heavy_rain": 1})
    out["wet_distance"] = out["distance_km"] * wet
    out["distance_band"] = distance_band(out["distance_km"]).astype(object)
    for field in ("distance_km", "weather", "rider_load"):
        out[f"{field}_missing"] = out[field].isna().astype(int)
    return out


def make_pipeline(model, freq_counts, linear=False):
    numeric = Pipeline([
        ("median", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("mode", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(drop="first" if linear else None,
                                 handle_unknown="ignore", sparse_output=False)),
    ])
    preprocess = ColumnTransformer([
        ("num", numeric, NUMERIC.copy()),
        ("cat", categorical, CATEGORICAL.copy()),
    ], remainder="drop", verbose_feature_names_out=False)
    return Pipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("preprocess", preprocess),
        ("model", model),
    ])
