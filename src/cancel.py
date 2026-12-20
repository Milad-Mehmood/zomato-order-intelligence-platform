"""Train and evaluate cancellation models using the Part A split."""

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as SamplingPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, confusion_matrix, precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.features import RAW_FEATURES, make_pipeline

SEED = 42
MODELS = ("Logistic", "Balanced logistic", "SMOTE logistic", "Balanced forest", "XGBoost")
FN_COST, FP_COST = 120, 15


def candidate(name, counts, y):
    """Derive weights from the labels in this fit, including within CV."""
    if name == "Balanced forest":
        forest = RandomForestClassifier(
            class_weight="balanced", min_samples_leaf=10,
            n_estimators=120, random_state=SEED, n_jobs=1,
        )
        return make_pipeline(forest, counts)
    if name == "XGBoost":
        booster = XGBClassifier(
            scale_pos_weight=(y == 0).sum() / (y == 1).sum(),
            n_estimators=120, max_depth=3, learning_rate=0.06,
            random_state=SEED, n_jobs=1,
        )
        return make_pipeline(booster, counts)
    if name not in MODELS:
        raise ValueError(name)
    weight = "balanced" if name == "Balanced logistic" else None
    pipe = make_pipeline(LogisticRegression(class_weight=weight), counts, linear=True)
    if name == "SMOTE logistic":
        # fit_resample occurs only during fit, after this fold's preprocessing.
        steps = pipe.steps[:2] + [("sample", SMOTE(random_state=SEED)), pipe.steps[-1]]
        return SamplingPipeline(steps)
    return pipe


def binary_metrics(y, flags):
    """Compare positive-class library scores with confusion matrix arithmetic."""
    tn, fp, fn, tp = confusion_matrix(y, flags, labels=[0, 1]).ravel()
    manual = [tp / max(tp + fp, 1), tp / max(tp + fn, 1),
              2 * tp / max(2 * tp + fp + fn, 1)]
    scores = precision_recall_fscore_support(y, flags, average="binary", zero_division=0)[:3]
    np.testing.assert_allclose(scores, manual, atol=1e-12, rtol=0)
    return dict(TN=tn, FP=fp, FN=fn, TP=tp,
                precision=scores[0], recall=scores[1], F1=scores[2],
                cost_per_1000=1000 * (FN_COST * fn + FP_COST * fp) / len(y))


def compare_candidates(train, counts):
    """Return one out-of-fold score for every training order and candidate."""
    x, y = train[RAW_FEATURES], train.cancelled.to_numpy()
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(x, y))
    summary, oof = [], {}
    for name in MODELS:
        preds = np.full(len(y), np.nan)
        rows = []
        for fit, valid in folds:
            pipe = candidate(name, counts, y[fit]).fit(x.iloc[fit], y[fit])
            probs = pipe.predict_proba(x.iloc[valid])[:, 1]
            assert np.isnan(preds[valid]).all()
            preds[valid] = probs
            row = binary_metrics(y[valid], probs >= 0.5)
            row["PR-AUC"] = average_precision_score(y[valid], probs)
            row["ROC-AUC"] = roc_auc_score(y[valid], probs)
            rows.append(row)
        assert np.isfinite(preds).all()
        oof[name] = preds
        frame = pd.DataFrame(rows)
        metrics = frame[["precision", "recall", "F1", "PR-AUC", "ROC-AUC"]].mean()
        summary.append({"model": name, **metrics.to_dict(),
                        "AP SD": frame["PR-AUC"].std(ddof=0)})
    return pd.DataFrame(summary).sort_values("PR-AUC", ascending=False, ignore_index=True), oof


def select_threshold(y, probs):
    rows = []
    for t in range(5, 96):
        metrics = binary_metrics(y, probs >= t / 100)
        rows.append({"threshold": t / 100, **metrics})
    sweep = pd.DataFrame(rows)
    assert len(sweep) == 91
    best = sweep.loc[sweep.cost_per_1000.idxmin()]
    # Reserve a higher score band for calls under a separate oversight policy.
    higher = sweep[sweep.threshold >= min(0.95, round(best.threshold + 0.10, 2))]
    high_cut = higher.loc[higher.cost_per_1000.idxmin(), "threshold"]
    return sweep, best, high_cut


def tree_audit(train, test, counts):
    y = train.cancelled.to_numpy()
    gini = 1 - sum((np.bincount(y) / len(y)) ** 2)
    rows = []
    for label, config in [("Full", {}), ("Pruned", {"max_depth": 4, "min_samples_leaf": 50})]:
        tree = DecisionTreeClassifier(criterion="gini", random_state=SEED, **config)
        pipe = make_pipeline(tree, counts).fit(train[RAW_FEATURES], y)
        assert abs(tree.tree_.impurity[0] - gini) < 1e-9
        train_ap = average_precision_score(y, pipe.predict_proba(train[RAW_FEATURES])[:, 1])
        test_ap = average_precision_score(test.cancelled, pipe.predict_proba(test[RAW_FEATURES])[:, 1])
        rows.append({"tree": label, "train AP": train_ap, "test AP": test_ap,
                     "gap": train_ap - test_ap, "root Gini": tree.tree_.impurity[0]})
    names = pipe.named_steps["preprocess"].get_feature_names_out().tolist()
    rules = export_text(tree, feature_names=names, max_depth=4, show_weights=True)
    return pd.DataFrame(rows), gini, rules


def leakage_demo(train, test, counts):
    """This diagnostic is never included in the candidate set."""
    leaky = ["refund_issued", "delivery_time_min"]
    pipe = make_pipeline(LogisticRegression(), counts, linear=True)
    pipe.named_steps["preprocess"].transformers[0][2].extend(leaky)
    pipe.fit(train[RAW_FEATURES + leaky], train.cancelled)
    return roc_auc_score(test.cancelled, pipe.predict_proba(test[RAW_FEATURES + leaky])[:, 1])


def explain_booster(pipe, test):
    import shap

    x = pipe[:2].transform(test[RAW_FEATURES])
    names = pipe.named_steps["preprocess"].get_feature_names_out()
    tree = pipe.named_steps["model"]
    explainer = shap.TreeExplainer(tree, model_output="raw")
    values = explainer.shap_values(x)
    base = float(np.asarray(explainer.expected_value).item())
    global_scores = pd.DataFrame({"feature": names, "mean absolute SHAP": np.abs(values).mean(axis=0)})
    margins = tree.predict(x, output_margin=True)
    p = tree.predict_proba(x)[:, 1]
    assert np.isfinite(values).all()
    order = np.argsort(p)
    rows = []
    for label, i in [("Highest", order[-1]), ("Median", order[len(p) // 2]), ("Lowest", order[0])]:
        total = base + values[i].astype(float).sum()
        error = abs(total - margins[i])
        assert error <= 1e-4, (label, error)
        top = np.argsort(-np.abs(values[i]))[:3]
        rows.append({
            "risk": label, "order": int(test.iloc[i].order_id), "score": p[i],
            "base": base, "margin": margins[i], "sum incl. base": total,
            "absolute error": f"{error:.2e}",
            **{f"term {j}": f"{names[k]} {values[i, k]:+.4f}" for j, k in enumerate(top, 1)},
        })
    return global_scores.nlargest(5, "mean absolute SHAP"), pd.DataFrame(rows)
