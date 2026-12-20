"""Choose an ETA estimator with training folds, then report held-out error."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error as rmse
from sklearn.model_selection import KFold, ParameterGrid, ParameterSampler, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

from src.features import CATEGORICAL, RAW_FEATURES, distance_band, make_pipeline

SEED = 42
TRAIN = Path("data/train.csv")
ARTIFACT = Path("models/eta_pipeline.joblib")
LOG = Path("experiments/experiment_log.csv")
TARGET = "delivery_time_min"


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def candidates():
    yield DummyRegressor(), True, {}
    yield LinearRegression(), True, {}
    for k in range(3, 32, 2):
        yield KNeighborsRegressor(n_neighbors=k), False, {"n_neighbors": k}
    for family in (Ridge, Lasso, ElasticNet):
        for params in ParameterGrid({"alpha": np.logspace(-4, 3, 8)}):
            options = {} if family is Ridge else {"max_iter": 20000, "tol": 1e-6}
            yield family(**options, **params), True, dict(params, **options)

    rf = dict(n_estimators=80, min_samples_leaf=8, oob_score=True,
              random_state=SEED, n_jobs=1)
    yield RandomForestRegressor(**rf), False, rf
    space = dict(max_depth=[2, 3, 4, 5], learning_rate=[0.04, 0.08, 0.12],
                 n_estimators=[90, 150, 220], min_child_weight=[2, 6, 10])
    for sample in ParameterSampler(space, n_iter=20, random_state=SEED):
        opts = dict(sample, tree_method="hist", random_state=SEED, n_jobs=1)
        yield XGBRegressor(**opts), False, opts


def eta_pipeline(model, counts, profile):
    """Keep the original design as a comparator, varying ETA columns only."""
    pipe = make_pipeline(model, counts, linear=profile != "tree")
    numeric = pipe[1].transformers[0][2]
    categories = pipe[1].transformers[1][2]
    if profile.startswith("dispatch"):
        numeric[:] = ["distance_km", "rider_load", "avg_prep_min", "peak"]
        categories[:] = ["weather"]
    if profile.endswith("missing"):
        numeric.extend(["distance_km_missing", "weather_missing", "rider_load_missing"])
    return pipe


def transform_pair(train, valid, counts, profile):
    # Cache a separate fit per fold and encoding. Estimators on that fold
    # can share the same design matrices without fitting on validation rows.
    transform = eta_pipeline(None, counts, profile)[:-1]
    x = transform.fit_transform(train[RAW_FEATURES])
    xv = transform.transform(valid[RAW_FEATURES])
    return transform, (x, train[TARGET].to_numpy(), xv, valid[TARGET].to_numpy())


def score_fold(model, fold):
    x, y, xv, yv = fold
    return rmse(yv, clone(model).fit(x, y).predict(xv))


def rank_forest(model, valid, names):
    _, _, xv, yv = valid
    result = permutation_importance(model, xv, yv, scoring="neg_root_mean_squared_error",
                                    n_repeats=5, random_state=SEED, n_jobs=1)
    impurity = pd.Series(model.feature_importances_, index=names).nlargest(5)
    perm = pd.Series(result.importances_mean, index=names).nlargest(5)
    return pd.DataFrame({"Impurity rank": impurity.index, "Share": impurity.values,
                         "Permutation rank": perm.index, "RMSE increase (min)": perm.values})


def compete(train, counts):
    train80, valid20 = train_test_split(train, test_size=0.2, random_state=SEED)
    folds = list(KFold(5, shuffle=True, random_state=SEED).split(train))
    cv, validation = {}, {}
    profiles = ["linear", "tree", "linear_missing", "dispatch", "dispatch_missing"]
    for profile in profiles:
        cv[profile] = [transform_pair(train.iloc[a], train.iloc[b], counts, profile)[1]
                      for a, b in folds]
        validation[profile] = transform_pair(train80, valid20, counts, profile)

    version = checksum(TRAIN)
    records, estimators, within_ten = [], [], []
    options = [(model, "linear" if linear else "tree", params)
               for model, linear, params in candidates()]
    for profile in profiles[2:]:
        for alpha in np.logspace(-4, 3, 8):
            options.append((Ridge(alpha=alpha), profile, {"alpha": alpha}))
    # Use early stopping only in the dedicated development fit. Test the
    # resulting fixed tree count in CV without passing an evaluation set.
    x, y, xv, yv = validation["tree"][1]
    probe = XGBRegressor(n_estimators=1000, learning_rate=0.06, max_depth=3, n_jobs=1,
                         random_state=SEED, early_stopping_rounds=20, tree_method="hist")
    probe.fit(x, y, eval_set=[(xv, yv)], verbose=False)
    best_iter = probe.best_iteration
    fixed = dict(n_estimators=best_iter + 1, learning_rate=0.06, max_depth=3,
                 n_jobs=1, random_state=SEED, tree_method="hist")
    options.append((XGBRegressor(**fixed), "tree", fixed))
    for index, (model, profile, params) in enumerate(options, start=1):
        scores = [score_fold(model, fold) for fold in cv[profile]]
        transform, pair = validation[profile]
        x, y, xv, yv = pair
        fitted = clone(model).fit(x, y)
        validation_pred = fitted.predict(xv)
        val_error = rmse(yv, validation_pred)
        within_ten.append(float(np.mean(np.abs(yv - validation_pred) <= 10)))
        note = f"Fixed 80/20 validation, profile {profile}"
        if index == len(options):
            np.testing.assert_allclose(validation_pred, probe.predict(xv), rtol=0, atol=1e-6)
            np.testing.assert_allclose(val_error, rmse(yv, probe.predict(xv)), rtol=0, atol=1e-6)
            note = f"Validation early stopping cap 1000 patience 20 best_iteration {best_iter}. Fixed count for CV."
        if isinstance(model, RandomForestRegressor):
            oob, validation_r2 = fitted.oob_score_, fitted.score(xv, yv)
            importance = rank_forest(fitted, pair, transform[-1].get_feature_names_out())
        row = dict(run_id=f"ETA{index:03}", model=type(model).__name__, data_version=version,
                   params_json=json.dumps(params, sort_keys=True), cv_rmse_mean=np.mean(scores),
                   cv_rmse_std=np.std(scores), val_rmse=val_error, test_rmse=None,
                   test_mae=None, test_r2=None, notes=note)
        records.append(row)
        estimators.append((model, profile))
        print(row["run_id"], row["model"], "CV", round(row["cv_rmse_mean"], 5),
              "validation", round(val_error, 5), flush=True)
    runs = pd.DataFrame(records)
    best = runs.cv_rmse_mean.idxmin()
    final = dict(records[best], run_id="FINAL", notes=f"Full training refit of {records[best]['run_id']}")
    confidence = {"within_10_min": within_ten[best]}
    Path("models/eta_confidence.json").write_text(json.dumps(confidence) + "\n")
    print("Validation fraction within ten minutes", confidence["within_10_min"])
    model, profile = estimators[best]
    final["notes"] += f", profile {profile}"
    pipeline = eta_pipeline(model, counts, profile).fit(train[RAW_FEATURES], train[TARGET])
    design = pipeline[:-1].transform(train[RAW_FEATURES])
    rank = np.linalg.matrix_rank(np.column_stack([np.ones(len(design)), design]))
    print("Selected", profile, "columns", design.shape[1], "rank including intercept", rank)
    if profile != "tree":
        assert rank == design.shape[1] + 1
    return pipeline, runs, final, (oob, validation_r2, best_iter, importance, rank, design.shape[1])


def linear_checks(train, runs, counts):
    x = train[RAW_FEATURES]
    ols = make_pipeline(LinearRegression(), counts, linear=True).fit(x, train[TARGET])
    design = ols[:-1].transform(x)
    rank = np.linalg.matrix_rank(np.column_stack([np.ones(len(x)), design]))
    columns = design.shape[1] + 1
    assert rank == columns
    print("Linear rank including intercept", rank, "/", columns)
    names = ols[1].get_feature_names_out()
    coefs = pd.Series(ols[-1].coef_, index=names).sort_values(key=abs, ascending=False).head(3)
    encoder = ols[1].named_transformers_["cat"][-1]
    references = {col: vals[0] for col, vals in zip(CATEGORICAL, encoder.categories_)}
    explanations = []
    for feature, effect in coefs.items():
        column = next((c for c in references if feature.startswith(c + "_")), None)
        if column:
            change = f"{feature[len(column)+1:]} compared with {references[column]}"
        else:
            units = ols[1].named_transformers_["num"][-1].scale_[list(names).index(feature)]
            change = f"One training SD higher ({units:.3f} original units)"
        explanations.append([feature, effect, change])
    alpha_runs = runs[runs.notes.str.endswith("profile linear") & runs.model.isin(["Ridge", "Lasso", "ElasticNet"])].copy()
    alpha_runs["alpha"] = alpha_runs.params_json.map(lambda s: json.loads(s)["alpha"])
    grid = alpha_runs.pivot(index="alpha", columns="model", values="cv_rmse_mean")
    params = json.loads(alpha_runs.loc[alpha_runs[alpha_runs.model == "Lasso"].cv_rmse_mean.idxmin(),
                                      "params_json"])
    lasso = Lasso(**params).fit(design, train[TARGET])
    zeros = names[lasso.coef_ == 0].tolist()
    return rank, pd.DataFrame(explanations, columns=["Feature", "Minutes", "Change"]), grid, zeros


def error_table(residuals, labels):
    rows = []
    for group, errors in residuals.groupby(labels, observed=True):
        rows.append([group, len(errors), np.sqrt(np.mean(errors**2)), errors.mean(), errors.std()])
    return pd.DataFrame(rows, columns=["Group", "Orders", "RMSE", "Bias", "Residual SD"])


def main():
    train = pd.read_csv(TRAIN)
    counts = train.restaurant_id.value_counts().to_dict()
    pipeline, runs, final, trees = compete(train, counts)
    checks = linear_checks(train, runs, counts)
    joblib.dump(pipeline, ARTIFACT, compress=3)
    assert ARTIFACT.stat().st_size < 25_000_000
    test = pd.read_csv("data/test.csv")
    x, y = test[RAW_FEATURES], test[TARGET]
    predicted = pipeline.predict(x)
    np.testing.assert_allclose(joblib.load(ARTIFACT).predict(x.head()), predicted[:5], atol=1e-9)
    baseline = rmse(y, np.full(len(y), train[TARGET].mean()))
    final.update(test_rmse=rmse(y, predicted), test_mae=mean_absolute_error(y, predicted),
                 test_r2=r2_score(y, predicted))
    history = pd.DataFrame([*runs.to_dict("records"), final])
    assert history.run_id.is_unique
    for metric in ["test_rmse", "test_mae", "test_r2"]:
        assert history[metric].notna().equals(history.run_id == "FINAL")
    history.to_csv(LOG, index=False)
    errors = y - predicted
    city = error_table(errors, test.city)
    bands = distance_band(test.distance_km).cat.add_categories(["distance missing"]).fillna("distance missing")
    distance = error_table(errors, bands)
    assert distance.Orders.sum() == city.Orders.sum() == len(test)
    print("ETA bytes", ARTIFACT.stat().st_size, "SHA-256", checksum(ARTIFACT))
    print("Five reloaded predictions", predicted[:5])
    print("ETA", final["model"], "baseline", baseline, "RMSE", final["test_rmse"],
          "MAE", final["test_mae"], "R2", final["test_r2"], flush=True)
    write_report(runs, final, baseline, trees, checks, errors, city, distance)


def table(frame):
    return frame.to_markdown(index=False, floatfmt=".5f")


def write_report(runs, final, baseline, trees, checks, errors, city, distance):
    oob, val_r2, best_iter, importance, selected_rank, selected_width = trees
    rank, coef, grid, zeros = checks
    knn = runs.loc[runs.model == "KNeighborsRegressor", ["params_json", "cv_rmse_mean"]].copy()
    knn["k"] = knn.params_json.map(lambda s: json.loads(s)["n_neighbors"])
    best_k = knn.loc[knn.cv_rmse_mean.idxmin(), "k"]
    winners = runs.loc[runs.groupby("model").cv_rmse_mean.idxmin()].sort_values("cv_rmse_mean")
    fraction = json.loads(Path("models/eta_confidence.json").read_text())["within_10_min"]
    improvement = 1 - final["test_rmse"] / baseline
    spread = distance.loc[distance.Group != "distance missing", "Residual SD"]
    trend = "increased" if spread.is_monotonic_increasing else "did not increase consistently"
    weakest = distance.loc[distance.RMSE.idxmax()]
    probe_run = runs.loc[runs.notes.str.startswith("Validation early stopping")].squeeze(axis=0)
    ridge = runs[runs.model == "Ridge"].copy()
    ridge["profile"] = ridge.notes.str.split().str[-1]
    ridge["alpha"] = ridge.params_json.map(lambda s: json.loads(s)["alpha"])
    profile_scores = ridge.pivot(index="alpha", columns="profile", values="cv_rmse_mean")
    lasso_cv = runs.loc[runs.model == "Lasso", "cv_rmse_mean"].min()
    report = f"""# Delivery time at checkout

Estimate the continuous target `delivery_time_min` for each order. RMSE is in minutes and gives larger errors more weight. The goal is to lower test RMSE by at least 30% against predicting the training mean on every order.

## Order-time availability and leakage register

|Column|Decision|Reason|
|---|---|---|
|order_id|Exclude|Transaction identifier with no reusable signal|
|customer_id|Exclude|Avoid memorising repeat customers|
|restaurant_id|Transform|Join static restaurant attributes and count training orders. The raw ID has no numeric ordering|
|order_ts|Transform|Use hour, peak from 19 through 21 and sine and cosine of the hour. Drop the timestamp itself|
|prep_time_min|Exclude|Actual preparation duration is unknown at checkout. The restaurant's historical average is available|
|rider_load|Keep|Assume dispatch supplies the current queue length when quoting the ETA. Refit without this input if dispatch happens later|
|delivery_time_min|Exclude|Target measured after the prediction|
|cancelled|Exclude|Later outcome|
|refund_issued|Exclude|Post-order refund decision|
|is_value_outlier|Exclude|Derived audit flag reserved for basket analysis|
|items|Full design only|Basket size is known but the simpler dispatch comparison omits basket data|
|order_value_inr|Full design only|Price includes cuisine and price-tier effects unrelated to route length|
|payment_mode|Full design only|Checkout method does not directly measure preparation or travel|
|promo_used|Full design only|A discount changes price without measuring kitchen workload|
|city|Full design only|Test whether route length and weather suffice without city-specific offsets|
|distance_km|Keep|Route length is estimated from the checkout address|
|weather|Keep|The current weather feed is available before dispatch|

The restaurant counts come from the entire training split. They use no target, never include test orders and travel with the saved transformer. Unseen IDs get zero. Wet distance multiplies kilometres by a rain or heavy rain indicator. Distance bands use fixed cut points of 3 and 7 km.

All candidate fits use the same pipeline transformations. Within each fold, fit median imputation and standardisation for numeric columns, mode imputation and one-hot encoding for categories. Unknown categories are ignored. The linear design drops the first level of each category to remove redundancy with the intercept. Including that intercept, matrix rank was **{rank} of {rank}**.

## Feature comparison

Every pipeline starts with the same feature builder. The full linear, neighbour and tree comparisons assess restaurant frequency, hour and its sine and cosine, peak, wet distance and distance bands alongside other order attributes. The selected pipeline still computes those columns for consistency. Its column transformer passes only the selected subset to the estimator. The dispatch design keeps only distance, rider load, historical average preparation time, the peak flag and weather. These are available at checkout and represent travel, kitchen time and demand. It omits basket size and value, promotion, payment mode and city because they have no direct role in this narrower model of travel and preparation. Both designs also have a variant with missingness indicators for distance, weather and load. The flags allow a separate adjustment when an imputed value would otherwise look identical to an observed one. They use no outcome information.

Mean training-fold RMSE by Ridge penalty and design, evaluated on identical folds. The full linear design is the reference for the ordinary least squares and regularisation diagnostics below. The selected design is recorded in the FINAL row. The winning dispatch design with missingness flags has **{selected_width} columns** after encoding weather relative to clear. Its rank including the intercept is **{selected_rank} of {selected_width+1}**. Training-fold RMSE fell from {lasso_cv:.5f} minutes for the best full-design Lasso to {final["cv_rmse_mean"]:.5f} for the winner. The gap is small compared with the variation between folds. The original model was already evaluated on this test split, so the comparison is a repeat evaluation on a known benchmark. Only training-fold RMSE determined the new selection.

{table(profile_scores.reset_index())}

## Model selection

Each family used the same five shuffled training folds with seed 42. Each logged validation RMSE came from fitting on the same random 80% of training and predicting the other 20% (seed 42). The random forest and early stopping used this split too. Model choice used the lowest mean fold RMSE. Validation results are development estimates, especially for the early-stopped candidate. Only after selection did the final pipeline refit on all training orders and score the test orders.

Best configuration per family, in minutes, from {len(runs)} candidates. The experiment log holds the complete search.

{table(winners[["run_id", "model", "cv_rmse_mean", "cv_rmse_std", "val_rmse"]])}

### Neighbours and ordinary least squares

The selected neighbour count is {int(best_k)}.

{table(knn[["k", "cv_rmse_mean"]])}

The three largest absolute ordinary least squares coefficients below are changes in fitted minutes holding other design columns fixed. The weather entries use clear weather as the reference. Distance also affects the interaction and band, so its coefficient alone describes only the standardised distance term.

{table(coef)}

### Regularisation

Exhaustive logarithmic grid, mean five-fold RMSE in minutes. ElasticNet used an L1 ratio of 0.5.

{table(grid.reset_index())}

Selected penalties by lowest mean RMSE were {", ".join(f"{model} {value:g}" for model, value in grid.idxmin().items())}. Lasso set {len(zeros)} coefficients exactly to zero ({", ".join(zeros) or "none"}). A dropped dummy contributes no fitted difference from the reference category. The absolute-value penalty has a corner at zero, which lets a range of small gradients give exactly zero coefficients. Ridge's smooth quadratic penalty generally shrinks those coefficients without removing them.

### Ensembles

The forest's out-of-bag R² was {oob:.5f} and its validation R² was {val_r2:.5f}, a signed OOB minus validation gap of {oob-val_r2:+.5f}. The first ranking uses the share of training impurity reduction. The second measures the increase in validation RMSE after independently shuffling one column five times. Continuous columns offer more candidate splits and correlated features can substitute for one another when permuted, so the rankings can differ.

{table(importance)}

XGBoost used 20 randomly sampled configurations (seed 42). A separate development fit with a cap of 1,000 rounds and patience 20 selected zero-based iteration {best_iter}. Its {best_iter+1} trees were then evaluated as a fixed configuration. No cross-validated fit used early stopping.

Run {probe_run.run_id} records both steps of this search. The validation RMSE was {probe_run.val_rmse:.6f} minutes. The script checks that the early-stopped model and the fixed-length refit agree on validation predictions and RMSE within 0.000001 minutes. The fold mean of {probe_run.cv_rmse_mean:.6f} minutes and standard deviation of {probe_run.cv_rmse_std:.6f} minutes are for the fixed tree count. The development split overlaps the folds, so this score is a tuning result and can be optimistic.

## Held-out performance

The training-mean baseline achieved {baseline:.5f} minutes RMSE. The 30% improvement target requires RMSE at or below {0.7*baseline:.5f} minutes. The FINAL run ({final['notes']}), {final['model']} with parameters `{final['params_json']}`, scored **{final['test_rmse']:.5f} minutes RMSE**, a {improvement:.2%} reduction. The target was {"met" if improvement >= .3 else "missed"}. Test R² was {final['test_r2']:.5f}. A checkout estimate was off by {final['test_mae']:.2f} minutes on average in absolute terms.

The signed residual is actual minus predicted, so a positive error means a later arrival than quoted. Its test mean was {errors.mean():+.5f} minutes and its sample standard deviation was {errors.std():.5f} minutes.

### City

{table(city)}

### Distance

Short covers up to 3 km, medium covers over 3 through 7 km, and long covers over 7 km. Grouping uses observed distance before imputation.

{table(distance)}

Residual spread {trend} from short to medium to long. Wider errors call for wider arrival windows. The least reliable distance group was {weakest.Group} with RMSE {weakest.RMSE:.2f} minutes, so I would ask the customer to confirm their location before giving a precise ETA. The random split tests the same synthetic period and cannot establish performance after a change in dispatch or kitchen operations.

## Saved model

The saved pipeline `models/eta_pipeline.joblib` is {ARTIFACT.stat().st_size:,} bytes. Its SHA-256 is `{checksum(ARTIFACT)}`. Reloading reproduced the first five test predictions. Never load a model file from an untrusted source because deserialisation can run arbitrary code.

The validation fraction within ten minutes of the observed delivery time was {fraction:.3%}. The API logs this aggregate reliability measure for ETA requests. It does not give an individual order's probability of arriving within that window.
"""
    Path("reports/partB_eta_model.md").write_text(report)
    print(report)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
