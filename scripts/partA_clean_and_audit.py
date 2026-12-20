"""Build the canonical split and run the statistical audit from the repository root."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from src.cleaning import (NUMERIC, clean_orders, fences, flag_outliers, impute_train_test,
                          normalize_city, parse_times, record)


def prepare():
    raw = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])
    clean = clean_orders(raw)
    log = clean.attrs.pop("audit")
    train, test = train_test_split(clean, test_size=0.2, random_state=42,
                                   stratify=clean.cancelled)
    assert set(train.order_id).isdisjoint(test.order_id)
    train, test = flag_outliers(train, test)
    train_i, test_i = impute_train_test(train, test)
    for name, frame in [("train", train), ("test", test),
                        ("train_imputed", train_i), ("test_imputed", test_i)]:
        phase = "Impute" if "imputed" in name else "Flag outliers"
        record(log, phase + " / " + name, frame)
        frame.to_csv(f"data/{name}.csv", index=False)
    print(f"Cleaned {len(clean)} orders. Train {len(train)}, test {len(test)}.")
    return raw, log, train, test


def table(headers, rows):
    def line(row):
        return "| " + " | ".join(str(x) for x in row) + " |"
    return "\n".join([line(headers), line(["---"] * len(headers)), *map(line, rows)])


def frame_table(df):
    return table(df.columns, df.round(6).itertuples(index=False, name=None))


def quality(raw):
    d = raw.drop_duplicates()
    zero = d["items"].eq(0)
    negative = d.distance_km.lt(0)
    missing = d[NUMERIC].isna().any(axis=1)
    token = d.weather.eq("NA")
    dates = d.order_ts.str.contains("/", regex=False)
    cities = d.city.ne(normalize_city(d.city))
    text = d.order_value_inr.str.startswith("INR ")
    invalid = ~parse_times(d.order_ts).between("2026-01-01", "2026-04-30 23:59")
    return table(["Dimension", "Defect after deduplication", "Distinct rows", "Remedy"], [
        ["Accuracy", f"{zero.sum()} zero items, {negative.sum()} negative distances",
         (zero | negative).sum(), "Step 4 removed these orders"],
        ["Completeness", f"{missing.sum()} with blank measurements, {token.sum()} weather NA",
         (missing | token).sum(), "Step 2 exposed missing weather, then imputed after splitting"],
        ["Consistency", f"{dates.sum()} day-first dates, {cities.sum()} city variants, {text.sum()} currency strings",
         (dates | cities | text).sum(), "Step 2 normalised cities, step 3 parsed dates and amounts"],
        ["Timeliness", "Outside January–April 2026, including future dates as of December 2026",
         invalid.sum(), "Step 3 parsed both formats and the date assertion passed"]
    ])


def join_training():
    train = pd.read_csv("data/train_imputed.csv")
    restaurants = pd.read_csv("data/restaurants.csv")
    customers = pd.read_csv("data/customers.csv").drop(columns="city")
    joined = train.merge(restaurants, on="restaurant_id", how="left",
                         indicator="_merge_restaurant", validate="many_to_one")
    joined = joined.merge(customers, on="customer_id", how="left",
                          indicator="_merge_customer", validate="many_to_one")
    assert len(joined) == len(train)
    assert joined._merge_restaurant.eq("both").all() and joined._merge_customer.eq("both").all()
    return joined


def summaries(d):
    groups = d.groupby(["city", "weather"]).agg(
        mean_minutes=("delivery_time_min", "mean"),
        orders=("order_id", "size"), cancellation_rate=("cancelled", "mean"))
    late = d.delivery_time_min.gt(60).groupby(d.city).mean().mul(100)
    matrix = groups.mean_minutes.unstack()
    y = d.delivery_time_min.to_numpy()
    city = d.city.to_numpy()[:, None] == matrix.index.to_numpy()
    weather = d.weather.to_numpy()[:, None] == matrix.columns.to_numpy()
    pct = 100 * (city & (y > 60)[:, None]).sum(axis=0) / city.sum(axis=0)
    match = city[:, :, None] & weather[:, None, :]
    means = (match * y[:, None, None]).sum(axis=0) / match.sum(axis=0)
    errors = [np.abs(pct - late.to_numpy()).max(), np.abs(means - matrix.to_numpy()).max()]
    assert max(errors) <= 1e-6
    return [frame_table(groups.reset_index()), frame_table(late.rename("over_60_pct").reset_index()),
            "NumPy mean minutes by weather",
            frame_table(pd.DataFrame(means, index=matrix.index, columns=matrix.columns).reset_index()),
            f"Maximum absolute differences against pandas were {errors[0]:.4g} percentage points "
            f"for late orders and {errors[1]:.4g} minutes for the mean matrix."]


def explore(d):
    fields = d[["delivery_time_min", "order_value_inr"]]
    skew = pd.DataFrame({"original": fields.skew(), "natural_log": np.log(fields).skew()})
    predictors = d[["items", "order_value_inr", *NUMERIC, "promo_used"]]
    corr = predictors.corrwith(d.delivery_time_min).sort_values(key=abs, ascending=False)
    return ["## Skewness and Pearson correlation",
            frame_table(skew.rename_axis("field").reset_index()),
            "Three strongest absolute correlations with delivery time among numeric order inputs",
            frame_table(corr.head(3).rename("r").rename_axis("input").reset_index())]


def inference(d):
    alpha = 0.05
    y = d.delivery_time_min
    clear, rain = [y[d.weather == w] for w in ("clear", "rain")]
    diagnostics = []
    for weather, values in [("clear", clear), ("rain", rain)]:
        w, p = stats.shapiro(values.sample(500, random_state=42))
        diagnostics.append([weather, len(values), f"{values.mean():.4f}", f"{w:.6f}", p])
    rejected = [row[0] for row in diagnostics if row[-1] < alpha]
    for row in diagnostics:
        row[-1] = f"{row[-1]:.6g}"
    city_samples = [g.delivery_time_min for _, g in d.groupby("city")]
    if rejected:
        comparison = stats.mannwhitneyu(clear, rain, alternative="two-sided")
        cities = stats.kruskal(*city_samples)
        tests = ("Mann–Whitney U", "Kruskal–Wallis H")
        rationale = (f"Reject normality for {', '.join(rejected)}. Both comparisons use ranks "
                     "on all relevant training orders. A rank difference need not be a mean difference.")
        estimand = "distributions"
    else:
        comparison = stats.ttest_ind(clear, rain, equal_var=False)
        cities = stats.f_oneway(*city_samples)
        tests = ("Welch t", "One-way ANOVA F")
        rationale = "Neither normality test rejected, so both comparisons use group means."
        estimand = "means"
    observed = pd.crosstab(d.payment_mode, d.cancelled)
    chi, p_chi, df, expected = stats.chi2_contingency(observed)
    expected = pd.DataFrame(expected, index=observed.index, columns=observed.columns)
    margin = 1.96 * y.std(ddof=1) / np.sqrt(len(y))
    weather_decision = ("During rain, I would first increase the delivery fee by 2.5% to 5% and use the extra money to deploy additional drivers and riders. If I could not get more riders, I would reduce the delivery radius. I would test this fee range in a pilot to see whether it covers the extra staffing cost."
                        if comparison.pvalue < alpha else "The data give little evidence for separate weather estimates.")
    city_decision = ("Investigate variation across cities." if cities.pvalue < alpha else
                     "There is insufficient evidence to set different delivery promises by city alone.")
    payment_decision = ("Cancellation rates vary with payment method." if p_chi < alpha else
                        "There is insufficient evidence of different cancellation rates by payment method.")
    return [
        "## Inference on imputed training orders",
        "All tests use α = 0.05. The order-level analysis assumes independent observations. "
        "Repeated customers and restaurants could reduce the effective sample size.",
        "### Weather",
        "Shapiro–Wilk uses 500 randomly selected orders per group, seed 42. "
        "H0 assumes normal delivery times within the group. H1 assumes a departure from normality.",
        table(["Weather", "Full n", "Full mean (min)", "Sample W", "Sample p"], diagnostics),
        rationale,
        f"H0 assumes equal delivery time {estimand} for clear and rainy weather. "
        f"H1 assumes they differ. {tests[0]} = {comparison.statistic:.10g}, "
        f"p = {comparison.pvalue:.6g}. The observed rain minus clear mean difference is {rain.mean()-clear.mean():.2f} minutes. {weather_decision}",
        "A Type I error would mean reporting a weather difference when none exists. "
        "A Type II error would mean missing a real weather difference.",
        "### City",
        frame_table(d.groupby("city").delivery_time_min.mean().rename("mean_minutes").reset_index()),
        f"H0 assumes equal delivery time {estimand} across the five cities. "
        f"H1 allows at least one to differ. {tests[1]} = {cities.statistic:.6g}, "
        f"p = {cities.pvalue:.6g}. {city_decision}",
        "### Payment method and cancellation",
        "Observed counts by cancellation status (0 completed, 1 cancelled)",
        frame_table(observed.reset_index()), "Expected counts under independence",
        frame_table(expected.reset_index()),
        f"H0 assumes payment and cancellation are independent. H1 assumes an association. "
        f"χ²({df}) = {chi:.6g}, p = {p_chi:.6g}. {payment_decision} "
        "This association cannot establish causality. In practice, customers choose payment methods "
        "and the groups may differ in other ways, such as basket value.",
        "### Mean delivery time",
        f"n = {len(y)}, sample mean = {y.mean():.5f} minutes, sample SD = {y.std(ddof=1):.5f}. "
        f"Using x̄ ± 1.96s/√n gives a 95% confidence interval of "
        f"[{y.mean()-margin:.5f}, {y.mean()+margin:.5f}] minutes. "
        "Over repeated comparable samples, about 95% of intervals built this way would contain "
        "the population mean under the sampling assumptions."
    ]


def main():
    raw, log, train, test = prepare()
    d = join_training()
    lower, upper = fences(train)
    sections = [
        "# Part A · Order data audit",
        "## Cleaning and split",
        "Missing cells cover distance, preparation time, rider load and weather. "
        "The raw count excludes literal NA strings until step 2.",
        table(["Step", "Rows", "Missing cells"], log),
        f"All structural checks passed on {len(train)+len(test):,} cleaned orders. "
        "The 80/20 split stratifies on cancellation with seed 42. Only training data determined "
        "the fences, imputations, exploratory statistics and inference. The model inputs train.csv "
        "and test.csv retain missing values for pipeline imputation.",
        f"Training IQR fences (INR) were {lower:.2f} and {upper:.2f}. "
        f"Kept {train.is_value_outlier.sum()} training and {test.is_value_outlier.sum()} test "
        "orders outside the fences at their original values for anomaly detection.",
        table(["Field", "Training median or mode"],
              [[c, train[c].median()] for c in NUMERIC] + [["weather", train.weather.mode().iloc[0]]]),
        "## Source quality", quality(raw),
        "## Imputed training data",
        f"Both left joins preserved all {len(d):,} orders. Neither join had any unmatched keys.",
        *summaries(d), *explore(d), *inference(d)]
    report = "\n\n".join(sections) + "\n"
    with open("reports/partA_data_audit.md", "w", encoding="utf-8") as output:
        output.write(report)
    print(report)


if __name__ == "__main__":
    main()
