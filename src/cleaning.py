"""Cleaning and split-specific statistics for the order audit."""
import pandas as pd

NUMERIC = ["distance_km", "prep_time_min", "rider_load"]
NULLABLE = NUMERIC + ["weather"]
CITIES = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}


def record(log, step, frame):
    log.append((step, len(frame), int(frame[NULLABLE].isna().sum().sum())))


def normalize_city(city):
    return city.str.strip().str.title().replace({"Bangalore": "Bengaluru"})


def parse_times(series):
    iso = series.str.contains("-", regex=False)
    result = pd.to_datetime(series[iso], format="%Y-%m-%d %H:%M")
    european = pd.to_datetime(series[~iso], format="%d/%m/%Y %H:%M")
    return pd.concat([result, european]).reindex(series.index)


def clean_orders(df):
    log = []
    record(log, "Raw", df)
    df = df.drop_duplicates(keep="first").copy()
    record(log, "1. Deduplicate", df)
    df["city"] = normalize_city(df.city)
    df["weather"] = df.weather.str.strip().replace("NA", pd.NA)
    record(log, "2. Standardise strings", df)
    df["order_value_inr"] = (df.order_value_inr.astype(str)
                             .str.replace("INR ", "", regex=False)
                             .str.replace(",", "", regex=False).astype(float))
    df["order_ts"] = parse_times(df.order_ts)
    record(log, "3. Convert types", df)
    df = df.loc[~(df["items"].eq(0) | df.distance_km.lt(0))].copy()
    record(log, "4. Remove impossible orders", df)
    assert not df.duplicated().any()
    assert set(df.city) == CITIES
    assert df["items"].ge(1).all() and df.distance_km.dropna().gt(0).all()
    assert df.order_ts.notna().all()
    assert df.order_ts.between("2026-01-01", "2026-04-30 23:59").all()
    assert pd.api.types.is_numeric_dtype(df.order_value_inr)
    df.attrs["audit"] = log
    return df


def fences(train):
    q1, q3 = train.order_value_inr.quantile([0.25, 0.75])
    margin = 1.5 * (q3 - q1)
    return q1 - margin, q3 + margin


def flag_outliers(train, test):
    lower, upper = fences(train)
    return tuple(frame.assign(is_value_outlier=(~frame.order_value_inr.between(
        lower, upper)).astype(int)) for frame in (train, test))


def impute_train_test(train, test):
    values = train[NUMERIC].median().to_dict()
    values["weather"] = train.weather.mode().iloc[0]
    filled = tuple(frame.fillna(values) for frame in (train, test))
    assert all(not frame.isna().any().any() for frame in filled)
    return filled
