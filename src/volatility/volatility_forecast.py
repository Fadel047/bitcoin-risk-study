"""Fit and evaluate forecasts of realized variance."""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..hourly_market_data import (
    EPS,
    FORECAST_HOURS,
    HAR,
    PRICE,
    hourly_variance_features,
    spot_price_features)

HORIZON = pd.Timedelta(hours=24)
VALIDATION_QUARTERS = pd.date_range("2026-01-01", "2026-07-01", freq="QS", tz="UTC")
VARIANCE_MODELS = ("EWMA", "HAR", "HAR + price")
VARIANCE_COMPARISONS = (("HAR", "EWMA"), ("HAR + price", "HAR"))
DEVELOPMENT_COMPARISONS = VARIANCE_COMPARISONS + (
    ("HAR + price + positioning", "HAR + price"),
)


def build_volatility_features(prices):
    """Align hourly variance and spot predictors with the 8-hour forecast schedule."""
    groups = prices.resample("8h", label="right", closed="right")
    bars = groups.agg({"high": "max", "low": "min", "close": "last", "volume": "sum"})
    bars = bars.where(groups.close.count().eq(8), axis=0)
    data = hourly_variance_features(prices).reindex(bars.index)
    data = data.join(spot_price_features(bars))
    return data.replace([np.inf, -np.inf], np.nan).dropna(subset=PRICE + ["target", "ewma"])


def fit_log_variance(train, columns, model, target="target"):
    """Fit a model on log variance and estimate its back-transform correction."""
    features = train[columns]
    log_target = np.log(train[target].clip(lower=EPS))
    model.fit(features, log_target)
    correction = np.exp(log_target - model.predict(features)).mean()
    return model, correction


def predict_variance(train, test, columns, target="target"):
    """Fit a log-variance ridge model and return forecasts in variance units."""
    model = make_pipeline(StandardScaler(), Ridge(alpha=100))
    model, correction = fit_log_variance(train, columns, model, target)
    return np.exp(model.predict(test[columns])) * correction


def quarterly_folds(data, quarters):
    """Split each quarter from training targets that finished before it started."""
    for start in quarters:
        end = start + pd.DateOffset(months=3)
        train = data.loc[data.index + HORIZON < start]
        test = data.loc[(data.index >= start) & (data.index < end)]
        if train.empty or test.empty:
            raise ValueError(f"Incomplete fold at {start.date()}")
        yield start, train, test


def forecast_2026(data):
    """Generate expanding-window forecasts for the three 2026 test quarters."""
    predictions = []
    for start, train, test in quarterly_folds(data, VALIDATION_QUARTERS):
        result = pd.DataFrame({"actual": test.target, "EWMA": test.ewma})
        for name, columns in (("HAR", HAR), ("HAR + price", PRICE)):
            result[name] = predict_variance(train, test, columns)
        result["quarter"] = f"{start.year}Q{start.quarter}"
        predictions.append(result)
    return pd.concat(predictions)


def qlike_loss(actual, prediction):
    """Compute QLIKE loss with a floor for very small variances."""
    ratio = np.maximum(actual, EPS) / np.maximum(prediction, EPS)
    return ratio - np.log(ratio) - 1


def summarize_validation(predictions):
    """Report pooled and quarterly QLIKE and variance ratios."""
    rows = []
    for period, sample in [("all", predictions), *predictions.groupby("quarter")]:
        for model in VARIANCE_MODELS:
            rows.append({
                "period": period,
                "model": model,
                "n": len(sample),
                "qlike": qlike_loss(sample.actual, sample[model]).mean(),
                "variance_ratio": sample[model].mean() / sample.actual.mean(),
            })
    return pd.DataFrame(rows)


def weekly_qlike_intervals(predictions, comparisons=VARIANCE_COMPARISONS):
    """Bootstrap paired differences in QLIKE by calendar week."""
    weeks = predictions.index.tz_localize(None).to_period("W")
    rng = np.random.default_rng(42)
    rows = []
    for model, baseline in comparisons:
        difference = (
            qlike_loss(predictions.actual, predictions[model])
            - qlike_loss(predictions.actual, predictions[baseline])
        )
        blocks = difference.groupby(weeks).agg(["sum", "size"])
        draws = rng.integers(len(blocks), size=(2000, len(blocks)))
        sampled = blocks["sum"].to_numpy()[draws].sum(axis=1)
        counts = blocks["size"].to_numpy()[draws].sum(axis=1)
        low, high = np.quantile(sampled / counts, [0.025, 0.975])
        rows.append({
            "model": model,
            "baseline": baseline,
            "mean_qlike_difference": difference.mean(),
            "lower_95": low,
            "upper_95": high,
        })
    return pd.DataFrame(rows)


def diagnose_development_forecasts(predictions):
    """Check variance calibration and QLIKE gains by UTC forecast hour."""
    models = (*VARIANCE_MODELS, "HAR + price + positioning")
    variances = predictions[["actual", *models]]
    if predictions.index.has_duplicates or not np.isfinite(variances).all().all():
        raise ValueError("Invalid predictions")
    if not variances.gt(0).all().all():
        raise ValueError("Non-positive variance")

    calibration, by_hour = [], []
    for year, group in predictions.groupby(predictions.index.year):
        for model in models:
            calibration.append({
                "year": year,
                "model": model,
                "variance_ratio": group[model].mean() / group.actual.mean(),
                "qlike": qlike_loss(group.actual, group[model]).mean(),
            })

        scheduled = group[group.index.hour.isin(FORECAST_HOURS)]
        for hour, sample in scheduled.groupby(scheduled.index.hour):
            scores = {model: qlike_loss(sample.actual, sample[model]).mean() for model in models}
            by_hour.append({
                "year": year,
                "hour_utc": hour,
                "n": len(sample),
                "HAR_vs_EWMA_pct": 100 * (1 - scores["HAR"] / scores["EWMA"]),
                "price_vs_HAR_pct": 100 * (1 - scores["HAR + price"] / scores["HAR"]),
                "positioning_vs_price_pct": 100 * (
                    1 - scores["HAR + price + positioning"] / scores["HAR + price"]
                ),
            })
    return pd.DataFrame(calibration), pd.DataFrame(by_hour)
