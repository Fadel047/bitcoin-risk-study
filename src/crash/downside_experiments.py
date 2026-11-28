"""Compare downside horizons and test variance-based breach probabilities."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .downside_risk import BARRIER_RATIO, DOWNSIDE_HOURS, RESEARCH_QUARTERS, future_hourly_low
from ..hourly_market_data import EPS, FORECAST_HOURS, HAR, hourly_variance_features
from ..volatility.volatility_forecast import VALIDATION_QUARTERS, predict_variance, qlike_loss

HORIZONS = (8, 24, 72, 168)
DOWNSIDE_WINDOW = pd.Timedelta(hours=DOWNSIDE_HOURS)


def forecast_72h_variance(prices):
    """Generate quarterly 72-hour variance forecasts from EWMA and HAR."""
    data = hourly_variance_features(prices)[HAR + ["ewma"]].copy()
    squared_returns = np.log(prices.close).diff().pow(2)
    future_low = future_hourly_low(prices, DOWNSIDE_HOURS)
    data["variance_72h"] = squared_returns.rolling(DOWNSIDE_HOURS).sum().shift(-DOWNSIDE_HOURS)
    data["adverse_move"] = np.log(prices.close / future_low)
    data["actual"] = future_low.le(BARRIER_RATIO * prices.close).astype(int)
    data = data.loc[data.index.hour.isin(FORECAST_HOURS)].dropna()

    forecasts = []
    for start in RESEARCH_QUARTERS:
        end = start + pd.DateOffset(months=3)
        train = data.loc[data.index + DOWNSIDE_WINDOW < start]
        test = data.loc[(data.index >= start) & (data.index < end)]
        result = test[["actual", "variance_72h", "adverse_move"]].copy()
        result["ewma_variance"] = (DOWNSIDE_HOURS / 24) * test.ewma
        result["har_variance"] = predict_variance(train, test, HAR, target="variance_72h")
        forecasts.append(result)
    return pd.concat(forecasts)


def calibrate_breach_probability(calibration, variance, column):
    """Convert a variance forecast into a probability using past adverse moves."""
    moves = calibration.adverse_move / np.sqrt(calibration[column].clip(lower=EPS))
    threshold = -np.log(BARRIER_RATIO) / np.sqrt(variance.clip(lower=EPS))
    count = len(moves) - np.searchsorted(np.sort(moves), threshold, side="left")
    return (count + 1) / (len(moves) + 2)


def forecast_downside_from_variance(variance_forecasts, direct_forecasts):
    """Compare calibrated probabilities and their blend with direct logistic forecasts."""
    data = variance_forecasts.reindex(direct_forecasts.index)
    if not data.actual.eq(direct_forecasts.actual).all():
        raise ValueError("Downside labels differ")
    data["Direct logistic"] = direct_forecasts["Realized volatility"]

    predictions = []
    for start in VALIDATION_QUARTERS:
        end = start + pd.DateOffset(months=3)
        calibration = data.loc[data.index + DOWNSIDE_WINDOW < start]
        test = data.loc[(data.index >= start) & (data.index < end)].copy()
        for label, column in (("EWMA scaled", "ewma_variance"), ("HAR scaled", "har_variance")):
            test[label] = calibrate_breach_probability(calibration, test[column], column)
        test["Direct + HAR"] = 0.5 * (test["Direct logistic"] + test["HAR scaled"])
        predictions.append(test)
    return pd.concat(predictions)


def summarize_variance_extension(predictions):
    """Score direct, variance-based and blended forecasts on shared dates."""
    rows = []
    for model, variance in (
        ("Direct logistic", None),
        ("EWMA scaled", "ewma_variance"),
        ("HAR scaled", "har_variance"),
        ("Direct + HAR", None),
    ):
        rows.append({
            "model": model,
            "n": len(predictions),
            "average_precision": average_precision_score(predictions.actual, predictions[model]),
            "brier": (predictions.actual - predictions[model]).pow(2).mean(),
            "qlike_72h": qlike_loss(predictions.variance_72h, predictions[variance]).mean()
            if variance else np.nan,
        })
    return pd.DataFrame(rows)


def forecast_downside_horizon(prices, features, hours):
    """Fit and score a logistic forecast for a single barrier horizon."""
    horizon = pd.Timedelta(hours=hours)
    future_low = future_hourly_low(prices, hours)
    breach = future_low.le(BARRIER_RATIO * prices.close).where(future_low.notna())
    data = features.assign(actual=breach).dropna()

    predictions = []
    for start in VALIDATION_QUARTERS:
        end = start + pd.DateOffset(months=3)
        train = data.loc[data.index + horizon < start]
        test = data.loc[(data.index >= start) & (data.index < end)]
        actual = train.actual.astype(int)
        if actual.nunique() < 2 or test.empty:
            raise ValueError(f"Incomplete {hours}h fold")
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1))
        model.fit(train[HAR], actual)
        predictions.append(pd.DataFrame({
            "actual": test.actual.astype(int),
            "historical": actual.mean(),
            "logistic": model.predict_proba(test[HAR])[:, 1],
        }))
    return pd.concat(predictions)


def summarize_horizon(sample, hours):
    """Measure event frequency and Brier skill with a 28-day block interval."""
    losses = pd.DataFrame({
        name: (sample.actual - sample[name]).pow(2)
        for name in ("historical", "logistic")
    })
    block = (sample.index - sample.index[0]) // pd.Timedelta(days=28)
    blocks = losses.groupby(block).sum().to_numpy()
    draws = np.random.default_rng(42).integers(len(blocks), size=(2000, len(blocks)))
    historical, logistic = blocks[draws].sum(axis=1).T
    low, high = np.quantile(100 * (1 - logistic / historical), [0.025, 0.975])
    brier = losses.mean()

    return {
        "horizon_hours": hours,
        "n": len(sample),
        "positive_windows": sample.actual.sum(),
        "event_rate_pct": 100 * sample.actual.mean(),
        "average_precision": average_precision_score(sample.actual, sample.logistic),
        "historical_brier": brier.historical,
        "logistic_brier": brier.logistic,
        "brier_skill_pct": 100 * (1 - brier.logistic / brier.historical),
        "skill_lower_95_pct": low,
        "skill_upper_95_pct": high,
    }


def compare_downside_horizons(prices):
    """Compare all barrier horizons on common forecast timestamps."""
    features = hourly_variance_features(prices)[HAR]
    features = features.loc[features.index.hour.isin(FORECAST_HOURS)]
    forecasts = {hours: forecast_downside_horizon(prices, features, hours) for hours in HORIZONS}

    dates = forecasts[HORIZONS[0]].index
    for frame in forecasts.values():
        dates = dates.intersection(frame.index)
    samples = {hours: frame.loc[dates] for hours, frame in forecasts.items()}
    summary = pd.DataFrame([summarize_horizon(sample, hours) for hours, sample in samples.items()])
    predictions = pd.concat([
        sample.assign(horizon_hours=hours) for hours, sample in samples.items()
    ])
    return predictions, summary
