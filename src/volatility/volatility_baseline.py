"""Build the original 8-hour baseline and the 2024–2025 development sample."""

import numpy as np
import pandas as pd

from ..hourly_market_data import EPS, HAR, PRICE, ROOT, spot_price_features
from .volatility_forecast import predict_variance, qlike_loss

POSITION = ["oi_change_1d", "oi_zscore", "oi_intrabar_vol", "taker_mean", "top_position"]


def load_development_inputs():
    """Read the historical spot and perpetual-futures input CSVs."""
    prices = pd.read_csv(ROOT / "data/prices_8h.csv", parse_dates=["timestamp"])
    metrics = pd.read_csv(ROOT / "data/metrics_5m.csv", parse_dates=["create_time"])
    return prices, metrics


def build_baseline_dataset(prices, metrics):
    """Align 8-hour variance and positioning features with the next-day target."""
    prices = prices.set_index("timestamp").sort_index()
    steps = prices.index.to_series().diff().iloc[1:]
    if prices.index.has_duplicates or not steps.eq(pd.Timedelta(hours=8)).all():
        raise ValueError("Prices must have unique, consecutive 8h timestamps")
    if not prices[["open", "high", "low", "close", "volume"]].gt(0).all().all():
        raise ValueError("Non-positive price or volume")
    high_valid = prices.high.ge(prices[["open", "close"]].max(axis=1))
    low_valid = prices.low.le(prices[["open", "close"]].min(axis=1))
    if not (high_valid & low_valid).all():
        raise ValueError("Invalid OHLC bars")

    data = prices.copy()
    squared_returns = np.log(data.close).diff().pow(2)
    for days in (1, 7, 30):
        variance = squared_returns.rolling(3 * days).sum() / days
        data[f"rv_{days}d"] = variance
        data[f"log_rv_{days}d"] = np.log(variance.clip(lower=EPS))
    data = data.join(spot_price_features(data))
    data["ewma"] = 3 * squared_returns.ewm(halflife=21, adjust=False, min_periods=90).mean()
    data["target"] = pd.concat(
        [squared_returns.shift(-offset) for offset in (1, 2, 3)], axis=1
    ).sum(axis=1, min_count=3)

    metrics = metrics.set_index("create_time").sort_index()
    if metrics.index.has_duplicates:
        raise ValueError("Duplicate metric timestamps")
    metrics = metrics.loc[data.index.min() - pd.Timedelta(hours=8):data.index.max()].copy()
    invalid_interest = metrics.sum_open_interest.le(0)
    quality = {
        "raw_metrics_rows": len(metrics),
        "nonpositive_oi_rows": int(invalid_interest.sum()),
    }
    metrics.loc[invalid_interest, "sum_open_interest"] = np.nan
    interest = metrics.sum_open_interest
    interest_by_bar = interest.resample("8h", closed="left", label="right")
    counts = interest_by_bar.count()
    closing_interest = interest_by_bar.last().where(counts >= 90)
    data["oi_change_1d"] = closing_interest.pct_change(3, fill_method=None)
    interest_window = closing_interest.rolling(90, min_periods=60)
    data["oi_zscore"] = (closing_interest - interest_window.mean()) / interest_window.std()
    changes = np.log(interest).diff().where(
        metrics.index.to_series().diff().eq(pd.Timedelta(minutes=5))
    )
    data["oi_intrabar_vol"] = (
        changes.resample("8h", closed="left", label="right").std().where(counts >= 90)
    )

    for source, name, aggregation in (
        ("sum_taker_long_short_vol_ratio", "taker_mean", "mean"),
        ("sum_toptrader_long_short_ratio", "top_position", "last"),
    ):
        values = np.log(metrics[source].where(metrics[source] > 0))
        groups = values.resample("8h", closed="left", label="right")
        data[name] = groups.agg(aggregation).where(groups.count() >= 90)

    data = data.replace([np.inf, -np.inf], np.nan)
    quality["incomplete_oi_bars"] = int(counts.lt(90).sum())
    quality["price_rows"] = len(data)
    quality["eligible_price_rows"] = int(
        data[PRICE + ["target", "ewma"]].notna().all(axis=1).sum()
    )
    quality["eligible_joint_rows"] = int(
        data[PRICE + POSITION + ["target", "ewma"]].notna().all(axis=1).sum()
    )
    return data, quality


def forecast_development(data):
    """Compare variance models on the same 2024–2025 forecast timestamps."""
    data = data.dropna(subset=PRICE + POSITION + ["target", "ewma"])
    predictions, folds = [], []
    for start in pd.date_range("2024-01-01", "2025-10-01", freq="QS", tz="UTC"):
        end = start + pd.DateOffset(months=3)
        train = data.loc[data.index + pd.Timedelta(hours=24) < start]
        test = data.loc[(data.index >= start) & (data.index < end)]
        if len(train) < 300 or test.empty:
            raise ValueError("Insufficient fold history")

        prediction = pd.DataFrame({
            "actual": test.target,
            "Historical": train.target.mean(),
            "Persistence": test.rv_1d,
            "EWMA": test.ewma,
        })
        for name, columns in (
            ("HAR", HAR),
            ("HAR + price", PRICE),
            ("HAR + price + positioning", PRICE + POSITION),
        ):
            prediction[name] = predict_variance(train, test, columns)
        prediction["fold"] = start.isoformat()
        predictions.append(prediction)
        folds.append({
            "start": start,
            "train_end": train.index.max(),
            "n_train": len(train),
            "n_test": len(test),
        })
    return pd.concat(predictions).rename_axis("timestamp"), pd.DataFrame(folds)


def summarize_development(predictions):
    """Report loss and calibration by development year and across both years."""
    models = predictions.columns.difference(["actual", "fold"])
    rows = []
    for period, sample in (
        ("all", predictions),
        ("2024", predictions.loc["2024"]),
        ("2025", predictions.loc["2025"]),
    ):
        actual = sample.actual
        for model in models:
            forecast = sample[model]
            log_error = np.log(actual.clip(lower=EPS)) - np.log(forecast.clip(lower=EPS))
            rows.append({
                "period": period,
                "model": model,
                "n": len(sample),
                "qlike": qlike_loss(actual, forecast).mean(),
                "variance_mse": (actual - forecast).pow(2).mean(),
                "log_mse": log_error.pow(2).mean(),
                "predicted_to_realized_variance": forecast.mean() / actual.mean(),
            })
    return pd.DataFrame(rows)
