"""Estimate the probability of a 72-hour downside barrier breach."""

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from urllib.error import HTTPError
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..hourly_market_data import HAR, PRICE, ROOT, cache_archive, hourly_variance_features
from ..volatility.volatility_baseline import POSITION, build_baseline_dataset

DOWNSIDE_HOURS = 72
BARRIER_RATIO = 0.95
RESEARCH_QUARTERS = pd.date_range("2024-01-01", "2026-07-01", freq="QS", tz="UTC")
METRIC_COLUMNS = [
    "create_time",
    "sum_open_interest",
    "sum_toptrader_long_short_ratio",
    "sum_taker_long_short_vol_ratio",
]
MODELS = {
    "Realized volatility": HAR,
    "Price": PRICE,
    "Price + positioning": PRICE + POSITION,
}


def read_daily_positioning(day):
    """Read a daily futures-metrics archive, downloading it on a cache miss."""
    name = f"BTCUSDT-metrics-{day}.zip"
    path = ROOT / "data/metrics_archives" / name
    cached = path.is_file()
    if cached:
        payload = path.read_bytes()
    else:
        url = f"https://data.binance.vision/data/futures/um/daily/metrics/BTCUSDT/{name}"
        try:
            with urlopen(url, timeout=25) as response:
                payload = response.read()
        except HTTPError as error:
            if error.code == 404:
                return None
            raise

    with ZipFile(BytesIO(payload)) as archive, archive.open(name.replace(".zip", ".csv")) as csv:
        frame = pd.read_csv(csv, usecols=METRIC_COLUMNS)
    if not cached:
        cache_archive(path, payload)
    return frame


def load_positioning_metrics():
    """Combine historical and 2026 metrics with a five-minute availability delay."""
    historical = pd.read_csv(ROOT / "data/metrics_5m.csv", usecols=METRIC_COLUMNS)
    (ROOT / "data/metrics_archives").mkdir(parents=True, exist_ok=True)
    days = pd.date_range("2026-01-01", "2026-09-30").strftime("%Y-%m-%d")
    with ThreadPoolExecutor(max_workers=12) as pool:
        recent = list(pool.map(read_daily_positioning, days))
    metrics = pd.concat([historical, *recent], ignore_index=True)
    metrics["create_time"] = pd.to_datetime(metrics.create_time, utc=True, format="mixed")
    metrics = metrics.drop_duplicates("create_time", keep=False)
    metrics["create_time"] += pd.Timedelta(minutes=5)
    return metrics


def future_hourly_low(prices, hours):
    """Find the lowest price in the next complete hourly window."""
    return prices.low.rolling(hours).min().shift(-hours)


def build_downside_features(prices, metrics):
    """Align price and positioning features with future 72-hour breach labels."""
    bars = prices.resample("8h", label="right", closed="right").agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    })
    data, _ = build_baseline_dataset(bars.reset_index(), metrics)
    data[HAR] = hourly_variance_features(prices)[HAR].reindex(data.index)

    future_low = future_hourly_low(prices, DOWNSIDE_HOURS)
    breach = future_low.le(BARRIER_RATIO * prices.close).where(
        future_low.notna() & prices.close.notna()
    )
    data["breach"] = breach.reindex(data.index)
    return data.dropna(subset=PRICE + ["breach"])


def forecast_direct_downside(data):
    """Fit quarterly logistic forecasts and a historical-frequency benchmark."""
    data = data.dropna(subset=POSITION)
    horizon = pd.Timedelta(hours=DOWNSIDE_HOURS)
    forecasts = []
    for start in RESEARCH_QUARTERS:
        end = start + pd.DateOffset(months=3)
        train = data.loc[data.index + horizon < start]
        test = data.loc[(data.index >= start) & (data.index < end)]
        if train.breach.nunique() < 2 or test.empty:
            raise ValueError("Incomplete downside fold")

        actual = train.breach.astype(int)
        result = pd.DataFrame({"actual": test.breach.astype(int), "Historical": actual.mean()})
        for name, columns in MODELS.items():
            model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1))
            model.fit(train[columns], actual)
            result[name] = model.predict_proba(test[columns])[:, 1]
        forecasts.append(result)
    return pd.concat(forecasts)


def summarize_direct_downside(predictions):
    """Report yearly event frequency, average precision and Brier loss."""
    rows = []
    for year, sample in predictions.groupby(predictions.index.year):
        for model in ("Historical", *MODELS):
            rows.append({
                "year": year,
                "model": model,
                "n": len(sample),
                "event_rate": sample.actual.mean(),
                "average_precision": average_precision_score(sample.actual, sample[model]),
                "brier": (sample.actual - sample[model]).pow(2).mean(),
            })
    return pd.DataFrame(rows)


def downside_score_intervals(predictions, baseline, model):
    """Bootstrap average-precision and Brier differences in 14-day blocks."""
    actual = predictions.actual.to_numpy()
    reference = predictions[baseline].to_numpy()
    challenger = predictions[model].to_numpy()
    brier_difference = (actual - challenger)**2 - (actual - reference)**2
    block = (predictions.index - predictions.index[0]) // pd.Timedelta(days=14)
    groups = [np.flatnonzero(block == value) for value in np.unique(block)]
    rng = np.random.default_rng(42)

    def score_difference(indices):
        """Score both paired differences on one resampled index."""
        precision_difference = (
            average_precision_score(actual[indices], challenger[indices])
            - average_precision_score(actual[indices], reference[indices])
        )
        return precision_difference, brier_difference[indices].mean()

    draws = []
    for choices in rng.integers(len(groups), size=(2000, len(groups))):
        indices = np.concatenate([groups[choice] for choice in choices])
        if actual[indices].min() != actual[indices].max():
            draws.append(score_difference(indices))
    if not draws:
        raise ValueError("Need both outcomes for bootstrap")
    low, high = np.quantile(draws, [0.025, 0.975], axis=0)
    return pd.DataFrame({
        "metric": ["average_precision", "brier"],
        "difference": score_difference(np.arange(len(actual))),
        "lower_95": low,
        "upper_95": high,
    })
