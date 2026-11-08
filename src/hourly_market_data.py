"""Load BTCUSDT spot bars and build features from market data."""

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EPS = 1e-10
FORECAST_HOURS = (0, 8, 16)
HAR = ["log_rv_1d", "log_rv_7d", "log_rv_30d"]
PRICE = HAR + ["log_range_1d", "log_range_7d", "volume_relative", "return_1d"]


def cache_archive(path, content):
    """Write a complete download before making it available in the cache."""
    temporary = NamedTemporaryFile(dir=path.parent, delete=False)
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            temporary.write(content)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def read_hourly_month(month):
    """Read one month of hourly spot bars, downloading it on a cache miss."""
    name = f"BTCUSDT-1h-{month}.zip"
    cache = ROOT / "data/hourly_archives"
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / name

    if not path.exists():
        url = f"https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/1h/{name}"
        with urlopen(url, timeout=60) as response:
            content = response.read()
        with ZipFile(BytesIO(content)) as archive:
            if archive.testzip() is not None:
                raise ValueError("Invalid hourly archive")
        cache_archive(path, content)

    with ZipFile(path) as archive, archive.open(name.replace(".zip", ".csv")) as bars:
        return pd.read_csv(
            bars,
            header=None,
            usecols=range(6),
            names=["time", "open", "high", "low", "close", "volume"],
        )


def load_hourly_prices(last_month="2026-09"):
    """Index hourly closes in UTC and leave missing bars empty."""
    months = pd.period_range("2023-01", last_month, freq="M")
    with ThreadPoolExecutor(max_workers=4) as pool:
        prices = pd.concat(pool.map(read_hourly_month, months.astype(str)), ignore_index=True)

    time = prices.pop("time")
    time_ms = time.where(time < 10**14, time // 1000)
    prices.index = pd.DatetimeIndex(
        pd.to_datetime(time_ms, unit="ms", utc=True) + pd.Timedelta(hours=1),
        name="timestamp",
    )
    grid = pd.date_range(
        "2023-01-01 01:00",
        (months[-1] + 1).start_time,
        freq="h",
        tz="UTC",
        name="timestamp",
    )
    if prices.index.has_duplicates or not prices.index.isin(grid).all():
        raise ValueError("Invalid hourly timestamps")
    if not prices[["open", "high", "low", "close"]].gt(0).all().all():
        raise ValueError("Invalid prices")
    return prices.reindex(grid)


def hourly_variance_features(prices):
    """Build variance predictors and the next-24-hour target from hourly returns."""
    squared_returns = np.log(prices.close).diff().pow(2)
    data = pd.DataFrame(index=prices.index)
    for days in (1, 7, 30):
        variance = squared_returns.rolling(24 * days).sum() / days
        data[f"rv_{days}d"] = variance
        data[f"log_rv_{days}d"] = np.log(variance.clip(lower=EPS))

    data["ewma"] = 24 * squared_returns.ewm(
        halflife=168, adjust=False, min_periods=720
    ).mean()
    data["target"] = squared_returns.rolling(24).sum().shift(-24)
    return data


def spot_price_features(bars):
    """Compute range, volume and return predictors from 8-hour spot bars."""
    features = pd.DataFrame(index=bars.index)
    range_variance = np.log(bars.high / bars.low).pow(2) / (4 * np.log(2))
    for days in (1, 7):
        variance = range_variance.rolling(3 * days).sum() / days
        features[f"log_range_{days}d"] = np.log(variance.clip(lower=EPS))
    features["volume_relative"] = np.log(bars.volume / bars.volume.rolling(90).median())
    features["return_1d"] = np.log(bars.close / bars.close.shift(3))
    return features
