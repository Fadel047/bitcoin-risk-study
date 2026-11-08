from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

from volatility import ROOT, EPS, build_data, forecast, evaluate, uncertainty


def download_month(month):
    name = f"BTCUSDT-1h-{month}.zip"
    cache = ROOT / "data/hourly_archives"
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / name

    if not path.exists():
        url = (
            "https://data.binance.vision/data/spot/monthly/klines/"
            f"BTCUSDT/1h/{name}"
        )
        with urlopen(url, timeout=60) as response:
            content = response.read()

        with ZipFile(BytesIO(content)) as archive:
            if archive.testzip() is not None:
                raise ValueError("Invalid archive")

        path.write_bytes(content)

    with ZipFile(path) as archive:
        return pd.read_csv(
            archive.open(name.replace(".zip", ".csv")),
            header=None,
            usecols=range(6),
            names=["time", "open", "high", "low", "close", "volume"],
        )


def hourly_features(prices):
    squared_returns = np.log(prices.close).diff().pow(2)
    data = pd.DataFrame(index=prices.index)

    for days in [1, 7, 30]:
        data[f"rv_{days}d"] = (
            squared_returns.rolling(24 * days).sum() / days
        )
        data[f"log_rv_{days}d"] = np.log(
            data[f"rv_{days}d"].clip(lower=EPS)
        )

    data["ewma"] = 24 * squared_returns.ewm(
        halflife=168,
        adjust=False,
        min_periods=720,
    ).mean()

    # Sum of squared returns over the next 24 hours.
    data["target"] = squared_returns.rolling(24).sum().shift(-24)

    return data


def main():
    months = pd.period_range(
        "2023-01", "2025-12", freq="M"
    ).astype(str)

    with ThreadPoolExecutor(max_workers=4) as pool:
        prices = pd.concat(
            pool.map(download_month, months),
            ignore_index=True,
        )

    # Binance spot timestamps use microseconds from 2025 onward.
    time_ms = prices.pop("time")
    time_ms = time_ms.where(time_ms < 1e14, time_ms // 1000)

    prices.index = pd.DatetimeIndex(
        pd.to_datetime(time_ms, unit="ms", utc=True)
        + pd.Timedelta(hours=1),
        name="timestamp",
    )
    prices = prices.sort_index()

    expected = pd.date_range(
        "2023-01-01 01:00",
        "2026-01-01 00:00",
        freq="h",
        tz="UTC",
    )

    missing = expected.difference(prices.index)
    extra = prices.index.difference(expected)
    duplicates = prices.index[prices.index.duplicated()]

    if len(extra) or len(duplicates):
        raise ValueError("Invalid timestamps")

    if not (prices[["open", "high", "low", "close"]] > 0).all().all():
        raise ValueError("Invalid prices")

    prices = prices.reindex(expected)
    prices.index.name = "timestamp"

    print(f"Missing hourly bars: {len(missing)}")
    prices.to_csv(ROOT / "data/prices_1h.csv")

    spot = pd.read_csv(
        ROOT / "data/prices_8h.csv",
        parse_dates=["timestamp"],
    )
    metrics = pd.read_csv(
        ROOT / "data/metrics_5m.csv",
        parse_dates=["create_time"],
    )
    data, _ = build_data(spot, metrics)

    if not np.allclose(
        prices.close.reindex(data.index),
        data.close,
        rtol=0,
        atol=0.02,
    ):
        raise ValueError("Hourly and 8h closes differ")

    hourly = hourly_features(prices).reindex(data.index)
    data[hourly.columns] = hourly

    predictions, folds = forecast(data)
    summary = evaluate(predictions)
    intervals = uncertainty(predictions)

    output = ROOT / "results/hourly"
    output.mkdir(parents=True, exist_ok=True)

    predictions.to_csv(output / "predictions.csv")
    folds.to_csv(output / "folds.csv", index=False)
    summary.to_csv(output / "metrics.csv", index=False)
    intervals.to_csv(output / "uncertainty.csv", index=False)

    print(
        summary.pivot(
            index="model",
            columns="period",
            values="qlike",
        ).round(3).to_string()
    )
    print("\n" + intervals.round(4).to_string(index=False))


if __name__ == "__main__":
    main()