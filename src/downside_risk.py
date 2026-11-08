import os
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

from validate_volatility import load_prices
from volatility import HAR, POSITION, PRICE, ROOT, build_data
from volatility_hourly import hourly_features

HORIZON = 72
METRIC_COLUMNS = [
    'create_time',
    'sum_open_interest',
    'sum_toptrader_long_short_ratio',
    'sum_taker_long_short_vol_ratio',
]
MODELS = {
    'Realized volatility': HAR,
    'Price': PRICE,
    'Price + positioning': PRICE + POSITION,
}


def download_metrics(day):
    name = f'BTCUSDT-metrics-{day}.zip'
    path = ROOT / 'data/metrics_archives' / name
    cached = path.is_file()
    if cached:
        payload = path.read_bytes()
    else:
        url = f'https://data.binance.vision/data/futures/um/daily/metrics/BTCUSDT/{name}'
        try:
            with urlopen(url, timeout=25) as response:
                payload = response.read()
        except HTTPError as error:
            if error.code == 404:
                return None
            raise

    with ZipFile(BytesIO(payload)) as archive:
        with archive.open(name.replace('.zip', '.csv')) as csv:
            frame = pd.read_csv(csv, usecols=METRIC_COLUMNS)
    if not cached:
        temporary = path.with_suffix(f'.{os.getpid()}.tmp')
        temporary.write_bytes(payload)
        temporary.replace(path)
    return frame


def load_metrics():
    (ROOT / 'data/metrics_archives').mkdir(parents=True, exist_ok=True)
    days = pd.date_range('2026-01-01', '2026-09-30').strftime('%Y-%m-%d')
    with ThreadPoolExecutor(max_workers=12) as pool:
        recent = list(pool.map(download_metrics, days))
    historical = pd.read_csv(ROOT / 'data/metrics_5m.csv', usecols=METRIC_COLUMNS)
    metrics = pd.concat([historical, *recent], ignore_index=True)
    metrics['create_time'] = pd.to_datetime(metrics.create_time, utc=True, format='mixed')
    metrics = metrics.drop_duplicates('create_time', keep=False)
    # Allow five minutes between a metric timestamp and its availability.
    metrics['create_time'] += pd.Timedelta(minutes=5)
    return metrics


def build_downside_data(prices, metrics):
    bars = prices.resample('8h', label='right', closed='right').agg({
        'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum',
    })
    data, _ = build_data(bars.reset_index(), metrics)
    data[HAR] = hourly_features(prices)[HAR].reindex(data.index)

    future_low = prices.low.rolling(HORIZON).min().shift(-HORIZON)
    breach = future_low.le(0.95 * prices.close).where(future_low.notna() & prices.close.notna())
    data['breach'] = breach.reindex(data.index)
    return data.dropna(subset=PRICE + ['breach'])


def predict(data):
    data = data.dropna(subset=POSITION)
    horizon = pd.Timedelta(hours=HORIZON)
    forecasts = []
    for start in pd.date_range('2024-01-01', '2026-07-01', freq='QS', tz='UTC'):
        end = start + pd.DateOffset(months=3)
        train = data.loc[data.index + horizon < start]
        test = data.loc[(data.index >= start) & (data.index < end)]
        if train.breach.nunique() < 2 or test.empty:
            raise ValueError('Incomplete downside fold')

        actual = train.breach.astype(int)
        result = pd.DataFrame({'actual': test.breach.astype(int), 'Historical': actual.mean()})
        for name, columns in MODELS.items():
            model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1))
            model.fit(train[columns], actual)
            result[name] = model.predict_proba(test[columns])[:, 1]
        forecasts.append(result)
    return pd.concat(forecasts)


def summarize(predictions):
    rows = []
    for year, sample in predictions.groupby(predictions.index.year):
        for model in ['Historical', *MODELS]:
            rows.append({
                'year': year,
                'model': model,
                'n': len(sample),
                'event_rate': sample.actual.mean(),
                'average_precision': average_precision_score(sample.actual, sample[model]),
                'brier': (sample.actual - sample[model]).pow(2).mean(),
            })
    return pd.DataFrame(rows)


def positioning_intervals(predictions):
    actual = predictions.actual.to_numpy()
    price = predictions['Price'].to_numpy()
    positioning = predictions['Price + positioning'].to_numpy()
    brier_difference = (actual - positioning)**2 - (actual - price)**2
    block = (predictions.index - predictions.index[0]) // pd.Timedelta(days=14)
    groups = [np.flatnonzero(block == value) for value in np.unique(block)]
    rng = np.random.default_rng(42)

    def ap_difference(idx):
        return (average_precision_score(actual[idx], positioning[idx])
                - average_precision_score(actual[idx], price[idx]))

    draws = []
    for choices in rng.integers(len(groups), size=(2000, len(groups))):
        idx = np.concatenate([groups[choice] for choice in choices])
        if actual[idx].min() != actual[idx].max():
            draws.append([ap_difference(idx), brier_difference[idx].mean()])
    low, high = np.quantile(draws, [0.025, 0.975], axis=0)
    return pd.DataFrame({
        'metric': ['average_precision', 'brier'],
        'positioning_minus_price': [ap_difference(np.arange(len(actual))), brier_difference.mean()],
        'lower_95': low,
        'upper_95': high,
    })


def main():
    data = build_downside_data(load_prices(), load_metrics())
    predictions = predict(data)
    summary = summarize(predictions)
    intervals = positioning_intervals(predictions.loc['2026'])

    output = ROOT / 'results/downside'
    output.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output / 'predictions.csv')
    summary.to_csv(output / 'metrics.csv', index=False)
    intervals.to_csv(output / 'uncertainty_2026.csv', index=False)

    print(f"2026 shared dates: {len(predictions.loc['2026'])}/{len(data.loc['2026'])}")
    print(summary.round(4).to_string(index=False))
    print('\n' + intervals.round(4).to_string(index=False))


if __name__ == '__main__':
    main()