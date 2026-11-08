from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from volatility import EPS, HAR, PRICE, ROOT, losses
from volatility_hourly import download_month, hourly_features

MODELS = ['EWMA', 'HAR', 'HAR + price']
DAY = pd.Timedelta(days=1)


def load_prices():
    months = pd.period_range('2023-01', '2026-09', freq='M').astype(str)
    with ThreadPoolExecutor(max_workers=4) as pool:
        prices = pd.concat(pool.map(download_month, months), ignore_index=True)

    time = prices.pop('time')
    time_ms = time.where(time < 10**14, time // 1000)
    prices.index = pd.DatetimeIndex(
        pd.to_datetime(time_ms, unit='ms', utc=True) + pd.Timedelta(hours=1),
        name='timestamp',
    )
    grid = pd.date_range(
        '2023-01-01 01:00', '2026-10-01', freq='h', tz='UTC', name='timestamp'
    )
    if prices.index.has_duplicates or not prices.index.isin(grid).all():
        raise ValueError('Invalid hourly timestamps')
    if not prices[['high', 'low', 'close']].gt(0).all().all():
        raise ValueError('Invalid prices')
    return prices.reindex(grid)


def build_features(prices):
    groups = prices.resample('8h', label='right', closed='right')
    bars = groups.agg({'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'})
    bars = bars.where(groups.close.count().eq(8), axis=0)
    data = hourly_features(prices).reindex(bars.index)

    range_variance = np.log(bars.high / bars.low).pow(2) / (4 * np.log(2))
    for days in [1, 7]:
        variance = range_variance.rolling(3 * days).sum() / days
        data[f'log_range_{days}d'] = np.log(variance.clip(lower=EPS))
    data['volume_relative'] = np.log(bars.volume / bars.volume.rolling(90).median())
    data['return_1d'] = np.log(bars.close / bars.close.shift(3))

    return data.replace([np.inf, -np.inf], np.nan).dropna(
        subset=PRICE + ['target', 'ewma']
    )


def predict_2026(data):
    predictions = []
    for start in pd.date_range('2026-01-01', '2026-07-01', freq='QS', tz='UTC'):
        end = start + pd.DateOffset(months=3)
        train = data.loc[data.index + DAY < start]
        test = data.loc[(data.index >= start) & (data.index < end)]
        if train.empty or test.empty:
            raise ValueError('Incomplete validation fold')

        result = pd.DataFrame({'actual': test.target, 'EWMA': test.ewma})
        log_target = np.log(train.target.clip(lower=EPS))
        for name, columns in [('HAR', HAR), ('HAR + price', PRICE)]:
            model = make_pipeline(StandardScaler(), Ridge(alpha=100))
            model.fit(train[columns], log_target)
            correction = np.exp(log_target - model.predict(train[columns])).mean()
            result[name] = np.exp(model.predict(test[columns])) * correction

        result['quarter'] = f'{start.year}Q{start.quarter}'
        predictions.append(result)
    return pd.concat(predictions)


def summarize(predictions):
    rows = []
    for period, sample in [('all', predictions), *predictions.groupby('quarter')]:
        for model in MODELS:
            rows.append({
                'period': period,
                'model': model,
                'n': len(sample),
                'qlike': losses(sample.actual, sample[model]).mean(),
                'variance_ratio': sample[model].mean() / sample.actual.mean(),
            })
    return pd.DataFrame(rows)


def weekly_intervals(predictions):
    weeks = predictions.index.tz_localize(None).to_period('W')
    scores = {model: losses(predictions.actual, predictions[model]) for model in MODELS}
    rng = np.random.default_rng(42)
    rows = []
    for model, baseline in [('HAR', 'EWMA'), ('HAR + price', 'HAR')]:
        difference = scores[model] - scores[baseline]
        blocks = difference.groupby(weeks).agg(['sum', 'size'])
        draws = rng.integers(len(blocks), size=(2000, len(blocks)))
        sampled = blocks['sum'].to_numpy()[draws].sum(axis=1)
        counts = blocks['size'].to_numpy()[draws].sum(axis=1)
        low, high = np.quantile(sampled / counts, [0.025, 0.975])
        rows.append({
            'model': model,
            'baseline': baseline,
            'mean_qlike_difference': difference.mean(),
            'lower_95': low,
            'upper_95': high,
        })
    return pd.DataFrame(rows)


def main():
    predictions = predict_2026(build_features(load_prices()))
    summary = summarize(predictions)
    intervals = weekly_intervals(predictions)

    output = ROOT / 'results/validation_2026'
    output.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output / 'predictions.csv')
    summary.to_csv(output / 'metrics.csv', index=False)
    intervals.to_csv(output / 'uncertainty.csv', index=False)

    print(summary.round(4).to_string(index=False))
    print('\n' + intervals.round(4).to_string(index=False))


if __name__ == '__main__':
    main()