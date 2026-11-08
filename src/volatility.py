from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
EPS = 1e-10
HAR = ['log_rv_1d', 'log_rv_7d', 'log_rv_30d']
PRICE = HAR + ['log_range_1d', 'log_range_7d', 'volume_relative', 'return_1d']
POSITION = ['oi_change_1d', 'oi_zscore', 'oi_intrabar_vol', 'taker_mean', 'top_position']


def build_data(prices, metrics):
    prices = prices.set_index('timestamp').sort_index()
    if prices.index.has_duplicates or not prices.index.to_series().diff().iloc[1:].eq(pd.Timedelta(hours=8)).all():
        raise ValueError('Prices must have unique, consecutive 8h timestamps')
    if not (prices[['open', 'high', 'low', 'close', 'volume']] > 0).all().all():
        raise ValueError('Non-positive price or volume')
    if not ((prices.high >= prices[['open', 'close']].max(axis=1)) & (prices.low <= prices[['open', 'close']].min(axis=1))).all():
        raise ValueError('Invalid OHLC bars')
    d = prices.copy()
    r = np.log(d.close).diff()
    for days in [1, 7, 30]:
        d[f'rv_{days}d'] = r.pow(2).rolling(3 * days).sum() / days
        d[f'log_rv_{days}d'] = np.log(d[f'rv_{days}d'].clip(lower=EPS))
    range_variance = np.log(d.high / d.low).pow(2) / (4 * np.log(2))
    for days in [1, 7]:
        d[f'log_range_{days}d'] = np.log((range_variance.rolling(3 * days).sum() / days).clip(lower=EPS))
    d['volume_relative'] = np.log(d.volume / d.volume.rolling(90).median())
    d['return_1d'] = np.log(d.close / d.close.shift(3))
    d['ewma'] = 3 * r.pow(2).ewm(halflife=21, adjust=False, min_periods=90).mean()
    d['target'] = pd.concat([r.shift(-i).pow(2) for i in [1, 2, 3]], axis=1).sum(axis=1, min_count=3)

    m = metrics.set_index('create_time').sort_index()
    if m.index.has_duplicates:
        raise ValueError('Duplicate metric timestamps')
    m = m.loc[d.index.min() - pd.Timedelta(hours=8):d.index.max()].copy()
    invalid = m.sum_open_interest.le(0)
    quality = {'raw_metrics_rows': len(m), 'nonpositive_oi_rows': int(invalid.sum())}
    m.loc[invalid, 'sum_open_interest'] = np.nan
    oi = m.sum_open_interest
    rs = oi.resample('8h', closed='left', label='right')
    count = rs.count()
    oi8 = rs.last().where(count >= 90)
    d['oi_change_1d'] = oi8.pct_change(3, fill_method=None)
    d['oi_zscore'] = (oi8 - oi8.rolling(90, min_periods=60).mean()) / oi8.rolling(90, min_periods=60).std()
    changes = np.log(oi).diff().where(m.index.to_series().diff().eq(pd.Timedelta(minutes=5)))
    d['oi_intrabar_vol'] = changes.resample('8h', closed='left', label='right').std().where(count >= 90)
    for source, dest, aggregate in [('sum_taker_long_short_vol_ratio', 'taker_mean', 'mean'), ('sum_toptrader_long_short_ratio', 'top_position', 'last')]:
        values = np.log(m[source].where(m[source] > 0))
        grouped = values.resample('8h', closed='left', label='right')
        d[dest] = getattr(grouped, aggregate)().where(grouped.count() >= 90)
    d = d.replace([np.inf, -np.inf], np.nan)
    quality['incomplete_oi_bars'] = int(count.lt(90).sum())
    quality['price_rows'] = len(d)
    quality['eligible_price_rows'] = int(d[PRICE + ['target', 'ewma']].notna().all(axis=1).sum())
    quality['eligible_joint_rows'] = int(d[PRICE + POSITION + ['target', 'ewma']].notna().all(axis=1).sum())
    return d, quality


def forecast(data):
    # Common sample makes the positioning ablation directly comparable.
    d = data.dropna(subset=PRICE + POSITION + ['target', 'ewma']).copy()
    rows, folds = [], []
    for start in pd.date_range('2024-01-01', '2025-10-01', freq='QS', tz='UTC'):
        train = d[d.index + pd.Timedelta(hours=24) < start]
        test = d[(d.index >= start) & (d.index < start + pd.DateOffset(months=3))]
        if len(train) < 300 or test.empty:
            raise ValueError('Insufficient fold history')
        prediction = pd.DataFrame({'actual': test.target, 'Historical': train.target.mean(), 'Persistence': test.rv_1d, 'EWMA': test.ewma})
        y = np.log(train.target.clip(lower=EPS))
        for name, columns in {'HAR': HAR, 'HAR + price': PRICE, 'HAR + price + positioning': PRICE + POSITION}.items():
            model = make_pipeline(StandardScaler(), Ridge(alpha=100))
            model.fit(train[columns], y)
            # Training-only smearing converts log predictions to variance units.
            correction = np.exp(y - model.predict(train[columns])).mean()
            prediction[name] = np.exp(model.predict(test[columns])) * correction
        prediction['fold'] = start.isoformat()
        rows.append(prediction)
        folds.append({'start': start, 'train_end': train.index.max(), 'n_train': len(train), 'n_test': len(test)})
    return pd.concat(rows).rename_axis('timestamp'), pd.DataFrame(folds)


def losses(actual, prediction):
    ratio = np.maximum(actual, EPS) / np.maximum(prediction, EPS)
    return ratio - np.log(ratio) - 1


def evaluate(pred):
    models = pred.columns.difference(['actual', 'fold'])
    rows = []
    for label, part in [('all', pred), ('2024', pred.loc['2024']), ('2025', pred.loc['2025'])]:
        for name in models:
            rows.append({'period': label, 'model': name, 'n': len(part), 'qlike': losses(part.actual, part[name]).mean(), 'variance_mse': ((part.actual-part[name])**2).mean(), 'log_mse': ((np.log(part.actual.clip(lower=EPS))-np.log(part[name].clip(lower=EPS)))**2).mean(), 'predicted_to_realized_variance': part[name].mean()/part.actual.mean()})
    return pd.DataFrame(rows)


def uncertainty(pred):
    rng = np.random.default_rng(42)
    rows = []
    for model, baseline in [('HAR', 'EWMA'), ('HAR + price', 'HAR'), ('HAR + price + positioning', 'HAR + price')]:
        diff = losses(pred.actual, pred[model]) - losses(pred.actual, pred[baseline])
        # Calendar-week clusters preserve adjacent overlapping forecast windows.
        week = pred.index.tz_localize(None).to_period('W')
        grouped = pd.DataFrame({'loss': diff.to_numpy(), 'week': week}).groupby('week').loss.agg(['sum', 'count'])
        indices = rng.integers(0, len(grouped), size=(2000, len(grouped)))
        draws = grouped['sum'].to_numpy()[indices].sum(axis=1)/grouped['count'].to_numpy()[indices].sum(axis=1)
        low, high = np.quantile(draws, [.025, .975])
        rows.append({'model': model, 'baseline': baseline, 'mean_qlike_difference': diff.mean(), 'lower_95': low, 'upper_95': high})
    return pd.DataFrame(rows)


def main():
    out = ROOT / 'results'
    out.mkdir(exist_ok=True)
    prices = pd.read_csv(ROOT / 'data/prices_8h.csv', parse_dates=['timestamp'])
    metrics = pd.read_csv(ROOT / 'data/metrics_5m.csv', parse_dates=['create_time'])
    data, quality = build_data(prices, metrics)
    pred, folds = forecast(data)
    summary = evaluate(pred)
    data.to_csv(out / 'dataset.csv', index_label='timestamp')
    pred.to_csv(out / 'predictions.csv')
    folds.to_csv(out / 'folds.csv', index=False)
    summary.to_csv(out / 'metrics.csv', index=False)
    uncertainty(pred).to_csv(out / 'uncertainty.csv', index=False)
    (out / 'quality.json').write_text(json.dumps(quality, indent=2))
    print(summary.pivot(index='model', columns='period', values='qlike').round(3).to_string())


if __name__ == '__main__':
    main()
