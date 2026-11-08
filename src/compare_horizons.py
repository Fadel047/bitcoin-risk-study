import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from validate_volatility import load_prices
from volatility import HAR, ROOT
from volatility_hourly import hourly_features

HORIZONS = (8, 24, 72, 168)


def predict(prices, features, hours):
    horizon = pd.Timedelta(hours=hours)
    future_low = prices.low.rolling(hours).min().shift(-hours)
    breach = future_low.le(0.95 * prices.close).where(future_low.notna())
    data = features.assign(actual=breach).dropna()

    predictions = []
    for start in pd.date_range('2026-01-01', '2026-07-01', freq='QS', tz='UTC'):
        end = start + pd.DateOffset(months=3)
        train = data.loc[data.index + horizon < start]
        test = data.loc[(data.index >= start) & (data.index < end)]
        actual = train.actual.astype(int)
        if actual.nunique() < 2 or test.empty:
            raise ValueError(f'Incomplete {hours}h fold')
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1))
        model.fit(train[HAR], actual)
        predictions.append(pd.DataFrame({
            'actual': test.actual.astype(int),
            'historical': actual.mean(),
            'logistic': model.predict_proba(test[HAR])[:, 1],
        }))
    return pd.concat(predictions)


def summarize(sample, hours):
    losses = pd.DataFrame({
        name: (sample.actual - sample[name]).pow(2)
        for name in ('historical', 'logistic')
    })
    block = (sample.index - sample.index[0]) // pd.Timedelta(days=28)
    blocks = losses.groupby(block).sum().to_numpy()
    draws = np.random.default_rng(42).integers(len(blocks), size=(2000, len(blocks)))
    historical, logistic = blocks[draws].sum(axis=1).T
    lower, upper = np.quantile(100 * (1 - logistic / historical), [0.025, 0.975])
    brier = losses.mean()

    return {
        'horizon_hours': hours,
        'n': len(sample),
        'positive_windows': sample.actual.sum(),
        'event_rate_pct': 100 * sample.actual.mean(),
        'average_precision': average_precision_score(sample.actual, sample.logistic),
        'historical_brier': brier.historical,
        'logistic_brier': brier.logistic,
        'brier_skill_pct': 100 * (1 - brier.logistic / brier.historical),
        'skill_lower_95_pct': lower,
        'skill_upper_95_pct': upper,
    }


def main():
    prices = load_prices()
    features = hourly_features(prices)[HAR]
    features = features.loc[features.index.hour.isin([0, 8, 16])]
    forecasts = {hours: predict(prices, features, hours) for hours in HORIZONS}

    dates = forecasts[HORIZONS[0]].index
    for frame in forecasts.values():
        dates = dates.intersection(frame.index)
    samples = {hours: frame.loc[dates] for hours, frame in forecasts.items()}
    summary = pd.DataFrame([summarize(sample, hours) for hours, sample in samples.items()])

    output = ROOT / 'results/horizon_comparison'
    output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output / 'metrics.csv', index=False)
    predictions = pd.concat([sample.assign(horizon_hours=hours) for hours, sample in samples.items()])
    predictions.to_csv(output / 'predictions.csv')
    print(summary.round(4).to_string(index=False))


if __name__ == '__main__':
    main()