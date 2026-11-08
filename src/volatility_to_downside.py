import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from downside_risk import HORIZON
from validate_volatility import load_prices
from volatility import EPS, HAR, ROOT, losses
from volatility_hourly import hourly_features

BARRIER = 0.95
HOLDOUT_START = '2026-01-01'
LAST_QUARTER = '2026-07-01'
HORIZON_DELTA = pd.Timedelta(hours=HORIZON)


def forecast_variance(prices):
    data = hourly_features(prices)[HAR + ['ewma']].copy()
    squared = np.log(prices.close).diff().pow(2)
    future_low = prices.low.rolling(HORIZON).min().shift(-HORIZON)
    data['variance_72h'] = squared.rolling(HORIZON).sum().shift(-HORIZON)
    data['adverse_move'] = np.log(prices.close / future_low)
    data['actual'] = future_low.le(BARRIER * prices.close).astype(int)
    data = data.loc[data.index.hour.isin([0, 8, 16])].dropna()

    forecasts = []
    for start in pd.date_range('2024-01-01', LAST_QUARTER, freq='QS', tz='UTC'):
        end = start + pd.DateOffset(months=3)
        train = data.loc[data.index + HORIZON_DELTA < start]
        test = data.loc[(data.index >= start) & (data.index < end)]
        log_target = np.log(train.variance_72h.clip(lower=EPS))

        model = make_pipeline(StandardScaler(), Ridge(alpha=100))
        model.fit(train[HAR], log_target)
        correction = np.exp(log_target - model.predict(train[HAR])).mean()

        result = test[['actual', 'variance_72h', 'adverse_move']].copy()
        result['ewma_variance'] = (HORIZON / 24) * test.ewma
        result['har_variance'] = np.exp(model.predict(test[HAR])) * correction
        forecasts.append(result)
    return pd.concat(forecasts)


def empirical_probability(calibration, variance, column):
    moves = calibration.adverse_move / np.sqrt(calibration[column].clip(lower=EPS))
    threshold = -np.log(BARRIER) / np.sqrt(variance.clip(lower=EPS))
    count = len(moves) - np.searchsorted(np.sort(moves), threshold, side='left')
    return (count + 1) / (len(moves) + 2)


def predict_downside(forecasts, direct):
    data = forecasts.reindex(direct.index)
    if not data.actual.eq(direct.actual).all():
        raise ValueError('Downside labels differ')
    data['Direct logistic'] = direct['Realized volatility']

    predictions = []
    for start in pd.date_range(HOLDOUT_START, LAST_QUARTER, freq='QS', tz='UTC'):
        end = start + pd.DateOffset(months=3)
        calibration = data.loc[data.index + HORIZON_DELTA < start]
        test = data.loc[(data.index >= start) & (data.index < end)].copy()
        for label, column in [('EWMA scaled', 'ewma_variance'), ('HAR scaled', 'har_variance')]:
            test[label] = empirical_probability(calibration, test[column], column)
        test['Direct + HAR'] = 0.5 * (test['Direct logistic'] + test['HAR scaled'])
        predictions.append(test)
    return pd.concat(predictions)


def summarize(predictions):
    rows = []
    for model, variance in [
        ('Direct logistic', None),
        ('EWMA scaled', 'ewma_variance'),
        ('HAR scaled', 'har_variance'),
        ('Direct + HAR', None),
    ]:
        rows.append({
            'model': model,
            'n': len(predictions),
            'average_precision': average_precision_score(predictions.actual, predictions[model]),
            'brier': (predictions.actual - predictions[model]).pow(2).mean(),
            'qlike_72h': losses(predictions.variance_72h, predictions[variance]).mean()
            if variance else np.nan,
        })
    return pd.DataFrame(rows)


def blend_intervals(predictions):
    actual = predictions.actual.to_numpy()
    direct = predictions['Direct logistic'].to_numpy()
    blend = predictions['Direct + HAR'].to_numpy()
    brier_delta = (actual - blend)**2 - (actual - direct)**2
    block = (predictions.index - predictions.index[0]) // pd.Timedelta(days=14)
    groups = [np.flatnonzero(block == value) for value in np.unique(block)]

    def differences(idx):
        ap = (average_precision_score(actual[idx], blend[idx])
              - average_precision_score(actual[idx], direct[idx]))
        return ap, brier_delta[idx].mean()

    rng = np.random.default_rng(42)
    draws = []
    for choices in rng.integers(len(groups), size=(2000, len(groups))):
        idx = np.concatenate([groups[choice] for choice in choices])
        if actual[idx].min() != actual[idx].max():
            draws.append(differences(idx))
    low, high = np.quantile(draws, [0.025, 0.975], axis=0)
    return pd.DataFrame({
        'metric': ['average_precision', 'brier'],
        'blend_minus_direct': differences(np.arange(len(actual))),
        'lower_95': low,
        'upper_95': high,
    })


def main():
    direct = pd.read_csv(ROOT / 'results/downside/predictions.csv',
                         parse_dates=['timestamp']).set_index('timestamp').sort_index()
    forecasts = forecast_variance(load_prices())
    predictions = predict_downside(forecasts, direct)
    summary = summarize(predictions)
    intervals = blend_intervals(predictions)

    output = ROOT / 'results/volatility_to_downside'
    output.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output / 'predictions.csv')
    summary.to_csv(output / 'metrics.csv', index=False)
    intervals.to_csv(output / 'uncertainty_2026.csv', index=False)

    print(summary.round(4).to_string(index=False, na_rep='-'))
    print('\n' + intervals.round(4).to_string(index=False))


if __name__ == '__main__':
    main()