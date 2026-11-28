import numpy as np
import pandas as pd
from src.crash.downside_statistical import build_features, predict, HAR
from src.crash.downside_risk import future_hourly_low


def prices_fixture():
    index = pd.date_range('2023-01-01 01:00', periods=2400, freq='h', tz='UTC')
    close = 100 * np.exp(np.random.default_rng(42).normal(0, .003, len(index)).cumsum())
    return pd.DataFrame({'close': close, 'high': close * 1.001, 'low': close * .999, 'volume': 10.}, index=index)


def test_features_do_not_use_future_prices():
    prices = prices_fixture()
    original = build_features(prices)
    t = original.index[len(original)//2]
    changed = prices.copy()
    changed.loc[changed.index > t, ['close', 'high', 'low']] *= .5
    updated = build_features(changed)
    pd.testing.assert_series_equal(original.loc[t].drop('breach'), updated.loc[t].drop('breach'))
    assert updated.loc[t, 'breach'] == True


def test_future_low_requires_complete_window():
    prices = prices_fixture()
    t = prices.index[800]
    prices.loc[t + pd.Timedelta(hours=1), 'low'] = np.nan
    assert pd.isna(future_hourly_low(prices, 72).loc[t])
    assert future_hourly_low(prices, 72).iloc[-72:].isna().all()


def test_training_excludes_unobserved_labels():
    data = build_features(prices_fixture())
    start = pd.Timestamp('2023-03-15', tz='UTC')
    train = data.index + pd.Timedelta(hours=72) < start
    data['breach'] = np.arange(len(data)) % 2 == 0
    result = predict(data, [start], {'HAR': (HAR, .1)})
    modified = data.copy()
    modified.loc[~train, 'breach'] = ~modified.loc[~train, 'breach']
    other = predict(modified, [start], {'HAR': (HAR, .1)})
    pd.testing.assert_frame_equal(result.drop(columns='actual'), other.drop(columns='actual'))
