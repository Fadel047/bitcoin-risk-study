import numpy as np
import pandas as pd
import pytest
from src.crash.downside_ml import configurations, predict_ml, select_configs, HORIZON
from src.crash.downside_statistical import MODELS


@pytest.mark.parametrize('config', [('RF', 'HAR', 2, 30), ('XGB', 'HAR', 1, 10, 10)])
def test_probabilities_and_temporal_split(config):
    rng = np.random.default_rng(42)
    index = pd.date_range('2023-01-01', periods=600, freq='8h', tz='UTC')
    data = pd.DataFrame(rng.normal(size=(len(index), len(MODELS['HAR']))), index=index, columns=MODELS['HAR'])
    data['breach'] = rng.random(len(index)) < .2
    start = pd.Timestamp('2023-04-01', tz='UTC')
    result = predict_ml(data, [start], {'model': config})
    changed = data.copy()
    mask = data.index + HORIZON >= start
    changed.loc[mask, 'breach'] = ~changed.loc[mask, 'breach']
    other = predict_ml(changed, [start], {'model': config})
    pd.testing.assert_frame_equal(result.drop(columns='actual'), other.drop(columns='actual'))
    assert result.model.between(0, 1).all()
    assert result.index.min() >= start
    assert result.index.max() < start + pd.DateOffset(months=3)


def test_selection_uses_brier_per_algorithm_and_family():
    configs = configurations()
    tuning = pd.DataFrame({'model': list(configs), 'brier': np.arange(len(configs))[::-1]})
    best = select_configs(tuning, configs)
    assert len(best) == 6
    for row in best.itertuples():
        group = [name for name, cfg in configs.items() if cfg[:2] == configs[row.model][:2]]
        assert row.brier == tuning.loc[tuning.model.isin(group), 'brier'].min()
