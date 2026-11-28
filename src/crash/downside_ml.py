"""Regularized tree models for downside probabilities."""
from itertools import product
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from .downside_statistical import MODELS
from .downside_risk import DOWNSIDE_HOURS

FAMILIES = ('HAR', 'Price', 'All')
HORIZON = pd.Timedelta(hours=DOWNSIDE_HOURS)
TEST_START = pd.Timestamp('2026-01-01', tz='UTC')


def configurations():
    configs = {}
    for family in FAMILIES:
        for depth, leaf in product((2, 4, 6), (30, 100)):
            configs[f'RF|{family}|{depth}|{leaf}'] = ('RF', family, depth, leaf)
        for depth, rounds, child in product((1, 2, 3), (50, 150), (10, 30)):
            configs[f'XGB|{family}|{depth}|{rounds}|{child}'] = ('XGB', family, depth, rounds, child)
    return configs


def make_model(config):
    kind, _, depth, *params = config
    if kind == 'RF':
        return RandomForestClassifier(n_estimators=150, max_depth=depth,
            min_samples_leaf=params[0], max_features=1.0, random_state=42, n_jobs=1)
    if kind == 'XGB':
        rounds, child = params
        return XGBClassifier(n_estimators=rounds, max_depth=depth,
            min_child_weight=child, learning_rate=.03, reg_lambda=10,
            subsample=.8, objective='binary:logistic', eval_metric='logloss',
            tree_method='hist', random_state=42, n_jobs=1)
    raise ValueError('Unknown model')


def predict_ml(data, quarters, configs):
    forecasts = []
    for start in quarters:
        train = data.loc[data.index + HORIZON < start]
        test = data.loc[(data.index >= start) & (data.index < start + pd.DateOffset(months=3))]
        y = train.breach.astype(int)
        if y.nunique() < 2 or test.empty:
            raise ValueError('Incomplete downside fold')
        result = pd.DataFrame({'actual': test.breach.astype(int), 'Historical': y.mean()})
        for name, config in configs.items():
            columns = MODELS[config[1]]
            model = make_model(config)
            model.fit(train[columns], y)
            result[name] = model.predict_proba(test[columns])[:, 1]
        forecasts.append(result)
    return pd.concat(forecasts)


def select_configs(tuning, configs):
    ranked = tuning.loc[tuning.model.isin(configs)].copy()
    ranked['algorithm'] = ranked.model.map(lambda name: configs[name][0])
    ranked['family'] = ranked.model.map(lambda name: configs[name][1])
    return ranked.sort_values('brier', kind='stable').drop_duplicates(['algorithm', 'family'])
