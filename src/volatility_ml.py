"""Fit, tune and evaluate XGBoost for the 24-hour variance study."""

from itertools import product

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from .hourly_market_data import HAR, PRICE
from .volatility_forecast import VALIDATION_QUARTERS, fit_log_variance, predict_variance, qlike_loss
from .volatility_gru import fit_gru, predict_gru


HORIZON = pd.Timedelta(hours=24)

def fit_xgboost(
    train, *, max_depth=2, n_estimators=100, columns=HAR):
    """Fit XGBoost on the selected log-variance predictors."""
    if train.empty:
        raise ValueError("Empty XGBoost training sample")

    model = XGBRegressor(
        objective="reg:squarederror",
        tree_method="hist",
        max_depth=max_depth,
        n_estimators=n_estimators,
        learning_rate=0.03,
        min_child_weight=25,
        reg_lambda=10,
        n_jobs=1,
        random_state=42,)

    return fit_log_variance(train, columns, model)

def quarterly_folds(data, quarters):
    """Split each quarter from training targets that finished before it started."""
    for start in quarters:
        end = start + pd.DateOffset(months=3)
        train = data.loc[data.index + HORIZON < start]
        test = data.loc[(data.index >= start) & (data.index < end)]
        if train.empty or test.empty:
            raise ValueError(f"Incomplete fold at {start.date()}")
        yield start, train, test


def predict_xgboost(train, test, *, max_depth, n_estimators, columns=HAR):
    """Fit XGBoost and return forecasts in variance units."""
    model, correction = fit_xgboost(
        train,
        max_depth=max_depth,
        n_estimators=n_estimators,
        columns=columns,)

    return np.exp(model.predict(test[columns])) * correction

def tune_xgboost(data):
    """Rank the candidates by pooled QLIKE across the 2024–2025 quarters."""
    development = data.loc[data.index + HORIZON < VALIDATION_QUARTERS[0]]
    quarters = pd.date_range("2024-01-01", "2025-10-01", freq="QS", tz="UTC")
    folds = list(quarterly_folds(development, quarters))
    n_forecasts = sum(len(validation) for _, _, validation in folds)

    scores = []
    for depth, trees in product((1, 2, 3), (100, 300)):
        losses = []
        for _, train, validation in folds:
            forecast = predict_xgboost(train, validation, max_depth=depth, n_estimators=trees)
            losses.append(qlike_loss(validation.target, forecast))
        scores.append({
            "max_depth": depth,
            "n_estimators": trees,
            "n": n_forecasts,
            "qlike": pd.concat(losses).mean(),
        })
    return pd.DataFrame(scores).sort_values("qlike", kind="stable", ignore_index=True)


def forecast_xgboost_2026(data, *, max_depth, n_estimators):
    """Refit HAR and XGBoost before each 2026 test quarter."""
    predictions = []
    for start, train, test in quarterly_folds(data, VALIDATION_QUARTERS):
        predictions.append(pd.DataFrame({
            "actual": test.target,
            "HAR": predict_variance(train, test, HAR),
            "XGBoost": predict_xgboost(train, test, max_depth=max_depth, n_estimators=n_estimators),
            "quarter": f"{start.year}Q{start.quarter}",
        }))
    return pd.concat(predictions)


def summarize_xgboost(predictions):
    """Report pooled and quarterly QLIKE for both models."""
    rows = []
    for period, sample in [("all", predictions), *predictions.groupby("quarter")]:
        rows.append({
            "period": period,
            "n": len(sample),
            "har_qlike": qlike_loss(sample.actual, sample["HAR"]).mean(),
            "xgboost_qlike": qlike_loss(sample.actual, sample["XGBoost"]).mean(),
        })
    return pd.DataFrame(rows)

def forecast_ml_2026(data, *, max_depth, n_estimators, hidden_size, epochs):
    """Compare volatility-only and price-enriched models."""
    predictions = []

    price_columns = list(dict.fromkeys([*HAR, *PRICE]))
    extra_columns = [column for column in PRICE if column not in HAR]

    for start, train, test in quarterly_folds(data, VALIDATION_QUARTERS):
        gru, correction = fit_gru(
            train,
            hidden_size=hidden_size,
            epochs=epochs,)

        gru_price, price_correction = fit_gru(
            train,
            hidden_size=hidden_size,
            epochs=epochs,
            extra_columns=extra_columns,)

        predictions.append(pd.DataFrame({
            "actual": test.target,

            "HAR": predict_variance(train, test, HAR),

            "HAR + price": predict_variance(
                train, test, price_columns),

            "XGBoost": predict_xgboost(
                train, test,
                max_depth=max_depth,
                n_estimators=n_estimators,),

            "XGBoost + price": predict_xgboost(
                train, test,
                max_depth=max_depth,
                n_estimators=n_estimators,
                columns=price_columns,),

            "GRU": predict_gru(gru, correction, test),

            "GRU + price": predict_gru(
                gru_price, price_correction, test),

            "quarter": f"{start.year}Q{start.quarter}",
        }))

    return pd.concat(predictions).sort_index()

def summarize_ml(predictions):
    """Report pooled and quarterly forecast metrics."""
    rows = []

    models = (
        "HAR",
        "HAR + price",
        "XGBoost",
        "XGBoost + price",
        "GRU",
        "GRU + price",)

    for period, sample in [("all", predictions),*predictions.groupby("quarter")]:
        for model in models:
            rows.append({
                "period": period,
                "model": model,
                "n": len(sample),
                "qlike": qlike_loss(
                    sample.actual, sample[model]
                ).mean(),
                "vr": sample[model].sum() / sample.actual.sum(),
            })

    return pd.DataFrame(rows)

def evaluate_gru_seeds(data, *, hidden_size=8, epochs=20):
    """Assess price-enriched GRU sensitivity to random initialization."""
    seeds = (42, 123, 456, 789, 2026)
    extra_columns = [column for column in PRICE if column not in HAR]
    folds = list(quarterly_folds(data, VALIDATION_QUARTERS))
    predictions = []

    for start, train, test in folds:
        result = pd.DataFrame({
            "actual": test.target,
            "HAR + price": predict_variance(train, test, PRICE),
            "quarter": f"{start.year}Q{start.quarter}",
        })

        for seed in seeds:
            model, correction = fit_gru(
                train,
                hidden_size=hidden_size,
                epochs=epochs,
                seed=seed,
                extra_columns=extra_columns,
            )
            result[f"GRU_{seed}"] = predict_gru(
                model, correction, test
            )

        predictions.append(result)

    return pd.concat(predictions).sort_index()


def summarize_gru_seeds(predictions):
    """Report forecast accuracy across GRU initializations."""
    rows = []
    baseline = qlike_loss(
        predictions.actual, predictions["HAR + price"]
    ).mean()

    for column in predictions.columns:
        if not column.startswith("GRU_"):
            continue

        score = qlike_loss(
            predictions.actual, predictions[column]
        ).mean()

        rows.append({
            "seed": int(column.split("_")[-1]),
            "n": len(predictions),
            "qlike": score,
            "vr": predictions[column].sum() / predictions.actual.sum(),
            "gain_vs_har_price_pct": 100 * (1 - score / baseline),
        })

    return pd.DataFrame(rows)