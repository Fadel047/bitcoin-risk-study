"""Run the volatility study and its exploratory downside analyses."""

import argparse
import json
from datetime import timedelta

import numpy as np
import pandas as pd

from src import downside_experiments, downside_risk, volatility_baseline, volatility_forecast
from src.hourly_market_data import HAR, ROOT, hourly_variance_features, load_hourly_prices

RESULTS = ROOT / "results"
VOLATILITY_ML_RESULTS = RESULTS / "volatility_ml"


def write_results(folder, predictions, **summaries):
    """Write timestamped predictions and their summary tables."""
    folder.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(folder / "predictions.csv")
    for name, table in summaries.items():
        table.to_csv(folder / f"{name}.csv", index=False)


def run_volatility():
    """Run the main 24-hour volatility validation on the 2026 quarters."""
    data = volatility_forecast.build_volatility_features(load_hourly_prices())
    predictions = volatility_forecast.forecast_2026(data)
    metrics = volatility_forecast.summarize_validation(predictions)
    intervals = volatility_forecast.weekly_qlike_intervals(predictions)
    write_results(
        RESULTS / "validation_2026", predictions, metrics=metrics, uncertainty=intervals
    )
    print(metrics.round(4).to_string(index=False))


def run_xgboost_training():
    """Fit XGBoost with fixed settings on targets available before 2026."""
    from src.volatility_ml import fit_xgboost

    cutoff = volatility_forecast.VALIDATION_QUARTERS[0]
    horizon = timedelta(hours=24)
    last_month = (cutoff - horizon).strftime("%Y-%m")
    data = volatility_forecast.build_volatility_features(load_hourly_prices(last_month))
    train = data.loc[data.index + horizon < cutoff]
    model, correction = fit_xgboost(train)

    last_target_end = train.index[-1] + horizon
    fitted_variance = np.exp(model.predict(train[HAR].tail(1))[0]) * correction
    print(
        f"n_train={len(train)} last_target_end={last_target_end.isoformat()} "
        f"fitted_variance={fitted_variance:.6g}"
    )


def run_gru_training():
    """Fit a small GRU with fixed settings on targets available before 2026."""
    from torch import set_num_threads

    from src.volatility_neural import build_neural_features, fit_network, predict_network

    set_num_threads(1)
    cutoff = volatility_forecast.VALIDATION_QUARTERS[0]
    horizon = timedelta(hours=24)
    last_month = (cutoff - horizon).strftime("%Y-%m")
    data = build_neural_features(load_hourly_prices(last_month))
    train = data.loc[data.index + horizon < cutoff]
    model, correction = fit_network(train)

    forecast = predict_network(model, correction, train)
    train_qlike = volatility_forecast.qlike_loss(train.target, forecast).mean()
    last_target_end = train.index[-1] + horizon
    print(
        f"n_train={len(train)} last_target_end={last_target_end.isoformat()} "
        f"train_qlike={train_qlike:.6f}"
    )


def run_gru_tuning():
    """Tune the GRU on development quarters and save the ranked settings."""
    from torch import set_num_threads

    from src.volatility_neural import build_neural_features, tune_gru

    set_num_threads(1)
    cutoff = volatility_forecast.VALIDATION_QUARTERS[0]
    last_month = (cutoff - timedelta(hours=24)).strftime("%Y-%m")
    data = build_neural_features(load_hourly_prices(last_month))
    tuning = tune_gru(data)

    VOLATILITY_ML_RESULTS.mkdir(parents=True, exist_ok=True)
    tuning.to_csv(VOLATILITY_ML_RESULTS / "gru_tuning.csv", index=False)
    print(tuning.round(6).to_string(index=False))

def run_xgboost_tuning():
    """Tune XGBoost on the 2024–2025 quarters and save the ranked settings."""
    from src.volatility_ml import tune_xgboost

    cutoff = volatility_forecast.VALIDATION_QUARTERS[0]
    last_month = (cutoff - timedelta(hours=24)).strftime("%Y-%m")
    data = volatility_forecast.build_volatility_features(load_hourly_prices(last_month))
    tuning = tune_xgboost(data)

    VOLATILITY_ML_RESULTS.mkdir(parents=True, exist_ok=True)
    tuning.to_csv(VOLATILITY_ML_RESULTS / "tuning.csv", index=False)
    print(tuning.round(6).to_string(index=False))


def run_gru_robustness():
    """Evaluate GRU forecast sensitivity to random seeds."""
    from torch import set_num_threads

    from src.volatility_neural import build_neural_features
    from src.volatility_ml import (
        evaluate_gru_seeds,
        summarize_gru_seeds,)

    set_num_threads(1)

    data = build_neural_features(load_hourly_prices())
    predictions = evaluate_gru_seeds(data)
    metrics = summarize_gru_seeds(predictions)

    comparisons = tuple(
        (column, "HAR + price")
        for column in predictions.columns
        if column.startswith("GRU_")
    )

    intervals = volatility_forecast.weekly_qlike_intervals(
        predictions, comparisons
    )

    write_results(
        VOLATILITY_ML_RESULTS / "gru_robustness",
        predictions,
        metrics=metrics,
        uncertainty=intervals,
    )

    print(metrics.round(6).to_string(index=False))
    print(intervals.round(6).to_string(index=False))

    seed_columns = [
    column for column in predictions.columns
    if column.startswith("GRU_")]

    predictions["GRU Ensemble"] = predictions[seed_columns].mean(axis=1)

    ensemble_metrics = pd.DataFrame([{
        "model": "GRU Ensemble",
        "n": len(predictions),
        "qlike": volatility_forecast.qlike_loss(
            predictions.actual, predictions["GRU Ensemble"]
        ).mean(),
        "vr": predictions["GRU Ensemble"].sum() / predictions.actual.sum(),
    }])

    ensemble_intervals = volatility_forecast.weekly_qlike_intervals(
        predictions, (("GRU Ensemble", "HAR + price"),)
    )

    folder = VOLATILITY_ML_RESULTS / "gru_robustness"

    predictions.to_csv(folder / "ensemble_predictions.csv")
    ensemble_metrics.to_csv(folder / "ensemble_metrics.csv", index=False)
    ensemble_intervals.to_csv(folder / "ensemble_uncertainty.csv", index=False)

    print(ensemble_metrics.round(6).to_string(index=False))
    print(ensemble_intervals.round(6).to_string(index=False))


def run_volatility_ml():
    """Compare HAR, XGBoost and GRU on the 2026 quarters."""
    from torch import set_num_threads

    from src.volatility_neural import build_neural_features
    from src.volatility_ml import forecast_ml_2026, summarize_ml

    set_num_threads(1)

    xgb_path = VOLATILITY_ML_RESULTS / "tuning.csv"
    gru_path = VOLATILITY_ML_RESULTS / "gru_tuning.csv"

    if not xgb_path.is_file() or not gru_path.is_file():
        raise SystemExit("Missing ML tuning results.")

    xgb_tuning = pd.read_csv(xgb_path)
    gru_tuning = pd.read_csv(gru_path)

    best_xgb = xgb_tuning.loc[xgb_tuning["qlike"].idxmin()]
    best_gru = gru_tuning.loc[gru_tuning["qlike"].idxmin()]

    data = build_neural_features(load_hourly_prices())

    predictions = forecast_ml_2026(
        data,
        max_depth=int(best_xgb["max_depth"]),
        n_estimators=int(best_xgb["n_estimators"]),
        hidden_size=int(best_gru["hidden_size"]),
        epochs=int(best_gru["epochs"]),
    )

    metrics = summarize_ml(predictions)

    intervals = volatility_forecast.weekly_qlike_intervals(
    predictions,
    (
        ("XGBoost", "HAR"),
        ("GRU", "HAR"),
        ("GRU", "XGBoost"),
        ("HAR + price", "HAR"),
        ("XGBoost + price", "XGBoost"),
        ("GRU + price", "GRU"),
        ("XGBoost + price", "HAR + price"),
        ("GRU + price", "HAR + price"),
        ("GRU + price", "HAR"),
        ("GRU + price", "XGBoost + price"),
),)

    write_results(
    VOLATILITY_ML_RESULTS / "price_comparison",
        predictions,
        metrics=metrics,
        uncertainty=intervals,
    )

    print(metrics.round(6).to_string(index=False))
    print(intervals.round(6).to_string(index=False))

def run_development(use_hourly):
    """Replay the 2024–2025 experiments with 8-hour or hourly variance inputs."""
    spot, metrics = volatility_baseline.load_development_inputs()
    data, quality = volatility_baseline.build_baseline_dataset(spot, metrics)
    if use_hourly:
        prices = load_hourly_prices("2025-12")
        if not np.allclose(prices.close.reindex(data.index), data.close, rtol=0, atol=0.02):
            raise ValueError("Hourly and 8h closes differ")
        hourly = hourly_variance_features(prices).reindex(data.index)
        data[hourly.columns] = hourly

    predictions, folds = volatility_baseline.forecast_development(data)
    summary = volatility_baseline.summarize_development(predictions)
    intervals = volatility_forecast.weekly_qlike_intervals(
        predictions, volatility_forecast.DEVELOPMENT_COMPARISONS
    )
    tables = {"metrics": summary, "folds": folds, "uncertainty": intervals}
    folder = RESULTS / "hourly" if use_hourly else RESULTS
    if use_hourly:
        tables["calibration"], tables["daily_robustness"] = (
            volatility_forecast.diagnose_development_forecasts(predictions)
        )
    write_results(folder, predictions, **tables)
    if not use_hourly:
        data.to_csv(folder / "dataset.csv", index_label="timestamp")
        (folder / "quality.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")
    print(summary.pivot(index="model", columns="period", values="qlike").round(3).to_string())


def run_downside():
    """Run the 72-hour logistic forecasts and test the variance-based extension."""
    prices = load_hourly_prices()
    metrics = downside_risk.load_positioning_metrics()
    data = downside_risk.build_downside_features(prices, metrics)
    direct = downside_risk.forecast_direct_downside(data)
    direct_metrics = downside_risk.summarize_direct_downside(direct)
    positioning_intervals = downside_risk.downside_score_intervals(
        direct.loc["2026"], "Price", "Price + positioning"
    ).rename(columns={"difference": "positioning_minus_price"})

    variance = downside_experiments.forecast_72h_variance(prices)
    extension = downside_experiments.forecast_downside_from_variance(variance, direct)
    extension_metrics = downside_experiments.summarize_variance_extension(extension)
    blend_intervals = downside_risk.downside_score_intervals(
        extension, "Direct logistic", "Direct + HAR"
    ).rename(columns={"difference": "blend_minus_direct"})

    write_results(
        RESULTS / "downside",
        direct,
        metrics=direct_metrics,
        uncertainty_2026=positioning_intervals,
    )
    write_results(
        RESULTS / "volatility_to_downside",
        extension,
        metrics=extension_metrics,
        uncertainty_2026=blend_intervals,
    )
    print(direct_metrics.round(4).to_string(index=False))
    print()
    print(extension_metrics.round(4).to_string(index=False, na_rep="-"))


def run_horizon_comparison():
    """Compare four downside horizons at the same evaluation timestamps."""
    predictions, metrics = downside_experiments.compare_downside_horizons(load_hourly_prices())
    write_results(RESULTS / "horizon_comparison", predictions, metrics=metrics)
    print(metrics.round(4).to_string(index=False))


def run_neural_tuning():
    """Tune price-enriched neural architectures."""

    from torch import set_num_threads

    from src.volatility_neural import build_neural_features, tune_neural

    set_num_threads(1)

    cutoff = volatility_forecast.VALIDATION_QUARTERS[0]
    last_month = (cutoff - timedelta(hours=24)).strftime("%Y-%m")

    data = build_neural_features(load_hourly_prices(last_month))
    tuning = tune_neural(data)

    folder = VOLATILITY_ML_RESULTS / "neural"
    folder.mkdir(parents=True, exist_ok=True)

    tuning.to_csv(folder / "tuning.csv", index=False)

    print(tuning.round(6).to_string(index=False))


def run_neural_comparison():
    """Compare tuned neural architectures across random seeds."""

    from torch import set_num_threads

    from src.volatility_neural import (
        ARCHITECTURES,
        build_neural_features,
        evaluate_neural,
        summarize_neural,
        summarize_neural_robustness,
    )

    set_num_threads(1)

    folder = VOLATILITY_ML_RESULTS / "neural"
    tuning_path = folder / "tuning.csv"

    if not tuning_path.is_file():
        raise SystemExit("Missing neural tuning results.")

    tuning = pd.read_csv(tuning_path)
    data = build_neural_features(load_hourly_prices())

    predictions = evaluate_neural(data, tuning)

    metrics = summarize_neural(predictions)
    robustness = summarize_neural_robustness(predictions)

    comparisons = tuple(
        (f"{model} Ensemble", "HAR + price")
        for model in ARCHITECTURES
    ) + tuple(
        (f"{model} Ensemble", "GRU Ensemble")
        for model in ARCHITECTURES
        if model != "GRU"
    )

    comparisons += (("TCN Ensemble", "MLP Ensemble"),)
    intervals = volatility_forecast.weekly_qlike_intervals(
        predictions, comparisons)

    write_results(
        folder,
        predictions,
        metrics=metrics,
        robustness=robustness,
        uncertainty=intervals,
    )

    print(robustness.round(6).to_string(index=False))
    print(intervals.round(6).to_string(index=False))


def run_neural_experiments_tuning():
    """Tune alternative feature and loss configurations."""

    from torch import set_num_threads

    from src.volatility_neural import build_neural_features
    from src.volatility_neural_experiments import tune_experiments

    set_num_threads(1)

    cutoff = volatility_forecast.VALIDATION_QUARTERS[0]
    last_month = (cutoff - timedelta(hours=24)).strftime("%Y-%m")

    data = build_neural_features(load_hourly_prices(last_month))

    tuning = tune_experiments(data)

    folder = VOLATILITY_ML_RESULTS / "neural_experiments"
    folder.mkdir(parents=True, exist_ok=True)

    tuning.to_csv(folder / "tuning.csv", index=False)

    best = tuning.groupby(
        ["model", "variant"], as_index=False
    ).first()

    print(best.round(6).to_string(index=False))


def run_neural_experiments():
    """Compare feature and loss configurations."""

    from torch import set_num_threads

    from src.volatility_neural import build_neural_features
    from src.volatility_neural_experiments import (
        evaluate_experiments,
        summarize_experiments,
        experiment_comparisons,
    )

    set_num_threads(1)

    folder = VOLATILITY_ML_RESULTS / "neural_experiments"
    tuning_path = folder / "tuning.csv"

    reference_path = (
        VOLATILITY_ML_RESULTS / "neural" / "predictions.csv"
    )

    if not tuning_path.is_file() or not reference_path.is_file():
        raise SystemExit("Missing neural experiment inputs")

    tuning = pd.read_csv(tuning_path)

    reference = pd.read_csv(
        reference_path,
        index_col=0,
        parse_dates=True,
    ).sort_index()

    data = build_neural_features(load_hourly_prices())

    predictions = evaluate_experiments(
        data, tuning, reference
    )

    metrics = summarize_experiments(predictions)

    intervals = volatility_forecast.weekly_qlike_intervals(
        predictions,
        experiment_comparisons(),
    )

    write_results(
        folder,
        predictions,
        metrics=metrics,
        uncertainty=intervals,
    )

    summary = metrics.loc[metrics.period == "all"].sort_values(
        "qlike"
    )

    print(summary.round(6).to_string(index=False))
    print(intervals.round(6).to_string(index=False))


def main():
    """Select one analysis from the command line."""
    analyses = {
        "volatility": run_volatility,
        "train-xgboost": run_xgboost_training,
        "train-gru": run_gru_training,
        "tune-xgboost": run_xgboost_tuning,
        "volatility-ml": run_volatility_ml,
        "downside": run_downside,
        "horizons": run_horizon_comparison,
        "tune-gru": run_gru_tuning,
        "gru-robustness": run_gru_robustness,
        "tune-neural": run_neural_tuning,
        "neural-comparison": run_neural_comparison,
        "tune-neural-experiments": run_neural_experiments_tuning,
        "neural-experiments": run_neural_experiments,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "analysis",
        choices=[*analyses, "baseline", "development"],
        nargs="?",
        default="volatility",
        help="Choose an analysis. Defaults to the 2026 volatility study.",
    )
    args = parser.parse_args()
    if args.analysis in ("baseline", "development"):
        run_development(use_hourly=args.analysis == "development")
    else:
        analyses[args.analysis]()


if __name__ == "__main__":
    main()
