"""Run the volatility study and its exploratory downside analyses."""

import argparse
import json

import numpy as np

from src import downside_experiments, downside_risk, volatility_baseline, volatility_forecast
from src.hourly_market_data import ROOT, hourly_variance_features, load_hourly_prices

RESULTS = ROOT / "results"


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


def main():
    """Select one analysis from the command line."""
    analyses = {
        "volatility": run_volatility,
        "downside": run_downside,
        "horizons": run_horizon_comparison,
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
