"""Run the downside risk study."""

import argparse
import pandas as pd

from src.crash import downside_experiments, downside_risk
from src.crash.downside_risk import DOWNSIDE_HOURS, RESEARCH_QUARTERS, downside_score_intervals
from src.crash.downside_statistical import C_GRID, MODELS, build_features, predict, scores
from src.hourly_market_data import ROOT, load_hourly_prices

RESULTS = ROOT / "results"


def write_results(folder, predictions, **summaries):
    """Write timestamped predictions and their summary tables."""
    folder.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(folder / "predictions.csv")
    for name, table in summaries.items():
        table.to_csv(folder / f"{name}.csv", index=False)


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


def run_statistical():
    data = build_features(load_hourly_prices())
    configs = {f"{name}|{c}": (columns, c) for name, columns in MODELS.items() for c in C_GRID}
    validation = predict(data, RESEARCH_QUARTERS[RESEARCH_QUARTERS.year < 2026], configs)
    # Exclude validation labels that extend into the test period.
    validation = validation.loc[validation.index + pd.Timedelta(hours=DOWNSIDE_HOURS) < pd.Timestamp("2026-01-01", tz="UTC")]
    tuning = scores(validation).query("model != 'Historical'").copy()
    tuning[["family", "C"]] = tuning.model.str.split("|", expand=True)
    best = tuning.sort_values("brier").drop_duplicates("family")
    selected = {row.family: configs[row.model] for row in best.itertuples()}
    champion = best.iloc[0].family
    test = predict(data, RESEARCH_QUARTERS[RESEARCH_QUARTERS.year == 2026], selected)
    summary = scores(test)
    output = ROOT / "results/downside_statistical"
    output.mkdir(parents=True, exist_ok=True)
    tuning.to_csv(output / "tuning.csv", index=False)
    summary.to_csv(output / "test_scores.csv", index=False)
    test.to_csv(output / "predictions.csv")
    print(best[["family", "C", "average_precision", "brier"]].to_string(index=False))
    print(summary.to_string(index=False))
    print("Validation champion:", champion)
    if champion != "HAR":
        intervals = downside_score_intervals(test, "HAR", champion)
        intervals.to_csv(output / "intervals.csv", index=False)
        print(intervals.to_string(index=False))


def run_ml():
    from src.crash.downside_ml import HORIZON, TEST_START, configurations, predict_ml, select_configs

    data = build_features(load_hourly_prices())
    configs = configurations()
    validation_quarters = RESEARCH_QUARTERS[RESEARCH_QUARTERS < TEST_START]
    test_quarters = RESEARCH_QUARTERS[RESEARCH_QUARTERS >= TEST_START]
    validation = predict_ml(data, validation_quarters, configs)
    validation = validation.loc[validation.index + HORIZON < TEST_START]
    logistic = {'Logistic HAR': (MODELS['HAR'], .1)}
    reference = predict(data, validation_quarters, logistic)
    validation = validation.join(reference[['Logistic HAR']], validate='one_to_one')
    tuning = scores(validation)
    best = select_configs(tuning, configs)
    selected = {f'{row.algorithm} {row.family}': configs[row.model] for row in best.itertuples()}
    champion = best.iloc[0].model
    overall = tuning.sort_values('brier').iloc[0].model
    test = predict_ml(data, test_quarters, selected)
    reference = predict(data, test_quarters, logistic)
    if not test.actual.equals(reference.actual):
        raise ValueError('Inconsistent test observations')
    test = test.join(reference[['Logistic HAR']], validate='one_to_one')
    summary = scores(test)
    output = ROOT / 'results/downside_ml'
    output.mkdir(parents=True, exist_ok=True)
    tuning.to_csv(output / 'tuning.csv', index=False)
    best.to_csv(output / 'selected.csv', index=False)
    summary.to_csv(output / 'test_scores.csv', index=False)
    test.to_csv(output / 'predictions.csv')
    intervals = pd.concat([downside_score_intervals(test, 'Logistic HAR', name).assign(model=name)
                           for name in selected], ignore_index=True)
    intervals.to_csv(output / 'intervals.csv', index=False)
    print(best[['model', 'average_precision', 'brier']].to_string(index=False))
    print(summary.to_string(index=False))
    print('ML validation champion:', champion)
    print('Overall validation champion:', overall)
    print(intervals.to_string(index=False))


def main():
    analyses = {
        "horizons": run_horizon_comparison,
        "downside": run_downside,
        "statistical": run_statistical,
        "ml": run_ml,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", choices=analyses, nargs="?", default="statistical")
    args = parser.parse_args()
    analyses[args.analysis]()


if __name__ == "__main__":
    main()
