"""Run the downside risk study."""

import argparse
import pandas as pd

from src.crash import downside_experiments, downside_risk
from src.crash.downside_risk import DOWNSIDE_HOURS, RESEARCH_QUARTERS, downside_score_intervals
from src.crash.downside_statistical import C_GRID, MODELS, build_features, predict, scores
from src.hourly_market_data import ROOT, load_hourly_prices
from src.results import align_predictions, read_predictions, write_results

RESULTS = ROOT / "results"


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

def run_neural():
    from src.crash.downside_neural import (
        configurations,
        predict_neural,
        select_configs,
        HORIZON,
        TEST_START,)

    data = build_features(load_hourly_prices())
    configs = configurations()

    validation_quarters = RESEARCH_QUARTERS[RESEARCH_QUARTERS < TEST_START]

    validation = predict_neural(data, validation_quarters, configs)

    validation = validation.loc[validation.index + HORIZON < TEST_START]

    logistic = {"Logistic HAR": (MODELS["HAR"], .1)}
    reference = predict(data, validation_quarters, logistic)

    if not validation.actual.equals(
        reference.loc[validation.index, "actual"]):
        raise ValueError("Inconsistent validation observations")

    validation = validation.join(
        reference[["Logistic HAR"]], validate="one_to_one")

    tuning = scores(validation)
    best = select_configs(tuning, configs)

    output = ROOT / "results/downside_neural"
    output.mkdir(parents=True, exist_ok=True)

    tuning.to_csv(output / "tuning.csv", index=False)
    best.to_csv(output / "selected.csv", index=False)
    validation.to_csv(output / "validation_predictions.csv")

    print(best[
        ["model", "n", "average_precision", "brier",
         "log_loss", "roc_auc"]].to_string(index=False))

    print("\nDL validation champion:",
        best.iloc[0].model)

    print("DL/logistic/historical validation champion:",
        tuning.sort_values("brier").iloc[0].model)


def run_neural_test():
    from src.crash.downside_neural import (
        configurations,
        predict_neural,
        TEST_START,)

    output = ROOT / "results/downside_neural"

    configs = configurations()
    best = pd.read_csv(output / "selected.csv")

    selected = {
        f"{row.algorithm} {row.family}": configs[row.model]
        for row in best.itertuples()}

    data = build_features(load_hourly_prices())

    quarters = RESEARCH_QUARTERS[
        RESEARCH_QUARTERS >= TEST_START]

    test = predict_neural(data, quarters, selected)

    ml = pd.read_csv(
        ROOT / "results/downside_ml/predictions.csv",
        index_col=0,)

    ml.index = pd.to_datetime(ml.index, utc=True)

    common = test.index.intersection(ml.index)

    if common.empty:
        raise ValueError("No common test observations")

    if not test.loc[common, "actual"].equals(
        ml.loc[common, "actual"]):
        raise ValueError("Inconsistent test observations")

    print(f"Shared observations: {len(common)}")
    print(f"DL observations: {len(test)}")
    print(f"ML observations: {len(ml)}")

    predictions = ml.loc[common].join(
        test.loc[common, list(selected)],
        validate="one_to_one",)

    summary = scores(predictions).sort_values("brier")

    intervals = pd.concat([
        downside_score_intervals(
            predictions, baseline, name
        ).assign(model=name, baseline=baseline)
        for baseline in ("Logistic HAR", "RF All")
        for name in selected
    ], ignore_index=True)

    predictions.to_csv(output / "predictions.csv")
    summary.to_csv(output / "test_scores.csv", index=False)
    intervals.to_csv(output / "intervals.csv", index=False)

    print(summary.to_string(index=False))

    print("\nDL validation champion:", best.iloc[0].model)

    print("\nChampion uncertainty:")
    print(
        intervals.loc[intervals.model == f"{best.iloc[0].algorithm} {best.iloc[0].family}"]
        .to_string(index=False))


def run_neural_robustness():
    from src.crash.downside_neural import (
        configurations,
        predict_neural,
        TEST_START,)

    output = ROOT / "results/downside_neural"
    configs = configurations()
    best = pd.read_csv(output / "selected.csv")

    selected = {
        f"{row.algorithm} {row.family}": configs[row.model]
        for row in best.itertuples()
        if row.family == "All"}

    seeds = (42, 123, 456, 789, 2026)

    data = build_features(load_hourly_prices())
    quarters = RESEARCH_QUARTERS[RESEARCH_QUARTERS >= TEST_START]

    reference = pd.read_csv(output / "predictions.csv", index_col=0)
    reference.index = pd.to_datetime(reference.index, utc=True)

    predictions = reference[
        ["actual", "Historical", "Logistic HAR", "RF All"]].copy()

    rows = []

    for seed in seeds:
        result = predict_neural(data, quarters, selected, seed=seed)

        if not result.actual.equals(predictions.actual):
            raise ValueError("Inconsistent observations")

        for name in selected:
            predictions[f"{name}_{seed}"] = result[name]

        summary = scores(result)
        summary = summary.loc[summary.model.isin(selected)].copy()

        summary["seed"] = seed
        rows.append(summary)

    robustness = pd.concat(rows, ignore_index=True)

    statistics = robustness.groupby("model").agg(
        brier_mean=("brier", "mean"),
        brier_std=("brier", "std"),
        brier_min=("brier", "min"),
        brier_max=("brier", "max"),
        ap_mean=("average_precision", "mean"),
        ap_std=("average_precision", "std"),
        auc_mean=("roc_auc", "mean"),
    ).reset_index().sort_values("brier_mean")

    for name in selected:
        columns = [f"{name}_{seed}" for seed in seeds]

        predictions[f"{name} Ensemble"] = (predictions[columns].mean(axis=1))

    ensembles = [f"{name} Ensemble" for name in selected]

    comparison = scores(predictions[
        ["actual", "Historical", "Logistic HAR", "RF All"]
        + ensembles
    ]).sort_values("brier")

    intervals = pd.concat([
        downside_score_intervals(
            predictions, baseline, name
        ).assign(model=name, baseline=baseline)
        for baseline in ("Logistic HAR", "RF All")
        for name in ensembles
    ], ignore_index=True)

    robustness.to_csv(output / "robustness.csv", index=False)
    statistics.to_csv(output / "robustness_summary.csv", index=False)
    comparison.to_csv(output / "ensemble_scores.csv", index=False)
    predictions.to_csv(output / "robustness_predictions.csv")
    intervals.to_csv(output / "ensemble_intervals.csv", index=False)

    print("\n=== Individual seeds ===")
    print(robustness[
        ["model", "seed", "brier",
         "average_precision", "roc_auc"]
    ].to_string(index=False))

    print("\n=== Robustness summary ===")
    print(statistics.to_string(index=False))

    print("\n=== Ensemble comparison ===")
    print(comparison.to_string(index=False))

    print("\n=== Ensemble uncertainty ===")
    print(intervals.to_string(index=False))


def run_flatten():
    from src.crash.downside_neural import (
        flatten_configurations,
        predict_neural,
        HORIZON,
        TEST_START,
    )

    output = ROOT / "results/downside_flatten"
    output.mkdir(parents=True, exist_ok=True)

    data = build_features(load_hourly_prices())
    configs = flatten_configurations()

    validation_quarters = RESEARCH_QUARTERS[
        RESEARCH_QUARTERS < TEST_START
    ]

    test_quarters = RESEARCH_QUARTERS[
        RESEARCH_QUARTERS >= TEST_START
    ]

    validation = predict_neural(
        data, validation_quarters, configs
    )

    validation = validation.loc[
        validation.index + HORIZON < TEST_START
    ]

    tuning = scores(validation)
    tuning = tuning.loc[
        tuning.model.isin(configs)
    ].sort_values("brier")

    champion = tuning.iloc[0].model
    selected = {"MLPFlatten All": configs[champion]}

    tuning.to_csv(output / "tuning.csv", index=False)

    print("\n=== Flatten tuning ===")
    print(tuning.to_string(index=False))
    print("\nValidation champion:", champion)

    reference = pd.read_csv(
        ROOT / "results/downside_neural"
        / "robustness_predictions.csv",
        index_col=0,
    )

    reference.index = pd.to_datetime(
        reference.index, utc=True
    )

    benchmarks = [
        "Historical",
        "Logistic HAR",
        "RF All",
        "MLP All Ensemble",
        "GRU All Ensemble",
        "TCN All Ensemble",
    ]

    predictions = reference[
        ["actual"] + benchmarks
    ].copy()

    seeds = (42, 123, 456, 789, 2026)
    seed_columns = []

    for seed in seeds:
        result = predict_neural(
            data, test_quarters, selected, seed=seed
        )

        if not result.actual.equals(predictions.actual):
            raise ValueError("Inconsistent observations")

        name = f"MLPFlatten All_{seed}"
        predictions[name] = result["MLPFlatten All"]
        seed_columns.append(name)

    robustness = scores(
        predictions[["actual"] + seed_columns]
    )

    ensemble = "MLPFlatten All Ensemble"

    predictions[ensemble] = (
        predictions[seed_columns].mean(axis=1)
    )

    comparison = scores(
        predictions[["actual"] + benchmarks + [ensemble]]
    ).sort_values("brier")

    intervals = pd.concat([
        downside_score_intervals(
            predictions, baseline, ensemble
        ).assign(model=ensemble, baseline=baseline)
        for baseline in benchmarks
        if baseline != "Historical"
    ], ignore_index=True)

    robustness.to_csv(
        output / "robustness.csv", index=False
    )
    comparison.to_csv(
        output / "test_scores.csv", index=False
    )
    intervals.to_csv(
        output / "intervals.csv", index=False
    )
    predictions.to_csv(output / "predictions.csv")

    print("\n=== Individual seeds ===")
    print(robustness.to_string(index=False))

    print("\n=== Robustness summary ===")
    print(
        robustness[["brier", "average_precision", "roc_auc"]]
        .agg(["mean", "std", "min", "max"])
        .to_string()
    )

    print("\n=== Ensemble comparison ===")
    print(comparison.to_string(index=False))

    print("\n=== Ensemble uncertainty ===")
    print(intervals.to_string(index=False))


def run_final_comparison():
    """Compare saved statistical, ML and neural ensemble forecasts."""
    statistical = read_predictions(RESULTS / "downside_statistical/predictions.csv")
    statistical = statistical.rename(columns={
        name: f"Logistic {name}" for name in statistical.columns
        if name not in ("actual", "Historical")
    })
    ml = read_predictions(RESULTS / "downside_ml/predictions.csv")
    neural = read_predictions(RESULTS / "downside_flatten/predictions.csv")
    neural = neural[["actual"] + [name for name in neural if name.endswith(" Ensemble")]]
    predictions = align_predictions(statistical, ml, neural)
    summary = scores(predictions).sort_values("brier")
    quarterly = pd.concat([
        scores(sample).assign(quarter=f"{year}Q{quarter}")
        for (year, quarter), sample in predictions.groupby(
            [predictions.index.year, predictions.index.quarter]
        )
    ], ignore_index=True)
    write_results(RESULTS / "crash_final", predictions,
                  metrics=summary, quarterly=quarterly)
    print(f"Common forecasts: {len(predictions)}")
    print(summary.to_string(index=False))


def main():
    analyses = {
        "horizons": run_horizon_comparison,
        "downside": run_downside,
        "statistical": run_statistical,
        "ml": run_ml,
        "neural": run_neural,
        "neural-test": run_neural_test,
        "neural-robustness": run_neural_robustness,
        "flatten": run_flatten,
        "final": run_final_comparison,
        }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", choices=analyses, nargs="?", default="statistical")
    args = parser.parse_args()
    analyses[args.analysis]()


if __name__ == "__main__":
    main()
