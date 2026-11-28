
"""Study the impact of price features and training loss."""

from itertools import product

import numpy as np
import pandas as pd

from .volatility_forecast import (
    HORIZON, quarterly_folds,
    VALIDATION_QUARTERS,
    qlike_loss,
)
from .volatility_neural import SEEDS, fit_neural, predict_network


MODELS = ("MLP", "GRU", "TCN")

VARIANTS = (
    ("MSE", False, "mse"),
    ("QLIKE + price", True, "qlike"),
    ("QLIKE", False, "qlike"),
)


def tune_experiments(data):
    """Tune the alternative feature and loss configurations."""

    development = data.loc[
        data.index + HORIZON < VALIDATION_QUARTERS[0]
    ]

    quarters = pd.date_range(
        "2024-01-01", "2025-10-01", freq="QS", tz="UTC"
    )

    folds = list(quarterly_folds(development, quarters))
    scores = []

    for model, variant in product(MODELS, VARIANTS):
        name, use_price, loss_name = variant

        for hidden_size, epochs in product((4, 8), (10, 20, 40)):
            losses = []

            for _, train, validation in folds:
                network, correction = fit_neural(
                    train,
                    model,
                    hidden_size=hidden_size,
                    epochs=epochs,
                    use_price=use_price,
                    loss_name=loss_name,
                )

                forecast = predict_network(
                    network, correction, validation
                )

                if not np.isfinite(forecast).all() or (
                    forecast <= 0
                ).any():
                    raise ValueError("Invalid variance forecast")

                losses.append(
                    qlike_loss(validation.target, forecast)
                )

            losses = pd.concat(losses)

            scores.append({
                "model": model,
                "variant": name,
                "hidden_size": hidden_size,
                "epochs": epochs,
                "n": len(losses),
                "qlike": losses.mean(),
            })

    return pd.DataFrame(scores).sort_values(
        ["model", "variant", "qlike"],
        ignore_index=True,
    )


def evaluate_experiments(data, tuning, reference):
    """Evaluate alternative configurations across five seeds."""

    settings = tuning.loc[
        tuning.groupby(["model", "variant"])["qlike"].idxmin()
    ].set_index(["model", "variant"])

    predictions = []

    for start, train, test in quarterly_folds(
        data, VALIDATION_QUARTERS
    ):
        result = pd.DataFrame(index=test.index)

        result["actual"] = test.target
        result["quarter"] = f"{start.year}Q{start.quarter}"

        for model, variant in product(MODELS, VARIANTS):
            name, use_price, loss_name = variant
            config = settings.loc[(model, name)]

            columns = []

            for seed in SEEDS:
                network, correction = fit_neural(
                    train,
                    model,
                    hidden_size=int(config.hidden_size),
                    epochs=int(config.epochs),
                    seed=seed,
                    use_price=use_price,
                    loss_name=loss_name,
                )

                column = f"{model} {name}_{seed}"

                forecast = predict_network(
                    network, correction, test
                )

                if not np.isfinite(forecast).all() or (
                    forecast <= 0
                ).any():
                    raise ValueError("Invalid variance forecast")

                result[column] = forecast
                columns.append(column)

            result[f"{model} {name}"] = (
                result[columns].mean(axis=1)
            )

        predictions.append(result)

    predictions = pd.concat(predictions).sort_index()

    if not predictions.index.equals(reference.index):
        raise ValueError("Forecast timestamps differ")

    if not np.allclose(
        predictions.actual, reference.actual, rtol=1e-10, atol=0
    ):
        raise ValueError("Realized variances differ")

    predictions["HAR + price"] = reference["HAR + price"]

    for model in MODELS:
        predictions[f"{model} MSE + price"] = (
            reference[f"{model} Ensemble"]
        )

        for seed in SEEDS:
            predictions[f"{model} MSE + price_{seed}"] = (
                reference[f"{model}_{seed}"]
            )

    return predictions


def summarize_experiments(predictions):
    """Report ensemble performance by model and configuration."""

    rows = []

    for period, sample in [
        ("all", predictions),
        *predictions.groupby("quarter"),
    ]:
        baseline = qlike_loss(
            sample.actual, sample["HAR + price"]
        ).mean()

        for model in MODELS:
            for variant in (
                "MSE + price", "MSE",
                "QLIKE + price", "QLIKE"
            ):
                column = f"{model} {variant}"

                score = qlike_loss(
                    sample.actual, sample[column]
                ).mean()

                seed_scores = [
                    qlike_loss(
                        sample.actual,
                        sample[f"{column}_{seed}"],
                    ).mean()
                    for seed in SEEDS
                ]

                rows.append({
                    "period": period,
                    "model": model,
                    "variant": variant,
                    "n": len(sample),
                    "qlike": score,
                    "vr": (
                        sample[column].sum()
                        / sample.actual.sum()
                    ),
                    "mean_seed_qlike": np.mean(seed_scores),
                    "std_seed_qlike": np.std(
                        seed_scores, ddof=1
                    ),
                    "seeds_beating_har": sum(
                        value < baseline for value in seed_scores
                    ),
                    "gain_vs_har_price_pct": (
                        100 * (1 - score / baseline)
                    ),
                })

    return pd.DataFrame(rows)


def experiment_comparisons():
    """Define paired comparisons for the weekly bootstrap."""

    comparisons = [
        ("TCN MSE + price", "MLP MSE + price")
    ]

    for model in MODELS:
        comparisons.extend([
            # Price contribution under MSE
            (
                f"{model} MSE + price",
                f"{model} MSE",
            ),

            # Price contribution under QLIKE
            (
                f"{model} QLIKE + price",
                f"{model} QLIKE",
            ),

            # Loss contribution with price
            (
                f"{model} QLIKE + price",
                f"{model} MSE + price",
            ),

            # Loss contribution without price
            (
                f"{model} QLIKE",
                f"{model} MSE",
            ),

            # Performance against HAR
            (
                f"{model} QLIKE + price",
                "HAR + price",
            ),
        ])

    return tuple(comparisons)
