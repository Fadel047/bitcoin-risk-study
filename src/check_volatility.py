import numpy as np
import pandas as pd

from volatility import ROOT, losses

MODELS = [
    "EWMA",
    "HAR",
    "HAR + price",
    "HAR + price + positioning",
]


def check_predictions(predictions):
    columns = ["actual"] + MODELS

    if (
        predictions.index.has_duplicates
        or not np.isfinite(predictions[columns]).all().all()
    ):
        raise ValueError("Invalid predictions")

    if not predictions[columns].gt(0).all().all():
        raise ValueError("Non-positive variance")

    calibration, daily = [], []

    for year, group in predictions.groupby(predictions.index.year):
        for model in MODELS:
            calibration.append({
                "year": year,
                "model": model,
                "variance_ratio": (
                    group[model].mean() / group.actual.mean()
                ),
                "qlike": losses(group.actual, group[model]).mean(),
            })

        for hour in [0, 8, 16]:
            sample = group[group.index.hour == hour]

            if sample.empty:
                continue

            scores = {
                model: losses(sample.actual, sample[model]).mean()
                for model in MODELS
            }

            daily.append({
                "year": year,
                "hour_utc": hour,
                "n": len(sample),
                "HAR_vs_EWMA_pct": (
                    100 * (1 - scores["HAR"] / scores["EWMA"])
                ),
                "price_vs_HAR_pct": (
                    100 * (1 - scores["HAR + price"] / scores["HAR"])
                ),
                "positioning_vs_price_pct": (
                    100 * (
                        1
                        - scores["HAR + price + positioning"]
                        / scores["HAR + price"]
                    )
                ),
            })

    return pd.DataFrame(calibration), pd.DataFrame(daily)


def main():
    folder = ROOT / "results/hourly"
    predictions = pd.read_csv(folder / "predictions.csv")

    predictions.index = pd.to_datetime(
        predictions.pop("timestamp"), utc=True
    )
    predictions = predictions.sort_index()

    calibration, daily = check_predictions(predictions)

    calibration.to_csv(folder / "calibration.csv", index=False)
    daily.to_csv(folder / "daily_robustness.csv", index=False)

    print("Calibration: variance ratio = 1 is ideal")
    print(calibration.round(4).to_string(index=False))

    print("\nDaily forecasts: positive gain (%) means improvement")
    print(daily.round(2).to_string(index=False))


if __name__ == "__main__":
    main()