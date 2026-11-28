"""Shared result export and forecast alignment utilities."""

import pandas as pd


def write_results(folder, predictions, **summaries):
    folder.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(folder / "predictions.csv")
    for name, table in summaries.items():
        table.to_csv(folder / f"{name}.csv", index=False)


def read_predictions(path):
    data = pd.read_csv(path, index_col=0)
    data.index = pd.to_datetime(data.index, utc=True)
    if not data.index.is_unique:
        raise ValueError("Duplicate forecast timestamps")
    return data.sort_index()


def align_predictions(*frames):
    """Combine forecasts on common dates, checking labels and model names."""
    common = frames[0].index
    for frame in frames:
        if not frame.index.is_unique:
            raise ValueError("Duplicate forecast timestamps")
        common = common.intersection(frame.index)
    if common.empty:
        raise ValueError("No common forecast timestamps")
    result = frames[0].loc[common].copy()
    for frame in frames[1:]:
        sample = frame.loc[common]
        if not result.actual.eq(sample.actual).all():
            raise ValueError("Inconsistent forecast labels")
        for name in sample.columns.drop("actual"):
            if name in result:
                if not result[name].eq(sample[name]).all():
                    raise ValueError(f"Inconsistent forecasts: {name}")
            else:
                result[name] = sample[name]
    return result.sort_index()
