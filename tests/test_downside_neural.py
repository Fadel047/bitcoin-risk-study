import numpy as np
import pandas as pd
import pytest
import torch

from src.crash.downside_neural import (
    NETWORKS,
    HORIZON,
    build_sequences,
    predict_neural,)
from src.crash.downside_statistical import MODELS


@pytest.mark.parametrize("kind", NETWORKS)
def test_network_shape(kind):
    model = NETWORKS[kind](3, 4)
    x = torch.randn(16, 21, 3)
    assert model(x).shape == (16,)


def test_sequences():
    index = pd.date_range(
        "2023-01-01", periods=30, freq="8h", tz="UTC")

    data = pd.DataFrame({"x": np.arange(30)}, index=index)
    x, timestamps = build_sequences(data, ["x"])

    assert x.shape == (10, 21, 1)
    assert timestamps[0] == index[20]

    np.testing.assert_array_equal(
        x[0, :, 0], np.arange(21))


@pytest.mark.parametrize("kind", NETWORKS)
def test_temporal_split(kind):
    rng = np.random.default_rng(42)

    index = pd.date_range(
        "2023-01-01", periods=600, freq="8h", tz="UTC"
    )

    columns = MODELS["HAR"]

    data = pd.DataFrame(
        rng.normal(size=(len(index), len(columns))),
        index=index,
        columns=columns,
    )

    data["breach"] = rng.random(len(index)) < .2

    start = pd.Timestamp("2023-04-01", tz="UTC")
    configs = {"model": (kind, "HAR", 4, 1)}

    original = predict_neural(data, [start], configs)

    changed = data.copy()
    mask = data.index + HORIZON >= start
    changed.loc[mask, "breach"] = ~changed.loc[mask, "breach"]

    updated = predict_neural(changed, [start], configs)

    np.testing.assert_allclose(
        original.model, updated.model)

    assert original.model.between(0, 1).all()
    assert original.index.min() >= start


def test_flatten_uses_history():
    model = NETWORKS["MLPFlatten"](3, 2)

    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(0.1)

    x = torch.ones(1, 21, 3)
    changed = x.clone()
    changed[:, 0, :] = 2.0

    assert not torch.allclose(
        model(x), model(changed))

def test_sequences_exclude_gaps():
    index = pd.date_range('2023-01-01', periods=50, freq='8h', tz='UTC')
    data = pd.DataFrame({'x': np.arange(50)}, index=index).drop(index[25])
    x, timestamps = build_sequences(data, ['x'])
    assert len(x) == 9
    assert not ((timestamps > index[25]) & (timestamps < index[46])).any()
