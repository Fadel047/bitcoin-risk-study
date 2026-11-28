
"""Tests for neural variance forecasting."""

import numpy as np
import pandas as pd
import pytest
import torch

from src.volatility.volatility_neural import (
    DAILY_VARIANCE_LAGS,
    fit_network,
    predict_network,
    qlike_training_loss,
)
from src.volatility.volatility_neural import ARCHITECTURES


@pytest.fixture
def sample():
    rng = np.random.default_rng(42)

    data = pd.DataFrame(
        rng.normal(-8, 1, size=(64, 30)),
        columns=DAILY_VARIANCE_LAGS,
    )

    data["target"] = np.exp(
        data[DAILY_VARIANCE_LAGS[-1]]
        + rng.normal(0, 0.3, len(data))
    )

    data["price_feature"] = rng.normal(size=len(data))

    return data


def test_qlike_formula():
    actual = torch.tensor([0.01, 0.02, 0.04])
    forecast = torch.tensor([0.02, 0.01, 0.04])

    ratio = actual / forecast

    expected = (
        ratio - torch.log(ratio) - 1
    ).mean()

    computed = qlike_training_loss(
        torch.log(forecast),
        torch.log(actual),
    )

    torch.testing.assert_close(computed, expected)


def test_qlike_perfect_forecast():
    values = torch.tensor([-8.0, -9.0, -7.0])

    loss = qlike_training_loss(values, values)

    assert loss.item() == 0.0


def test_qlike_gradient():
    prediction = torch.tensor(
        [-8.0, -9.0], requires_grad=True
    )

    target = torch.tensor([-7.0, -9.0])

    loss = qlike_training_loss(prediction, target)
    loss.backward()

    expected = (
        1 - torch.exp(target - prediction.detach())
    ) / len(target)

    torch.testing.assert_close(
        prediction.grad, expected
    )


@pytest.mark.parametrize("architecture", ARCHITECTURES)
@pytest.mark.parametrize("loss_name", ("mse", "qlike"))
@pytest.mark.parametrize("use_price", (False, True))
def test_neural_forecasts(
    sample, architecture, loss_name, use_price
):
    torch.set_num_threads(1)

    model, correction = fit_network(
        sample,
        hidden_size=4,
        epochs=2,
        model_class=ARCHITECTURES[architecture],
        extra_columns=(
            ("price_feature",) if use_price else ()
        ),
        loss_name=loss_name,
    )

    forecast = predict_network(model, correction, sample)

    assert forecast.shape == (len(sample),)
    assert np.isfinite(forecast).all()
    assert (forecast > 0).all()
    assert np.isfinite(correction)
    assert correction > 0

    if loss_name == "qlike":
        assert correction == 1.0


def test_seed_reproducibility(sample):
    torch.set_num_threads(1)

    forecasts = []

    for _ in range(2):
        model, correction = fit_network(
            sample,
            hidden_size=4,
            epochs=2,
            seed=42,
            model_class=ARCHITECTURES["TCN"],
            loss_name="qlike",
        )

        forecasts.append(
            predict_network(model, correction, sample)
        )

    np.testing.assert_allclose(
        forecasts[0], forecasts[1]
    )


def test_invalid_loss(sample):
    with pytest.raises(ValueError, match="Unknown loss"):
        fit_network(sample, loss_name="invalid")


def test_tcn_causality():
    torch.set_num_threads(1)

    model = ARCHITECTURES["TCN"](
        4,
        torch.tensor(0.0),
        torch.tensor(1.0),
        torch.tensor(0.0),
    )

    original = torch.randn(1, 1, 30)
    modified = original.clone()

    modified[:, :, 15:] += 10

    with torch.inference_mode():
        first = model.encoder(original)
        second = model.encoder(modified)

    torch.testing.assert_close(
        first[:, :, :15],
        second[:, :, :15],
    )
