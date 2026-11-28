"""Build daily variance sequences and train a GRU to forecast 24-hour variance."""

import numpy as np
import pandas as pd
import torch
from torch import nn

from .hourly_market_data import EPS, hourly_variance_features
from .volatility_forecast import build_volatility_features

DAILY_VARIANCE_LAGS = [f"log_rv_day_{day:02d}" for day in range(30, 0, -1)]


def build_gru_features(prices):
    """Attach 30 consecutive 24-hour blocks ending at each HAR forecast time."""
    data = build_volatility_features(prices)
    daily = hourly_variance_features(prices)["log_rv_1d"]
    sequence = pd.DataFrame(
        {
            name: daily.reindex(data.index - pd.Timedelta(days=lag)).to_numpy()
            for name, lag in zip(DAILY_VARIANCE_LAGS, range(29, -1, -1))
        },
        index=data.index,
    )
    return data.join(sequence).dropna(subset=DAILY_VARIANCE_LAGS)


class VarianceGRU(nn.Module):
    """Predict future log variance from variance sequences and optional features."""

    def __init__(
        self, hidden_size, feature_mean, feature_scale,
        target_mean, extra_mean=None, extra_scale=None):
        super().__init__()

        self.register_buffer("feature_mean", feature_mean)
        self.register_buffer("feature_scale", feature_scale)
        self.register_buffer("target_mean", target_mean)
        self.register_buffer("extra_mean", extra_mean)
        self.register_buffer("extra_scale", extra_scale)

        extra_size = 0 if extra_mean is None else extra_mean.numel()

        self.gru = nn.GRU(
            input_size=1,
            hidden_size=hidden_size,
            batch_first=True,
        )
        self.output = nn.Linear(hidden_size + extra_size, 1)

    def forward(self, sequences, extra=None):
        normalized = (
            sequences - self.feature_mean
        ) / self.feature_scale

        _, hidden = self.gru(normalized.unsqueeze(-1))
        state = hidden[-1]

        if extra is not None:
            extra = (extra - self.extra_mean) / self.extra_scale
            state = torch.cat((state, extra), dim=1)

        return self.output(state).squeeze(-1) + self.target_mean
    

def fit_gru(
    train, *, hidden_size=8, epochs=20,
    learning_rate=0.003, seed=42, extra_columns=()
):
    """Fit a GRU and estimate its back-transform correction."""
    if train.empty:
        raise ValueError("Empty GRU training sample")

    features = torch.from_numpy(
        train[DAILY_VARIANCE_LAGS].to_numpy(
            dtype=np.float32, copy=True
        )
    )

    log_target = torch.from_numpy(
        np.log(train.target.clip(lower=EPS)).to_numpy(
            dtype=np.float32, copy=True
        )
    )

    extra = None
    extra_mean = None
    extra_scale = None

    if extra_columns:
        extra = torch.from_numpy(
            train[list(extra_columns)].to_numpy(
                dtype=np.float32, copy=True
            )
        )
        extra_mean = extra.mean(dim=0)
        extra_scale = extra.std(
            dim=0, unbiased=False
        ).clamp_min(EPS)

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)

        model = VarianceGRU(
            hidden_size,
            features.mean(),
            features.std(unbiased=False).clamp_min(EPS),
            log_target.mean(),
            extra_mean,
            extra_scale,
        )

    model.extra_columns = tuple(extra_columns)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate
    )
    loss = nn.MSELoss()
    rng = torch.Generator().manual_seed(seed)

    for _ in range(epochs):
        for batch in torch.randperm(len(train), generator=rng).split(128):
            optimizer.zero_grad()

            extra_batch = None if extra is None else extra[batch]
            forecast = model(features[batch], extra_batch)

            loss(forecast, log_target[batch]).backward()
            optimizer.step()

    model.eval()

    with torch.inference_mode():
        correction = torch.exp(
            log_target - model(features, extra)
        ).mean().item()

    return model, correction


def predict_gru(model, correction, data):
    """Convert GRU forecasts from log variance to variance units."""
    features = torch.from_numpy(
        data[DAILY_VARIANCE_LAGS].to_numpy(
            dtype=np.float32, copy=True))

    extra = None

    if model.extra_columns:
        extra = torch.from_numpy(
            data[list(model.extra_columns)].to_numpy(
                dtype=np.float32, copy=True))

    with torch.inference_mode():
        return (
            torch.exp(model(features, extra)) * correction).numpy()
    

def tune_gru(data):
    """Rank GRU settings by pooled QLIKE on the 2024–2025 quarters."""
    from itertools import product

    from .volatility_forecast import VALIDATION_QUARTERS, qlike_loss
    from .volatility_ml import HORIZON, quarterly_folds

    development = data.loc[data.index + HORIZON < VALIDATION_QUARTERS[0]]
    quarters = pd.date_range("2024-01-01", "2025-10-01", freq="QS", tz="UTC")
    folds = list(quarterly_folds(development, quarters))
    n_forecasts = sum(len(validation) for _, _, validation in folds)

    scores = []
    for hidden_size, epochs in product((4, 8), (10, 20, 40)):
        losses = []
        for _, train, validation in folds:
            model, correction = fit_gru(train, hidden_size=hidden_size, epochs=epochs)
            forecast = predict_gru(model, correction, validation)
            losses.append(qlike_loss(validation.target, forecast))
        scores.append({
            "hidden_size": hidden_size,
            "epochs": epochs,
            "n": n_forecasts,
            "qlike": pd.concat(losses).mean(),
        })
    return pd.DataFrame(scores).sort_values("qlike", kind="stable", ignore_index=True)