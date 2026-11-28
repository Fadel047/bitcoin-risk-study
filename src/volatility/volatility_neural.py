"""Build variance sequences, train and compare neural variance forecasts."""

from itertools import product

import numpy as np
import pandas as pd
import torch
from torch import nn

from ..hourly_market_data import EPS, HAR, PRICE, hourly_variance_features
from .volatility_forecast import (
    HORIZON, quarterly_folds,
    VALIDATION_QUARTERS, build_volatility_features, predict_variance, qlike_loss,
)

DAILY_VARIANCE_LAGS = [f"log_rv_day_{day:02d}" for day in range(30, 0, -1)]


def build_neural_features(prices):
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

def qlike_training_loss(log_forecast, log_target):
    """Compute QLIKE directly in log-variance space."""
    residual = log_target - log_forecast
    return (torch.expm1(residual) - residual).mean()


def fit_network(
    train, *, hidden_size=8, epochs=20,
    learning_rate=0.003, seed=42, extra_columns=(),
    model_class=VarianceGRU, loss_name="mse"):

    """Fit a neural network and estimate its back-transform correction."""
    if train.empty:
        raise ValueError("Empty neural training sample")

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

        model = model_class(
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
    if loss_name == "mse":
        loss = nn.MSELoss()
    elif loss_name == "qlike":
        loss = qlike_training_loss
    else:
        raise ValueError("Unknown loss function")
    rng = torch.Generator().manual_seed(seed)

    for _ in range(epochs):
        for batch in torch.randperm(len(train), generator=rng).split(128):
            optimizer.zero_grad()

            extra_batch = None if extra is None else extra[batch]
            forecast = model(features[batch], extra_batch)

            loss(forecast, log_target[batch]).backward()
            optimizer.step()

    model.eval()

    correction = 1.0

    if loss_name == "mse":
        with torch.inference_mode():
            correction = torch.exp(
                log_target - model(features, extra)
            ).mean().item()

    return model, correction


def predict_network(model, correction, data):
    """Convert neural forecasts from log variance to variance units."""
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


SEEDS = (42, 123, 456, 789, 2026)
PRICE_COLUMNS = list(dict.fromkeys([*HAR, *PRICE]))
EXTRA_COLUMNS = [column for column in PRICE if column not in HAR]


class VarianceNetwork(nn.Module):
    """Shared normalization and output layer."""

    def __init__(
        self, hidden_size, feature_mean, feature_scale,
        target_mean, extra_mean=None, extra_scale=None
    ):
        super().__init__()

        self.register_buffer("feature_mean", feature_mean)
        self.register_buffer("feature_scale", feature_scale)
        self.register_buffer("target_mean", target_mean)
        self.register_buffer("extra_mean", extra_mean)
        self.register_buffer("extra_scale", extra_scale)

        extra_size = 0 if extra_mean is None else extra_mean.numel()
        self.output = nn.Linear(hidden_size + extra_size, 1)

    def forward(self, sequences, extra=None):
        normalized = (
            sequences - self.feature_mean
        ) / self.feature_scale

        state = self.encode(normalized)

        if extra is not None:
            extra = (extra - self.extra_mean) / self.extra_scale
            state = torch.cat((state, extra), dim=1)

        return self.output(state).squeeze(-1) + self.target_mean


class VarianceMLP(VarianceNetwork):
    """Encode the complete variance history with a dense network."""

    def __init__(self, hidden_size, *args):
        super().__init__(hidden_size, *args)

        self.encoder = nn.Sequential(
            nn.Linear(len(DAILY_VARIANCE_LAGS), hidden_size),
            nn.Tanh(),
        )

    def encode(self, sequences):
        return self.encoder(sequences)


class VarianceLSTM(VarianceNetwork):
    """Encode variance history using recurrent memory."""

    def __init__(self, hidden_size, *args):
        super().__init__(hidden_size, *args)

        self.encoder = nn.LSTM(
            input_size=1,
            hidden_size=hidden_size,
            batch_first=True,
        )

    def encode(self, sequences):
        _, (hidden, _) = self.encoder(sequences.unsqueeze(-1))
        return hidden[-1]


class CausalBlock(nn.Module):
    """Dilated causal convolution with a residual connection."""

    def __init__(self, input_size, hidden_size, dilation):
        super().__init__()

        self.padding = 2 * dilation

        self.conv = nn.Conv1d(
            input_size,
            hidden_size,
            kernel_size=3,
            dilation=dilation,
        )

        self.residual = (
            nn.Identity()
            if input_size == hidden_size
            else nn.Conv1d(input_size, hidden_size, 1)
        )

    def forward(self, x):
        padded = nn.functional.pad(x, (self.padding, 0))
        return torch.tanh(self.conv(padded) + self.residual(x))


class VarianceTCN(VarianceNetwork):
    """Encode variance history with dilated temporal convolutions."""

    def __init__(self, hidden_size, *args):
        super().__init__(hidden_size, *args)

        self.encoder = nn.Sequential(
            CausalBlock(1, hidden_size, 1),
            CausalBlock(hidden_size, hidden_size, 2),
            CausalBlock(hidden_size, hidden_size, 4),
            CausalBlock(hidden_size, hidden_size, 8),
        )

    def encode(self, sequences):
        return self.encoder(sequences.unsqueeze(1))[:, :, -1]


ARCHITECTURES = {
    "MLP": VarianceMLP,
    "GRU": VarianceGRU,
    "LSTM": VarianceLSTM,
    "TCN": VarianceTCN,
}


def fit_neural(
    train, architecture, *, hidden_size, epochs,
    seed=42, use_price=True, loss_name="mse"):
    """Train a neural variance model."""

    return fit_network(
        train,
        hidden_size=hidden_size,
        epochs=epochs,
        seed=seed,
        extra_columns=EXTRA_COLUMNS if use_price else (),
        model_class=ARCHITECTURES[architecture],
        loss_name=loss_name,
    )

def tune_neural(data):
    """Tune each architecture on the 2024–2025 quarters."""

    development = data.loc[
        data.index + HORIZON < VALIDATION_QUARTERS[0]
    ]

    quarters = pd.date_range(
        "2024-01-01", "2025-10-01", freq="QS", tz="UTC"
    )

    folds = list(quarterly_folds(development, quarters))
    scores = []

    for architecture in ARCHITECTURES:
        for hidden_size, epochs in product((4, 8), (10, 20, 40)):
            losses = []

            for _, train, validation in folds:
                model, correction = fit_neural(
                    train,
                    architecture,
                    hidden_size=hidden_size,
                    epochs=epochs,
                )

                forecast = predict_network(
                    model, correction, validation
                )

                losses.append(
                    qlike_loss(validation.target, forecast)
                )

            losses = pd.concat(losses)

            scores.append({
                "model": architecture,
                "hidden_size": hidden_size,
                "epochs": epochs,
                "n": len(losses),
                "qlike": losses.mean(),
            })

    return pd.DataFrame(scores).sort_values(
        ["model", "qlike"], ignore_index=True
    )


def evaluate_neural(data, tuning):
    """Evaluate tuned architectures across seeds and quarters."""

    settings = tuning.loc[
        tuning.groupby("model")["qlike"].idxmin()
    ].set_index("model")

    predictions = []

    for start, train, test in quarterly_folds(
        data, VALIDATION_QUARTERS
    ):
        result = pd.DataFrame({
            "actual": test.target,
            "HAR + price": predict_variance(
                train, test, PRICE_COLUMNS
            ),
            "quarter": f"{start.year}Q{start.quarter}",
        })

        for architecture in ARCHITECTURES:
            config = settings.loc[architecture]
            columns = []

            for seed in SEEDS:
                model, correction = fit_neural(
                    train,
                    architecture,
                    hidden_size=int(config.hidden_size),
                    epochs=int(config.epochs),
                    seed=seed,
                )

                column = f"{architecture}_{seed}"

                result[column] = predict_network(
                    model, correction, test
                )

                columns.append(column)

            result[f"{architecture} Ensemble"] = (
                result[columns].mean(axis=1)
            )

        predictions.append(result)

    return pd.concat(predictions).sort_index()


def summarize_neural(predictions):
    """Report individual and ensemble forecast performance."""

    rows = []

    models = [
        column for column in predictions.columns
        if column not in ("actual", "quarter")
    ]

    for period, sample in [
        ("all", predictions),
        *predictions.groupby("quarter"),
    ]:
        baseline = qlike_loss(
            sample.actual, sample["HAR + price"]
        ).mean()

        for model in models:
            score = qlike_loss(
                sample.actual, sample[model]
            ).mean()

            rows.append({
                "period": period,
                "model": model,
                "n": len(sample),
                "qlike": score,
                "vr": sample[model].sum() / sample.actual.sum(),
                "gain_vs_har_price_pct": 100 * (1 - score / baseline),
            })

    return pd.DataFrame(rows)


def summarize_neural_robustness(predictions):
    """Summarize forecast sensitivity to random initialization."""

    rows = []

    baseline = qlike_loss(
        predictions.actual, predictions["HAR + price"]
    ).mean()

    for architecture in ARCHITECTURES:
        scores = pd.Series([
            qlike_loss(
                predictions.actual,
                predictions[f"{architecture}_{seed}"],
            ).mean()
            for seed in SEEDS
        ])

        ensemble_score = qlike_loss(
            predictions.actual,
            predictions[f"{architecture} Ensemble"],
        ).mean()

        rows.append({
            "model": architecture,
            "mean_qlike": scores.mean(),
            "std_qlike": scores.std(),
            "min_qlike": scores.min(),
            "max_qlike": scores.max(),
            "seeds_beating_har": int((scores < baseline).sum()),
            "ensemble_qlike": ensemble_score,
            "ensemble_gain_pct": 100 * (
                1 - ensemble_score / baseline
            ),
        })

    return pd.DataFrame(rows).sort_values(
        "ensemble_qlike", ignore_index=True
    )


def tune_gru(data):
    """Rank GRU settings by pooled QLIKE on the 2024–2025 quarters."""
    development = data.loc[data.index + HORIZON < VALIDATION_QUARTERS[0]]
    quarters = pd.date_range("2024-01-01", "2025-10-01", freq="QS", tz="UTC")
    folds = list(quarterly_folds(development, quarters))
    n_forecasts = sum(len(validation) for _, _, validation in folds)

    scores = []
    for hidden_size, epochs in product((4, 8), (10, 20, 40)):
        losses = []
        for _, train, validation in folds:
            model, correction = fit_network(train, hidden_size=hidden_size, epochs=epochs)
            forecast = predict_network(model, correction, validation)
            losses.append(qlike_loss(validation.target, forecast))
        scores.append({
            "hidden_size": hidden_size,
            "epochs": epochs,
            "n": n_forecasts,
            "qlike": pd.concat(losses).mean(),
        })
    return pd.DataFrame(scores).sort_values("qlike", kind="stable", ignore_index=True)
