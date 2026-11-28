"""Neural networks for downside probability forecasting."""

from itertools import product

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler

from .downside_ml import FAMILIES, HORIZON, TEST_START
from .downside_statistical import MODELS


class MLP(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x):
        return self.network(x[:, -1]).squeeze(-1)


class MLPFlatten(nn.Module):
    def __init__(self, input_size, hidden_size, lookback=21):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size * lookback, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x):
        return self.network(x.flatten(start_dim=1)).squeeze(-1)

    
class GRU(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.gru = nn.GRU(
            input_size, hidden_size, batch_first=True
        )
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, x):
        _, hidden = self.gru(x)
        return self.output(hidden[-1]).squeeze(-1)


class TCN(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        layers = []
        channels = input_size

        for dilation in (1, 2, 4, 8):
            layers.extend([
                nn.ConstantPad1d((2 * dilation, 0), 0),
                nn.Conv1d(
                    channels, hidden_size,
                    kernel_size=3, dilation=dilation
                ),
                nn.ReLU(),
            ])
            channels = hidden_size

        self.network = nn.Sequential(*layers)
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, x):
        x = self.network(x.transpose(1, 2))
        return self.output(x[:, :, -1]).squeeze(-1)


NETWORKS = {
    "MLP": MLP,
    "GRU": GRU,
    "TCN": TCN,
    "MLPFlatten": MLPFlatten,
}

def flatten_configurations():
    return {
        f"MLPFlatten|All|{hidden}|{epochs}":
            ("MLPFlatten", "All", hidden, epochs)
        for hidden, epochs in product(
            (1, 2, 4), (10, 20))}


def build_sequences(data, columns, lookback=21):
    """Build sequences ending at each forecast timestamp."""
    values = data[columns].to_numpy(
        dtype=np.float32, copy=True
    )

    windows = np.lib.stride_tricks.sliding_window_view(
        values, lookback, axis=0
    ).transpose(0, 2, 1)

    index = data.index[lookback - 1:]

    valid = (
        index - data.index[:len(index)]
        == pd.Timedelta(hours=8 * (lookback - 1)))

    return windows[valid].copy(), index[valid]


def fit_network(x, y, kind, hidden_size, epochs, seed=42):
    torch.manual_seed(seed)

    scaler = StandardScaler()
    shape = x.shape

    x = scaler.fit_transform(
        x.reshape(-1, shape[-1])
    ).reshape(shape)

    dataset = TensorDataset(
        torch.tensor(x, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32),)

    loader = DataLoader(
        dataset, batch_size=64, shuffle=True,
        generator=torch.Generator().manual_seed(seed))

    model = NETWORKS[kind](shape[-1], hidden_size)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-2,)

    criterion = nn.BCEWithLogitsLoss()

    model.train()
    for _ in range(epochs):
        for features, target in loader:
            optimizer.zero_grad()
            loss = criterion(model(features), target)
            loss.backward()
            optimizer.step()

    return model, scaler


def predict_network(model, scaler, x):
    shape = x.shape

    x = scaler.transform(
        x.reshape(-1, shape[-1])
    ).reshape(shape)

    model.eval()
    with torch.no_grad():
        logits = model(
            torch.tensor(x, dtype=torch.float32))
        return torch.sigmoid(logits).numpy()


def configurations():
    configs = {}

    for kind, family, hidden, epochs in product(
        ("MLP", "GRU", "TCN"), FAMILIES, (4, 8), (10, 20)):
        name = f"{kind}|{family}|{hidden}|{epochs}"
        configs[name] = (kind, family, hidden, epochs)

    return configs

def predict_neural(data, quarters, configs, seed=42):
    families = {config[1] for config in configs.values()}

    sequences = {
        family: build_sequences(data, MODELS[family])
        for family in families}

    forecasts = []

    for start in quarters:
        end = start + pd.DateOffset(months=3)
        result = None

        for name, config in configs.items():
            kind, family, hidden, epochs = config
            x, index = sequences[family]

            train = index + HORIZON < start
            test = (index >= start) & (index < end)

            y = data.loc[index, "breach"].to_numpy(
                dtype=np.float32)

            if not test.any() or np.unique(y[train]).size < 2:
                raise ValueError("Incomplete neural fold")

            model, scaler = fit_network(
                x[train], y[train],
                kind, hidden, epochs, seed)

            probabilities = predict_network(
                model, scaler, x[test])

            if result is None:
                result = pd.DataFrame({
                    "actual": y[test].astype(int),
                    "Historical": y[train].mean(),
                }, index=index[test])

            result[name] = probabilities

        forecasts.append(result)

    return pd.concat(forecasts)


def select_configs(tuning, configs):
    ranked = tuning.loc[tuning.model.isin(configs)].copy()

    ranked["algorithm"] = ranked.model.map(
        lambda name: configs[name][0]
    )

    ranked["family"] = ranked.model.map(
        lambda name: configs[name][1]
    )

    return ranked.sort_values(
        "brier", kind="stable"
    ).drop_duplicates(["algorithm", "family"])