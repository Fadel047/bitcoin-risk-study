"""Temporal feature ablation and regularization for downside probabilities."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .downside_risk import BARRIER_RATIO, DOWNSIDE_HOURS, future_hourly_low
from ..hourly_market_data import EPS, HAR, PRICE, hourly_variance_features, spot_price_features

MOMENTUM = ["return_8h", "return_7d", "return_30d"]
ASYMMETRY = ["downside_ratio_1d", "downside_ratio_7d", "skew_7d"]
DRAWDOWN = ["drawdown_7d", "drawdown_30d"]
MODELS = {
    "HAR": HAR,
    "Price": PRICE,
    "Price + momentum": PRICE + MOMENTUM,
    "Price + asymmetry": PRICE + ASYMMETRY,
    "Price + drawdown": PRICE + DRAWDOWN,
    "All": PRICE + MOMENTUM + ASYMMETRY + DRAWDOWN,
}
C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)


def build_features(prices):
    bars = prices.resample("8h", label="right", closed="right").agg({
        "high": "max", "low": "min", "close": "last", "volume": "sum"
    })
    bars = bars.where(prices.close.resample("8h", label="right", closed="right").count().eq(8))
    data = hourly_variance_features(prices)[HAR].join(spot_price_features(bars), how="right")
    log_price = np.log(prices.close)
    returns = log_price.diff()
    for hours, name in ((8, "8h"), (168, "7d"), (720, "30d")):
        data[f"return_{name}"] = log_price.diff(hours)
    for days in (1, 7):
        squared = returns.pow(2)
        negative = squared.where(returns.lt(0), 0).where(returns.notna())
        data[f"downside_ratio_{days}d"] = negative.rolling(24 * days).sum() / squared.rolling(24 * days).sum().clip(lower=EPS)
    data["skew_7d"] = returns.rolling(168).skew()
    for days in (7, 30):
        data[f"drawdown_{days}d"] = log_price - log_price.rolling(24 * days + 1).max()
    low = future_hourly_low(prices, DOWNSIDE_HOURS)
    data["breach"] = low.le(BARRIER_RATIO * prices.close).where(low.notna() & prices.close.notna())
    return data.replace([np.inf, -np.inf], np.nan).dropna(subset=MODELS["All"] + ["breach"])


def predict(data, quarters, configurations):
    forecasts = []
    horizon = pd.Timedelta(hours=DOWNSIDE_HOURS)
    for start in quarters:
        train = data.loc[data.index + horizon < start]
        test = data.loc[(data.index >= start) & (data.index < start + pd.DateOffset(months=3))]
        y = train.breach.astype(int)
        if y.nunique() < 2 or test.empty:
            raise ValueError("Incomplete downside fold")
        result = pd.DataFrame({"actual": test.breach.astype(int), "Historical": y.mean()})
        for name, (columns, c) in configurations.items():
            model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=1000))
            model.fit(train[columns], y)
            result[name] = model.predict_proba(test[columns])[:, 1]
        forecasts.append(result)
    return pd.concat(forecasts)


def scores(predictions):
    y = predictions.actual
    two_classes = y.nunique() == 2
    return pd.DataFrame([{
        "model": name, "n": len(y), "event_rate": y.mean(),
        "average_precision": average_precision_score(y, predictions[name]) if two_classes else np.nan,
        "brier": brier_score_loss(y, predictions[name]),
        "log_loss": log_loss(y, predictions[name], labels=[0, 1]),
        "roc_auc": roc_auc_score(y, predictions[name]) if two_classes else np.nan,
    } for name in predictions.columns if name != "actual"])
