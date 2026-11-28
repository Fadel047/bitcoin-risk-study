"""Check feature alignment, training cutoffs and the QLIKE calculation."""

import unittest

import numpy as np
import pandas as pd

from src.hourly_market_data import PRICE
from src.volatility.volatility_baseline import (
    POSITION,
    build_baseline_dataset,
    forecast_development,
    load_development_inputs,
)
from src.volatility.volatility_forecast import qlike_loss


class DataTests(unittest.TestCase):
    """Validate the development data and forecasts against known properties."""

    @classmethod
    def setUpClass(cls):
        """Load the historical inputs and build the development data once."""
        cls.prices, cls.metrics = load_development_inputs()
        cls.data, cls.quality = build_baseline_dataset(cls.prices, cls.metrics)

    def test_future_data_cannot_change_features(self):
        """Verify that removing future rows leaves the past features intact."""
        cutoff = pd.Timestamp("2024-06-01", tz="UTC")
        prices = self.prices[self.prices.timestamp <= cutoff].copy()
        metrics = self.metrics[self.metrics.create_time < cutoff].copy()
        truncated, _ = build_baseline_dataset(prices, metrics)
        columns = PRICE + POSITION
        pd.testing.assert_frame_equal(self.data.loc[:cutoff, columns], truncated[columns])

    def test_target_uses_next_three_returns(self):
        """Check the next-day target against the three future 8-hour returns."""
        time = pd.Timestamp("2024-03-01", tz="UTC")
        closes = self.data.loc[time:time + pd.Timedelta(hours=24), "close"].to_numpy()
        returns = np.diff(np.log(closes))
        self.assertAlmostEqual(self.data.at[time, "target"], returns @ returns)
        self.assertTrue(self.data.target.tail(3).isna().all())

    def test_zero_oi_not_a_minus_100_percent_signal(self):
        """Check that invalid open interest values do not become full drawdowns."""
        self.assertEqual(self.quality["nonpositive_oi_rows"], 346)
        self.assertFalse(self.data.oi_change_1d.le(-1).any())

    def test_training_targets_end_before_test(self):
        """Check the training cutoff using freshly computed folds."""
        _, folds = forecast_development(self.data)
        self.assertTrue((folds.train_end + pd.Timedelta(hours=24) < folds.start).all())

    def test_perfect_forecast_has_zero_qlike(self):
        """Verify that QLIKE is zero when forecasts equal realized variances."""
        variance = np.array([0.001, 0.1])
        np.testing.assert_allclose(qlike_loss(variance, variance), 0)
