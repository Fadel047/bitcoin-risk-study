import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from volatility import ROOT, HAR, PRICE, POSITION, build_data, losses


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prices = pd.read_csv(ROOT / 'data/prices_8h.csv', parse_dates=['timestamp'])
        cls.metrics = pd.read_csv(ROOT / 'data/metrics_5m.csv', parse_dates=['create_time'])
        cls.data, cls.quality = build_data(cls.prices, cls.metrics)

    def test_future_data_cannot_change_features(self):
        cutoff = pd.Timestamp('2024-06-01', tz='UTC')
        prices = self.prices[self.prices.timestamp <= cutoff].copy()
        metrics = self.metrics[self.metrics.create_time < cutoff].copy()
        truncated, _ = build_data(prices, metrics)
        pd.testing.assert_frame_equal(self.data.loc[:cutoff, PRICE + POSITION], truncated[PRICE + POSITION])

    def test_target_uses_next_three_returns(self):
        t = pd.Timestamp('2024-03-01', tz='UTC')
        closes = self.data.loc[t:t+pd.Timedelta(hours=24), 'close'].to_numpy()
        expected = np.diff(np.log(closes)) @ np.diff(np.log(closes))
        self.assertAlmostEqual(self.data.at[t, 'target'], expected)
        self.assertTrue(self.data.target.tail(3).isna().all())

    def test_zero_oi_not_a_minus_100_percent_signal(self):
        self.assertEqual(self.quality['nonpositive_oi_rows'], 346)
        self.assertFalse(self.data.oi_change_1d.le(-1).any())

    def test_training_targets_end_before_test(self):
        folds = pd.read_csv(ROOT / 'results/folds.csv', parse_dates=['start', 'train_end'])
        self.assertTrue((folds.train_end + pd.Timedelta(hours=24) < folds.start).all())

    def test_perfect_forecast_has_zero_qlike(self):
        np.testing.assert_allclose(losses(np.array([.001, .1]), np.array([.001, .1])), 0)


if __name__ == '__main__':
    unittest.main()
