# Bitcoin Volatility Forecasting

## Context and objective

Forecast BTCUSDT realized variance over the next 24 hours, updating every 8 hours (00:00, 08:00 and 16:00 UTC). The target is the sum of the next 24 squared hourly log returns. A second, exploratory objective is to estimate the probability of a 5% downside touch within 72 hours.

## Methodology

- Compare historical/persistence benchmarks, EWMA, log-variance HAR (ridge), XGBoost, MLP, GRU, LSTM and a dilated causal TCN.
- Assess spot price/range/volume features and, in preliminary experiments, perpetual-futures positioning data. Neural models encode 30 consecutive daily log-variance observations.
- Tune on expanding quarterly folds in 2024–2025; refit quarterly on targets ending strictly before each 2026 quarter. Compare MSE on log variance (with a training-sample smearing correction) and direct QLIKE training.
- Evaluate QLIKE, aggregate variance ratio, five-seed ensembles and paired calendar-week bootstrap intervals.

## Volatility results

January–September 2026, 817 common forecasts (lower QLIKE is better; variance ratio ideally 1):

| Model | QLIKE | Variance ratio | Gain vs HAR + price |
|---|---:|---:|---:|
| HAR + price | 0.3658 | 1.0961 | — |
| MLP MSE + price | 0.3066 | 1.0770 | 16.18% |
| GRU MSE + price | 0.3051 | 1.0806 | 16.62% |
| LSTM MSE + price | 0.3631 | 1.0711 | 0.75% |
| TCN MSE + price | 0.2941 | 1.0904 | 19.61% |
| TCN QLIKE + price | 0.2928 | 1.0599 | 19.97% |

Neural scores are five-seed ensemble scores. The MSE TCN is the provisional primary candidate (better development score and seed stability); the QLIKE TCN is an alternative. The TCN improves on the HAR benchmark, but its advantage over the GRU is not established by the nominal paired 95% intervals. Price features help across the tested neural configurations, although not all gains are statistically significant. Direct QLIKE training is not uniformly beneficial. The 2026 period informed subsequent experiments and model selection, so these results are exploratory rather than independent confirmation. Intervals are not adjusted for multiple comparisons. Overlapping targets and time dependence limit effective sample size.

## Reproduction

Install dependencies: `python -m pip install -r requirements-dev.txt`.

Hourly spot archives are cached under `data/hourly_archives/` and downloaded from Binance on a cache miss. The legacy development/positioning workflows and existing data tests also require local `data/prices_8h.csv` and `data/metrics_5m.csv` (not tracked by Git). Downside analyses use the local positioning data or the corresponding cached archives. Generated results are stored in `results/` and are not tracked.

```bash
python -m pytest -q
python run_analysis.py volatility
python run_analysis.py tune-neural
python run_analysis.py neural-comparison
python run_analysis.py tune-neural-experiments
python run_analysis.py neural-experiments
```

The last command reuses the saved neural comparison predictions for MSE + price. Run the commands in order. `python run_analysis.py --help` lists the retained volatility commands. The XGBoost/GRU comparison uses `tune-xgboost`, `tune-gru`, then `volatility-ml`.

The downside study is run separately:

```bash
python run_crash_analysis.py horizons
python run_crash_analysis.py downside
python run_crash_analysis.py statistical
python run_crash_analysis.py ml
```

Model logic lives in `src/volatility/` and `src/crash/`; root scripts handle analysis orchestration and result output. Shared market data utilities remain in `src/hourly_market_data.py`.

## References

- [Binance Public Data](https://github.com/binance/binance-public-data) — market data.
- [Corsi (2009)](https://doi.org/10.1093/jjfinec/nbp001) — heterogeneous autoregressive realized volatility.
- [Patton (2011)](https://doi.org/10.1016/j.jeconom.2010.03.034) — volatility forecast comparison and QLIKE.
