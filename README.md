# Bitcoin Risk Study

How predictable is Bitcoin risk, and when does a more complex model actually improve the forecast?

This quantitative research project explores two complementary problems using BTCUSDT market data: forecasting realized volatility and estimating the probability of a sharp downside move.

## Research scope

| Study | Forecast target | Models |
|---|---|---|
| Volatility forecasting | Realized variance over the next 24 hours | EWMA, HAR, XGBoost, MLP, GRU, LSTM, TCN |
| Crash risk forecasting | Probability of touching a level 5% below the current price within 72 hours | Logistic regression, Random Forest, XGBoost, MLP, GRU, TCN, MLP with flattened historical inputs |

Both studies update forecasts every eight hours using hourly Binance spot data from January 2023 to September 2026. Historical benchmarks, price-based features and selected futures positioning experiments provide additional points of comparison.

## Methodology

- Feature engineering: realized variance, price ranges, volume, momentum, downside asymmetry and drawdowns.
- Expanding-window quarterly validation, with training labels fully observed before each forecast fold and hyperparameter tuning on 2024–2025.
- Evaluation using QLIKE and variance ratios for volatility, and Brier score, average precision, log loss and ROC-AUC for crash probabilities.
- Feature ablation, alternative training objectives, five-seed robustness tests, ensembles and paired block-bootstrap intervals.

## Research findings

Neural networks show promising improvements in volatility forecasting, particularly when enriched with market features. For crash probabilities, tree-based models remain competitive, while the value of neural architectures depends heavily on feature selection and training stability. Historical-input ablations and ensembles reveal a more nuanced trade-off between predictive performance and model complexity.

The 2026 evaluation informed subsequent experiments, including the choice of crash horizon. Results are therefore exploratory, not confirmation on an untouched holdout. Overlapping forecast windows, regime changes and multiple comparisons limit statistical conclusions.

## Run the study

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Volatility experiments (run in order):

```bash
python run_analysis.py volatility
python run_analysis.py tune-xgboost
python run_analysis.py tune-gru
python run_analysis.py volatility-ml
python run_analysis.py tune-neural
python run_analysis.py neural-comparison
python run_analysis.py tune-neural-experiments
python run_analysis.py neural-experiments
```

Crash risk experiments (run in order):

```bash
python run_crash_analysis.py horizons
python run_crash_analysis.py statistical
python run_crash_analysis.py ml
python run_crash_analysis.py neural
python run_crash_analysis.py neural-test
python run_crash_analysis.py neural-robustness
python run_crash_analysis.py flatten
python run_crash_analysis.py final
```

The `final` command compares saved statistical, tree-based and neural ensemble forecasts on common timestamps, overall and by quarter. Use `--help` with either script for additional experiments.

Hourly spot archives are downloaded on demand from Binance and cached in `data/hourly_archives/`. Legacy positioning experiments and data-dependent tests also require the historical `data/prices_8h.csv` and `data/metrics_5m.csv` inputs, which are not tracked by Git. The optional `downside` command additionally uses futures positioning archives. Generated predictions and evaluation tables are saved in `results/`.

## Project structure

```text
src/
  hourly_market_data.py   # Shared market data and features
  results.py              # Result export and forecast alignment
  volatility/             # Variance forecasting models and experiments
  crash/                  # Downside probability models and experiments
tests/                    # Data, models and temporal validation tests
run_analysis.py           # Volatility experiments
run_crash_analysis.py     # Crash risk experiments
```

## References

- [Binance Public Data](https://github.com/binance/binance-public-data)
- [Corsi (2009) — HAR model](https://doi.org/10.1093/jjfinec/nbp001)
- [Patton (2011) — volatility forecast comparison](https://doi.org/10.1016/j.jeconom.2010.03.034)
