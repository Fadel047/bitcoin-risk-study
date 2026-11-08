# Bitcoin Volatility Forecasting

Can a model using recent realized variance improve 24-hour Bitcoin volatility forecasts over an EWMA benchmark? This study forecasts BTCUSDT spot variance every eight hours at **00:00, 08:00 and 16:00 UTC**. The target is the sum of the next 24 squared hourly log returns. A forecast issued at 08:00 covers the period ending at 08:00 the following day.

## Method

The study uses hourly BTCUSDT spot bars from January 2023 through September 2026. [Binance Public Data](https://github.com/binance/binance-public-data)

The 2024–2025 experiments compare model variants. The 2026 evaluation uses three quarterly walk-forward folds with expanding training windows. Each training target must end before the test quarter starts.

| Model | Inputs |
|---|---|
| EWMA | Exponentially weighted squared hourly returns with a seven-day half-life |
| HAR | Ridge regression on log realized variance over the past 1, 7 and 30 days |
| HAR + price | HAR inputs plus high–low range, relative volume and the past 24-hour return |

We score models on common forecast timestamps with QLIKE, where lower is better. To estimate uncertainty, we bootstrap calendar-week blocks so that neighboring forecasts with overlapping 24-hour targets are usually resampled together.

## 2026 results

| Model | Q1 | Q2 | Q3 | All 817 forecasts |
|---|---:|---:|---:|---:|
| EWMA | 0.3600 | 0.4006 | 0.5241 | 0.4286 |
| HAR | 0.3125 | 0.3497 | 0.4535 | 0.3722 |
| HAR + price | 0.2964 | 0.3238 | 0.4762 | 0.3658 |

HAR reduced pooled QLIKE by **13.2%** versus EWMA and improved it in each quarter. The paired QLIKE difference was −0.0564 (95% CI [−0.1292, −0.0008]). Adding price features reduced pooled QLIKE by 0.0064 (95% CI for HAR + price minus HAR [−0.0263, 0.0136]) and raised it in Q3. **HAR is the main model**, with EWMA as its benchmark and HAR + price as a sensitivity check.

Perpetual-futures positioning was tested separately in 2024–2025. Pooled QLIKE was 0.354 with positioning and 0.353 with price features alone. The 2026 comparison above uses spot data.

## Exploratory extension on downside risk

A separate experiment estimates the probability that an hourly low reaches 5% below the current spot close at any point over the next **72 hours**. It compares a direct logistic model with probabilities derived from a 72-hour HAR variance forecast. In the 2026 comparison, an equal-weight blend lowered Brier from 0.1296 to 0.1291 and lowered average precision from 0.2583 to 0.2483. The intervals for both differences include zero.

We compared the 8-, 24-, 72- and 168-hour barrier tests at the same forecast timestamps. The 72-hour test had the largest estimated Brier gain against historical event frequencies (+3.39%, 95% CI [−3.92%, 16.80%]). The intervals leave the choice of barrier horizon open.

## References

- Corsi (2009) motivates the use of realized variance at multiple horizons. This project adapts the HAR specification by fitting a ridge regression on log variance. [Journal of Financial Econometrics](https://doi.org/10.1093/jjfinec/nbp001)
- Patton (2011) discusses QLIKE for comparing variance forecasts using an imperfect realized variance proxy. [Journal of Econometrics](https://doi.org/10.1016/j.jeconom.2010.03.034)
