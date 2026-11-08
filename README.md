# Bitcoin Volatility Forecasting

## Context

Bitcoin volatility varies over time. A short-term forecast estimates how much prices may fluctuate over the next day. This study uses hourly BTCUSDT spot bars. [Binance Public Data](https://github.com/binance/binance-public-data)

## Objective

Forecast realized variance over the next 24 hours and update the forecast every 8 hours. The study compares a HAR model with an EWMA benchmark and tests whether spot price and volume features improve the forecasts.

## Project scope

- Build the realized variance target from hourly log returns and evaluate the forecasts on successive periods.
- Use the development sample to explore spot and perpetual-futures positioning features before evaluating the spot models on later data.
- Explore whether variance forecasts help estimate the probability of Bitcoin trading at least 5% below its current price within 72 hours. Compare this setup with shorter and longer downside horizons.

## References

- Corsi (2009) motivates the use of realized variance at multiple horizons. This project adapts the HAR specification by fitting a ridge regression on log variance. [Journal of Financial Econometrics](https://doi.org/10.1093/jjfinec/nbp001)
- Patton (2011) discusses QLIKE for comparing variance forecasts using an imperfect realized variance proxy. [Journal of Econometrics](https://doi.org/10.1016/j.jeconom.2010.03.034)
