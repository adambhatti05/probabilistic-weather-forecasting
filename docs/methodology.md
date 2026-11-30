# Modeling and Validation Plan

## Objective
Estimate a probability distribution for the daily maximum temperature relevant to a specified NYC weather-market contract, then compare the model probability with the market-implied probability. The target is the contract's actual settlement definition, not a loosely defined citywide temperature.

## 1. Verify target and provenance
- Read the full contract rules and record the URL and retrieval timestamp.
- Identify the exact settlement station, official observation source, local-day boundary, rounding convention, and correction rules.
- Verify the NOAA station identifier and historical coverage.
- Treat the configured Central Park station as provisional until verified.

## 2. Build reproducible data
Historical observations use NOAA GHCN-Daily TMAX. Operational forecasts use NWS hourly forecasts aggregated to local calendar-day highs. Preserve target date, forecast issue/retrieval time, lead time, forecast high, observed high, station ID, and source metadata.

Avoid look-ahead bias: a historical forecast must be one that was actually available at the simulated prediction time. Today's forecast is not a substitute for a historical forecast archive.

## 3. Establish baselines
Compare seasonal/day-of-year climatology, the raw NWS forecast, and a bias-adjusted NWS forecast. The starter probability module uses a Normal approximation centered on a point forecast. Its default 3°F standard deviation is a placeholder, not a fitted result.

## 4. Estimate uncertainty
Pair archived forecasts with observations and estimate error distributions by lead time and relevant regimes. Test whether Normal errors are reasonable; compare empirical residual distributions or quantile methods if errors are skewed or heavy-tailed. Do not tune on the final evaluation period.

## 5. Translate forecasts into contract probabilities
For an integer daily high, the starter implementation assigns rounded integer t the interval [t - 0.5, t + 0.5). Confirm this matches the official settlement convention before using it.

## 6. Compare market prices
Record executable quotes, contract URLs, sides, timestamps, and rules. Consider bid/ask spread, liquidity, fees, slippage, dependence between events, and model uncertainty. The starter market comparison excludes these costs and is only a diagnostic.

## 7. Evaluate out of sample
Use chronological splits or rolling-origin backtests. Report point-forecast MAE, Brier scores for binary events, calibration summaries, lead-time performance, sample sizes, and uncertainty. A few successful outcomes do not establish a reliable forecasting advantage.

## Reproducibility and privacy
- Keep raw and derived data separate.
- Log retrieval timestamps, units, timezones, station IDs, and model versions.
- Clearly label assumptions, exploratory findings, and validated results.
- Never commit credentials, .env, personal information, or private bet selections.
- Do not claim profitability without cost-aware, reproducible evaluation.
