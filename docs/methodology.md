# Modeling and Validation

## Objective
Give a probability for each of the six temperature bins of Kalshi's daily "Highest temperature in NYC" event, so that it can be compared with the market price of each bin.

All numbers below were produced by `python -m src.build_dataset` and `python -m src.validate_model` on 2026-12-01 and can be regenerated with those two commands.

## 1. Target: what exactly is being predicted
- **Site.** The contract text reads "the maximum temperature recorded at New York City (CLINYC)". CLINYC is the NWS Daily Climate Report for Central Park (`KNYC`; GHCN-Daily `USW00094728`).
- **Value.** An integer number of degrees Fahrenheit.
- **Day.** The climate day runs midnight to midnight local *standard* time. In winter that is the ordinary calendar day; during daylight saving it is 1 AM to 1 AM.
- **Publisher.** Kalshi's series page names The Weather Company (weather.com/kalshi) as the settlement source for that site.
- **Check.** For every settled event the public API still returns (68 events, 2026-09-24 to 2026-11-30), the settled value equals the CLI high in the IEM archive: 68 of 68. `build_dataset` repeats this check on every run and writes `settlement_check.csv`.
- **Bins.** Each event has two open tails and four 2-degree bins. The wording is strict: "greater than 55" pays at 56 or above, "less than 48" pays at 47 or below, "between 54-55" is inclusive. `kalshi_bin_bounds` encodes this and is unit-tested.

GHCN-Daily is kept as a cross-check. It matches CLI on 99.6% of the 9,061 overlapping days since 2002, and every day since Oct 2021 is within 1 F. Three CLI entries from January 2012 are off by 20 F or more and are clearly bad archive records; they predate the forecast archive and only enter the 30-year climatology baseline.

## 2. Data
| Table (`data/processed/`) | Content |
| --- | --- |
| `observed_highs.csv` | CLI daily highs, 2002 to yesterday |
| `forecast_pairs.csv` | one row per model run and target day: forecast, ensemble spread, second opinion, observed high |
| `kalshi_markets.csv` | bins, bid/ask, results and settlement values |
| `nws_forecast_log.csv`, `prediction_log.csv` | timestamped snapshots written by `predict` |

**Forecast archive.** IEM stores every issued run of the National Blend of Models text bulletin (NBS) and of GFS MOS for `KNYC`. We use all runs since October 2021 (four per day per model). Because these are the bulletins as issued, a back-test sees exactly what a forecaster saw at the time. The NWS API serves only the current forecast, so `predict` logs a copy on each run to build that archive going forward.

**Point forecast from one run.** The bulletin's "max" covers the daytime period only. In the cold season the calendar-day high is sometimes set shortly after midnight ahead of a cold front, which the daytime max misses. The point forecast is therefore `max(daytime max, warmest 3-hourly temperature inside the climate day)`. On cold-season days at 24 h lead this lowers the error standard deviation from 2.66 F to 2.28 F and the bias from +1.19 F to +0.86 F.

**Lead time** is measured from run time to 00Z after the target day (7 PM EST). The NBM moved its run times from 01/07/13/19Z to 00/06/12/18Z in May 2026, so leads are matched within one hour.

**Second opinion.** Each NBM run is paired with the newest GFS MOS run for the same day that was already public (at least 6 hours old). The model uses the difference `GFS - NBM`.

## 3. The error model
For a given lead time,

```
observed - forecast = bias + c * (GFS - NBM) + sigma * Z
log sigma           = g0 + g1 * (NBM spread - 2)
```

What the cold-season data show (Nov-Feb, 630 days, 24 h lead):

| Finding | Evidence | Consequence |
| --- | --- | --- |
| NBM runs cold | mean error +0.86 F | fit `bias` instead of trusting the raw number |
| Fixed sigma = 3 F is too wide | error SD is 2.28 F | fit `sigma` |
| Uncertainty varies by day | error SD 1.8 F when NBM spread is 1 F, 2.0 at 2 F, 3.4 at 3 F, 5.3 at 4 F | let `sigma` depend on spread |
| Errors are not exactly Normal | excess kurtosis 1.4; Shapiro-Wilk p < 1e-9; errors of 6 F or more happen 2.7% of the time against 1.6% for a Normal | use the empirical distribution of standardised errors |
| Same-day forecasts are skewed | skewness 1.9 at 12 h lead | another reason for the empirical family |
| GFS adds information | out-of-sample RMSE 2.24 to 2.15 F when blended | fit `c` |

Fitting details:
- Maximum likelihood with an interval-censored likelihood, because both forecast and observation are integers: the probability of observing `y` is the mass on `[y - 0.5, y + 0.5)`.
- Training set for a target: same lead, day of year within 45 days, last 5 years, and only days whose observed high had been published when the forecast was issued. About 450 days per fit.
- `Z` families: `normal`, `student_t`, `empirical` (Gaussian-kernel smoothed residuals, rescaled so smoothing does not inflate the variance). `empirical` plus spread plus GFS is the default (`empirical_gfs`).

The output is a `HighDistribution`: one probability per integer temperature. Bin probabilities are sums over it, and `bin_probabilities` refuses bins that overlap or leave a gap, so the six numbers always sum to 1.

## 4. Validation
Rolling origin: for each target day the model is re-fitted on earlier days only, then scored against the CLI high. 390 cold-season days, 2023-11-01 to 2026-11-30. Bins are the real Kalshi strikes where the API still has them (29 days) and a Kalshi-style layout centred on the raw NBM forecast otherwise.

| Lead | Model | MAE (F) | RPS | Log score | Bin Brier | Top bin hit |
| --- | --- | --- | --- | --- | --- | --- |
| 36 h | climatology | 6.95 | 4.87 | 3.57 | 0.198 | 9% |
| 36 h | naive sigma = 3 | 2.20 | 1.57 | 2.47 | 0.131 | 30% |
| 36 h | normal + spread | 1.89 | 1.33 | 2.26 | 0.123 | 32% |
| 36 h | **empirical_gfs** | **1.84** | **1.30** | **2.24** | **0.122** | **34%** |
| 24 h | climatology | 6.96 | 4.88 | 3.57 | 0.201 | 9% |
| 24 h | naive sigma = 3 | 2.00 | 1.47 | 2.42 | 0.129 | 35% |
| 24 h | normal + spread | 1.72 | 1.20 | 2.16 | 0.118 | 41% |
| 24 h | **empirical_gfs** | **1.68** | **1.17** | **2.15** | 0.118 | 41% |
| 12 h | climatology | 6.95 | 4.87 | 3.57 | 0.191 | 14% |
| 12 h | naive sigma = 3 | 2.63 | 1.86 | 2.65 | 0.134 | 26% |
| 12 h | normal + spread | 1.88 | 1.39 | 2.38 | 0.123 | 31% |
| 12 h | **empirical_gfs** | **1.71** | **1.23** | **2.22** | **0.116** | **40%** |

RPS is the ranked probability score (discrete CRPS, in F). Bin Brier is the mean squared error of the six bin probabilities. All are "lower is better"; a forecaster who always says 1/6 scores a Bin Brier of 0.139.

Reading the table:
- The fitted model beats the fixed-sigma placeholder on every score at every lead, and the gain holds in each winter separately (24 h RPS 1.22 vs 1.44, 1.22 vs 1.45, 1.12 vs 1.57 for the winters starting 2023, 2024, 2025).
- At day-ahead leads the three error families are within noise of each other once sigma depends on spread. The choice of family matters at 12 h, where errors are skewed.
- Training-window width barely matters: 30, 45 and 60 days give RPS 1.238, 1.237 and 1.241 (24 h and 36 h pooled).

**Calibration** of the default model, all leads and bins pooled:

| Forecast probability | Cases | Mean forecast | Observed frequency |
| --- | --- | --- | --- |
| 0 to 0.1 | 4,950 | 0.033 | 0.028 |
| 0.1 to 0.2 | 1,949 | 0.155 | 0.169 |
| 0.2 to 0.3 | 2,661 | 0.249 | 0.248 |
| 0.3 to 0.4 | 1,456 | 0.342 | 0.354 |
| 0.4 to 0.5 | 541 | 0.441 | 0.436 |
| 0.5 to 0.6 | 72 | 0.530 | 0.431 |
| above 0.6 | 53 | 0.80 | 0.74 |

Below 0.5, where 99% of the cases are, forecasts and frequencies agree within 1.5 points. Above 0.5 there are too few cases to judge, and the 0.5 to 0.6 row suggests mild overconfidence, so probabilities above one half deserve extra caution.

## 5. Limitations
- **No intraday observations.** The model knows forecasts, not what the thermometer has already read today. On the event day the market does. `predict --observed-max-so-far` only removes outcomes that are already impossible. Probabilities are most trustworthy the day before.
- **No market comparison yet.** The validation shows the model is skilful and calibrated against outcomes. It does not show that it beats Kalshi prices; that needs historical prices at the time each forecast was issued.
- **Sample size.** About 450 training days per fit and 390 validation days. Differences in the third decimal are not meaningful.
- **Model upgrades.** The NBM changes over time; the 5-year window mixes versions.
- **One season validated.** The headline numbers are for Nov-Feb, the season of the betting window. Other months can be scored with `--months all`.
- **Tails.** Bust days (errors of 6 F or more, about 3% of days) drive most of the log-score loss. The empirical family widens the tails but cannot anticipate a specific bust.

## 6. Reproducibility and privacy
- Raw downloads are cached under `data/raw/`; derived tables under `data/processed/`. Both are git-ignored.
- Every table records dates, run times (UTC), lead hours, units and station IDs.
- Never commit credentials, `.env`, personal information, or private bet selections.
