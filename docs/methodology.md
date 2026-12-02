# Modeling and Validation

## Objective
Give a probability for each of the six temperature bins of Kalshi's daily "Highest temperature in NYC" event, so that it can be compared with the market price of each bin.

All numbers below were produced on 2026-12-02 with the sample frozen at 2026-11-30, and can be regenerated with one command: `python -m src.reproduce --end 2026-11-30` (see section 8).

## 1. Target: what exactly is being predicted
- **Site.** The contract text reads "the maximum temperature recorded at New York City (CLINYC)". CLINYC is the NWS Daily Climate Report for Central Park (`KNYC`; GHCN-Daily `USW00094728`).
- **Value.** An integer number of degrees Fahrenheit.
- **Day.** The climate day runs midnight to midnight local *standard* time. In winter that is the ordinary calendar day; during daylight saving it is 1 AM to 1 AM.
- **Publisher.** Kalshi's series page names The Weather Company (weather.com/kalshi) as the settlement source for that site.
- **Check.** For every settled event the live API still returns (68 events, 2026-09-24 to 2026-11-30), the settled value equals the CLI high in the IEM archive: 68 of 68. `build_dataset` repeats this check on every run and writes `settlement_check.csv`. Over the full back-test sample (365 cold-season events since November 2023, section 5) the bin Kalshi paid out is the bin that contains our CLI high on 365 of 365 events (`settlement_agreement.csv`).
- **Bins.** Each event has two open tails and four 2-degree bins. The wording is strict: "greater than 55" pays at 56 or above, "less than 48" pays at 47 or below, "between 54-55" is inclusive. `kalshi_bin_bounds` encodes this and is unit-tested.

GHCN-Daily is kept as a cross-check. It matches CLI on 99.6% of the 9,061 overlapping days since 2002, and every day since Oct 2021 is within 1 F. Three CLI entries from January 2012 are off by 20 F or more and are clearly bad archive records; they predate the forecast archive and only enter the 30-year climatology baseline.

## 2. Data
| Table (`data/processed/`) | Content |
| --- | --- |
| `observed_highs.csv` | CLI daily highs, 2002 to yesterday |
| `forecast_pairs.csv` | one row per model run and target day: forecast, ensemble spread, second opinion, observed high |
| `kalshi_markets.csv` | bins, bid/ask, results and settlement values (live API, about 70 days) |
| `kalshi_markets_history.csv` | the same for every event since 2021 (live API plus Kalshi's `/historical` archive) |
| `kalshi_quotes.csv` | bid/ask of every bin at five fixed decision times, from hourly candlesticks |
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

## 4. Validation against outcomes
Rolling origin: for each target day the model is re-fitted on earlier days only, then scored against the CLI high. 390 cold-season days, 2023-11-01 to 2026-11-30. Bins are the real Kalshi strikes of that day (364 days) and a Kalshi-style layout centred on the raw NBM forecast for the 26 days whose archived event is incomplete.

| Lead | Model | MAE (F) | RPS | Log score | Bin Brier | Top bin hit |
| --- | --- | --- | --- | --- | --- | --- |
| 36 h | climatology | 6.95 | 4.87 | 3.57 | 0.204 | 6% |
| 36 h | naive sigma = 3 | 2.20 | 1.57 | 2.47 | 0.133 | 28% |
| 36 h | normal + spread | 1.89 | 1.33 | 2.26 | 0.124 | 34% |
| 36 h | **empirical_gfs** | **1.84** | **1.30** | **2.24** | **0.123** | **35%** |
| 24 h | climatology | 6.96 | 4.88 | 3.57 | 0.204 | 7% |
| 24 h | naive sigma = 3 | 2.00 | 1.47 | 2.42 | 0.131 | 32% |
| 24 h | normal + spread | 1.72 | 1.20 | 2.16 | 0.119 | 39% |
| 24 h | **empirical_gfs** | **1.68** | **1.17** | **2.15** | 0.119 | 39% |
| 12 h | climatology | 6.95 | 4.87 | 3.57 | 0.203 | 6% |
| 12 h | naive sigma = 3 | 2.63 | 1.86 | 2.65 | 0.142 | 22% |
| 12 h | normal + spread | 1.88 | 1.39 | 2.38 | 0.127 | 34% |
| 12 h | **empirical_gfs** | **1.71** | **1.23** | **2.22** | **0.120** | **40%** |

RPS is the ranked probability score (discrete CRPS, in F). Bin Brier is the mean squared error of the six bin probabilities. All are "lower is better"; a forecaster who always says 1/6 scores a Bin Brier of 0.139.

Reading the table:
- The fitted model beats the fixed-sigma placeholder on every score at every lead.
- At day-ahead leads the error families are within noise of each other once sigma depends on spread. The choice of family matters at 12 h, where errors are skewed.

**Calibration** of the default model, all leads and bins pooled:

| Forecast probability | Cases | Mean forecast | Observed frequency |
| --- | --- | --- | --- |
| 0 to 0.1 | 4,850 | 0.034 | 0.033 |
| 0.1 to 0.2 | 2,330 | 0.148 | 0.146 |
| 0.2 to 0.3 | 2,138 | 0.250 | 0.258 |
| 0.3 to 0.4 | 1,672 | 0.342 | 0.373 |
| 0.4 to 0.5 | 524 | 0.435 | 0.399 |
| 0.5 to 0.6 | 74 | 0.533 | 0.378 |
| above 0.6 | 79 | 0.77 | 0.44 |

Below 0.5, where 98% of the cases are, forecasts and frequencies agree within about 4 points. Above 0.5 the model is overconfident: when it says 53% the bin happens 38% of the time, and its rare calls above 60% come true less than half the time. Any probability above one half from this model must be shrunk before it is used.

## 5. Validation against the market
The model being skilful against outcomes says nothing about whether it beats Kalshi. `src.kalshi_history` and `src.market_backtest` test that directly.

**Prices.** Kalshi publishes hourly candlesticks with the closing bid and ask of every market, back to 2021. For each of the 365 cold-season events from 2023-11-01 to 2026-11-30 we take the bid/ask standing at five decision times: 11:00, 16:00 and 22:00 EST on the day before the target day (D-1), and 04:00 and 10:00 EST on the target day (D). Markets open at 10:00 EST on D-1. A quote is the close of the last candle that ended at or before the decision time, never a later one.

**Model at the same moment.** At each decision time the model uses the newest NBM run whose nominal time is at least 2 hours earlier (bulletins are public well within that), re-fitted on days verified before that run.

**Market probability.** Bid/ask midpoint of each bin, rescaled so the six sum to 1.

**Tightly quoted events.** In 2023-24 these markets were thin: the median spread at 16:00 D-1 was 9 cents and the mean 25 cents, against 4, 1 and 1 cents in the three seasons after. A midpoint of a 50-cent spread is not an opinion, so the fair comparison uses only events in which every bin had a spread of at most 10 cents. Both views are reported.

Brier score per contract bin, tightly quoted events (lower is better):

| Decision time (EST) | Events | Climatology | Raw NBM, sigma = 3 | Model | Market | Blend |
| --- | --- | --- | --- | --- | --- | --- |
| D-1 11:00 | 194 | 0.208 | 0.135 | 0.124 | **0.112** | 0.114 |
| D-1 16:00 | 225 | 0.209 | 0.135 | 0.124 | **0.115** | 0.115 |
| D-1 22:00 | 223 | 0.211 | 0.134 | 0.119 | **0.108** | 0.109 |
| D 04:00 | 168 | 0.209 | 0.134 | 0.117 | **0.090** | 0.092 |
| D 10:00 | 233 | 0.206 | 0.144 | 0.121 | **0.087** | 0.088 |

All events, including the thin early ones: model 0.121, market 0.119, blend 0.116 at D-1 16:00.

What this says, plainly:
- **The market is better than the model at every decision time.** At D-1 16:00 the paired difference in Brier (model minus market) is +0.0090, 95% bootstrap interval +0.0040 to +0.0141 over 225 events; the market has the lower Brier on 66% of days. In the most liquid full season, 2025-26, the gap is +0.0123 (+0.0072 to +0.0175).
- **The gap grows on the event day**, because the market sees the morning's temperatures and the model does not. Betting on the event day with this model is not defensible.
- **Blending does not beat the market either.** The blend is a linear pool whose market weight is re-estimated for every day from earlier tightly quoted events only. That weight ends at 0.85 to 1.0, and the blend is within noise of the market (difference +0.0006, interval -0.0011 to +0.0022).
- The model only looks competitive in the first season, when quotes were wide and few people traded.

So the edge hypothesis "NBM plus a fitted error model is sharper than Kalshi's price" is not supported by the data. The likely reason is information: the market also prices in higher-resolution and more recent guidance than the two bulletins this model reads.

## 6. From probabilities to bets
`src.betting` holds the rule; `src.daily_bet` applies it to the live market; `src.market_backtest` replays it on history.

- **Probability used for betting.** `q = (1 - w) * model + w * market`, with `w` the market weight. Given section 5, `w` should be high: the default assumption is that the market is right.
- **Price.** YES is bought at the ask; NO costs `1 - yes bid`. The spread is always paid. Kalshi's taker fee (`0.07 * p * (1 - p)` per contract) is not part of the course game and is applied as a stress test only.
- **Edge and expected profit.** `edge = q - p`. For a stake `s`, expected profit is `s * q / p - s` (the course formula).
- **Stake.** Fractional Kelly: full Kelly for a binary contract is `f* = (q - p) / (1 - p)` of the bankroll; the stake is `kelly_fraction * f* * 1000`, rounded down to whole dollars and capped at 200. A fraction well below 1 is used because the back-test shows that realised profit runs far below what the stated edges promise.
- **Selection.** Both sides of all six bins are candidates. A candidate must have a two-sided quote, a spread and price inside the configured limits, an edge of at least `min_edge` and a win probability of at least `min_win_prob`. Among those, the one with the highest expected log growth is taken. If none passes, the answer is "no bet" and the cash stays.
- **Five bets.** A missing bet is scored as a 50% forecast with no stake. When the events left equal the bets left, a bet is forced: among tradeable candidates within `forced_edge_tolerance` of the best edge, the side most likely to win, at the minimum stake.
- **Timing.** Bets are placed the day before the target day. Same-day bets are flagged and discouraged.

All parameters live in `Strategy`. The repository ships neutral example values (`strategy.example.json`); the values the team trades with are in a git-ignored `strategy.local.json`, and the back-test results for them are written to the git-ignored `reports/` folder.

**How the rule is evaluated.** `market_backtest` places at most one bet per past event and settles it at the real outcome, reports hit rate against stated win probability, return on stake with a bootstrap interval, the Brier score of the bets, a sensitivity grid over the main parameters, and a replay of the five-bet game on every historical two-week window. Results are split at 2025-11-01: parameters are meant to be chosen on earlier events and checked on later ones. The parameters proposed for the team were written after seeing the whole table, so the later period is not a clean hold-out and is not presented as one.

## 7. Limitations
- **No intraday observations.** The model knows forecasts, not what the thermometer has already read today. On the event day the market does. `predict --observed-max-so-far` only removes outcomes that are already impossible. Probabilities are most trustworthy the day before.
- **No demonstrated edge over the market.** Section 5: the market scores better than the model, and a blend does not beat the market. A back-test profit of the betting rule, where one appears, is not statistically distinguishable from zero.
- **Two guidance sources.** The model reads the NBM bulletin and GFS MOS. It does not use NAM or ECMWF guidance, hourly-updating guidance (LAMP, HRRR) or observations, all of which the market can price in.
- **Quotes, not fills.** Back-test prices are the best bid/ask at the end of an hour. Size at that price is not checked; the course game has no size limit, a real account does.
- **Sample size.** About 450 training days per fit, 390 validation days and 225 tightly quoted market days. Differences in the third decimal are not meaningful.
- **Model upgrades.** The NBM changes over time; the 5-year window mixes versions.
- **One season validated.** The headline numbers are for Nov-Feb, the season of the betting window. Other months can be scored with `--months all`.
- **Tails.** Bust days (errors of 6 F or more, about 3% of days) drive most of the log-score loss. The empirical family widens the tails but cannot anticipate a specific bust.

## 8. Reproducibility and privacy
- `python -m src.reproduce` runs the downloads, the validation and the market back-test in order and collects every table and figure in `reports/`, with the headline numbers in `reports/RESULTS.md`. `--end YYYY-MM-DD` freezes the sample; `--offline` reuses downloaded data. Bootstrap seeds are fixed, so the same data gives the same numbers.
- Raw downloads are cached under `data/raw/`; derived tables under `data/processed/`. Both are git-ignored, as are `reports/`, `bets/` (bet log, email drafts, rehearsals) and `strategy.local.json`.
- Every table records dates, run times (UTC), lead hours, units and station IDs.
- Never commit credentials, `.env`, personal information, or private bet selections.
