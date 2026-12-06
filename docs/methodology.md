# Modeling and Validation

The default model is `lamp_obs`. It combines the NBM with second opinions from GFS MOS and LAMP, the forecast's own revisions and the hourly Central Park thermometer readings. The dashboard and the daily bet routine both use it unless `BET_MODEL=empirical_gfs` is set. `empirical_gfs` (NBM with one second opinion from GFS MOS) is the earlier model and is kept as the comparison baseline in every table.

**Why `lamp_obs` is the default.** On past days it had the lower mean absolute error and the lower Bin Brier at all five leads tested (section 4; at 12 h, MAE 1.26 F against 1.71 F and Bin Brier 0.100 against 0.120), and the lower Brier against the outcome at all five market decision times (section 5). The choice was made on the same sample the covariates were selected on, so the size of the improvement is somewhat optimistic. It does not make the model better than the market: Kalshi's prices scored better than both models at every decision time, which is why bets are priced on a blend of model and market (section 6). Neither model has demonstrated a profit. The numerical tables below were re-run on 2026-12-03 with the corrected timestamp and book filters, on the sample frozen at 2026-11-30. Reproduce them with `python -m src.reproduce --experimental --end 2026-11-30`.

For an actionable forecast, live and historical workflows both select the newest NBM run between two and nine hours old at the decision timestamp. Archived candle closes must be at or before that instant and at most one hour old. A live snapshot must be within five minutes of the email time. Its timestamp is the HTTP response date (or request time adjusted for cache age), which describes the snapshot, not the last change in the order book.


## Objective
Give a probability for each of the six temperature bins of Kalshi's daily "Highest temperature in NYC" event, so that it can be compared with the market price of each bin.

All numbers below were produced on 2026-12-03 with the sample frozen at 2026-11-30, and can be regenerated with one command: `python -m src.reproduce --end 2026-11-30` (see section 8).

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
| `forecast_pairs.csv` | one row per model run and target day: forecast, ensemble spread, the covariates of section 3, observed high |
| `forecast_temps.csv` | the 3-hourly temperatures of every NBM run for its first 13 hours |
| `hourly_obs.csv` | hourly thermometer readings at Central Park |
| `kalshi_markets.csv` | bins, bid/ask, results and settlement values (live API, about 70 days) |
| `kalshi_markets_history.csv` | the same for every event since 2021 (live API plus Kalshi's `/historical` archive) |
| `kalshi_quotes.csv` | bid/ask of every bin at five fixed decision times, from hourly candlesticks |
| `nws_forecast_log.csv`, `prediction_log.csv` | timestamped snapshots written by `predict` |

**Forecast archive.** IEM stores every issued run of the National Blend of Models text bulletin (NBS), of GFS MOS and of LAMP (`LAV`, the hourly-updating short-range guidance) for `KNYC`. We use all archived runs since October 2021 (four per day per model; all 24 daily LAMP runs in recent months). Because these are the bulletins as issued, a back-test sees exactly what a forecaster saw at the time. The NWS API serves only the current forecast, so `predict` logs a copy on each run to build that archive going forward.

**Point forecast from one run.** The bulletin's "max" covers the daytime period only. In the cold season the calendar-day high is sometimes set shortly after midnight ahead of a cold front, which the daytime max misses. The point forecast is therefore `max(daytime max, warmest 3-hourly temperature inside the climate day)`. On cold-season days at 24 h lead this lowers the error standard deviation from 2.66 F to 2.28 F and the bias from +1.19 F to +0.86 F.

**Lead time** is measured from run time to 00Z after the target day (7 PM EST). The NBM moved its run times from 01/07/13/19Z to 00/06/12/18Z in May 2026, so leads are matched within one hour.

**Other guidance.** Each NBM run is paired with the newest GFS MOS run for the same day that was already public (at least 6 hours old) and the newest LAMP run (at least 1 hour old). LAMP gives hourly temperatures for 38 hours and no daily maximum, so its high is the warmest hour inside the climate day; hours of that day that had already passed when LAMP ran are filled with the thermometer readings, and a run counts only if forecast and measured hours together cover at least 20 hours of the day. The model uses the differences `GFS - NBM` and `LAMP - NBM`.

**Hourly observations.** The IEM ASOS archive holds the hourly reports of the Central Park sensor that the climate report is built from. Routine reports are whole degrees Fahrenheit. Special reports are whole degrees Celsius, so for the question "the high is at least this" they count as the lowest Fahrenheit value that rounds to them. With that rule the official high is below the hourly lower bound on 4 of 1,886 days.

**What had been measured when the forecast was made.** A model run is never used sooner than 2 hours after its nominal time, so its observation covariates may use readings up to 1 h 45 min after run time and nothing later. A test deletes every reading after that moment and checks that no covariate changes, and the same check was run on the real archive (24 date and time combinations, no difference).

## 3. The error model
For a given lead time,

```
observed - forecast = bias + sum_k c_k * x_k + sigma * Z
log sigma           = g0 + g1 * (NBM spread - 2)
```

The covariates `x_k`, all in degrees F and all known when the forecast is issued:

| Covariate | Definition | Typical sign of `c` |
| --- | --- | --- |
| GFS MOS | GFS MOS high minus NBM high | positive: move toward GFS |
| LAMP | LAMP high minus NBM high | positive: move toward LAMP |
| Trend | this NBM run minus the run 12 hours earlier | negative: revisions partly overshoot |
| Nowcast error | thermometer now minus what the run 12 hours earlier forecast for now | positive: a forecast running cold now stays cold |
| Recent high error | latest known daily high minus the forecast for that day made one day earlier | positive: errors persist from day to day |
| Warming | forecast high minus the latest known daily high | small |

"Latest known daily high" is today's from 2 PM local standard time onward and yesterday's before that. A covariate that is missing counts as 0, which leaves the forecast uncorrected.

What the cold-season data show (Nov-Feb, 630 days, 24 h lead):

| Finding | Evidence | Consequence |
| --- | --- | --- |
| NBM runs cold | mean error +0.86 F | fit `bias` instead of trusting the raw number |
| Fixed sigma = 3 F is too wide | error SD is 2.28 F | fit `sigma` |
| Uncertainty varies by day | error SD 1.8 F when NBM spread is 1 F, 2.0 at 2 F, 3.4 at 3 F, 5.3 at 4 F | let `sigma` depend on spread |
| Errors are not exactly Normal | excess kurtosis 1.4; Shapiro-Wilk p < 1e-9; errors of 6 F or more happen 2.7% of the time against 1.6% for a Normal | use the empirical distribution of standardised errors |
| Same-day forecasts are skewed | skewness 1.9 at 12 h lead | another reason for the empirical family |
| GFS adds information | out-of-sample RMSE 2.24 to 2.15 F when blended | fit a GFS coefficient |
| LAMP adds more | out-of-sample MAE 1.68 to 1.62 F at 24 h, 1.71 to 1.47 F at 12 h | fit a LAMP coefficient |
| Observations help most close to the event | MAE 1.47 to 1.26 F at 12 h once they are added | use them, and rule out what the thermometer has already beaten |

Fitting details:
- The basic model fits bias, GFS weight and spread-dependent scale jointly. The expanded model has two stages. The `c_k` come from a weighted ridge regression of the error on the covariates (each scaled to unit variance, penalty 0.3, intercept not penalised). `bias`, `g0`, `g1` and the tail parameter are then fitted by maximum likelihood on what is left, with an interval-censored likelihood because both forecast and observation are integers: the probability of observing `y` is the mass on `[y - 0.5, y + 0.5)`.
- Training set for a target: same lead, day of year within 45 days, last 5 years, and only days whose observed high had been published when the forecast was issued. The product ID supplies the CLI publication timestamp when available. For older caches without it, the training filter allows a full climate day for publication. About 450 days per fit in the original study.
- `Z` families: `normal`, `student_t`, `empirical` (Gaussian-kernel smoothed residuals, rescaled so smoothing does not inflate the variance).
- **Observed floor.** If part of the target day has already passed, outcomes below the high measured so far get probability 0 and the rest is rescaled.
- On same-day betting decisions, both models condition on a Central Park floor using readings at least 15 minutes old. Bins wholly below that floor are removed from the blended betting distribution as well. Historical same-day decisions require an hourly archive. The default `lamp_obs` needs the expanded data set (LAMP archive and hourly readings, `python -m src.build_dataset --expanded`) for every decision; the `empirical_gfs` baseline needs only NBM and GFS day-ahead.
- **Live inputs are checked, not assumed.** A live request returns only the newest run of each guidance model, so the LAMP run, the previous NBM run and the readings that describe the NBM run in use come from the local history. A live `lamp_obs` decision is refused when that history is older than the NBM run it uses or when the hourly readings cannot be refreshed, because the missing covariates would otherwise count as zero and the result would be close to `empirical_gfs` under the `lamp_obs` name. The routine never switches model by itself.

How the specification was chosen: NAM MOS was also tried and added nothing (its archive also ends in November 2026). The covariates were selected by looking at walk-forward scores over the whole sample, hold-out included, so the improvement reported below is somewhat optimistic about the future.

The output is a `HighDistribution`: one probability per integer temperature. Bin probabilities are sums over it, and `bin_probabilities` refuses bins that overlap or leave a gap, so the six numbers always sum to 1.

## 4. Validation against outcomes
Rolling origin: for each target day the model is re-fitted on earlier days only, then scored against the CLI high. 390 cold-season days, 2023-11-01 to 2026-11-30. Bins are the real Kalshi strikes of that day (364 days) and a Kalshi-style layout centred on the raw NBM forecast for the 26 days whose archived event is incomplete.

| Lead | Model | MAE (F) | RPS | Log score | Bin Brier | Top bin hit |
| --- | --- | --- | --- | --- | --- | --- |
| 36 h | climatology | 6.95 | 4.87 | 3.57 | 0.204 | 6% |
| 36 h | naive sigma = 3 | 2.20 | 1.57 | 2.47 | 0.133 | 28% |
| 36 h | normal + spread | 1.89 | 1.33 | 2.26 | 0.124 | 34% |
| 36 h | empirical_gfs | 1.84 | 1.30 | 2.24 | 0.123 | 35% |
| 36 h | lamp | 1.79 | 1.26 | 2.22 | 0.122 | 35% |
| 36 h | **lamp_obs** | **1.68** | **1.18** | **2.16** | **0.118** | **36%** |
| 24 h | climatology | 6.96 | 4.88 | 3.57 | 0.204 | 7% |
| 24 h | naive sigma = 3 | 2.00 | 1.47 | 2.42 | 0.131 | 32% |
| 24 h | normal + spread | 1.72 | 1.20 | 2.15 | 0.119 | 39% |
| 24 h | empirical_gfs | 1.68 | 1.17 | 2.15 | 0.119 | 39% |
| 24 h | lamp | 1.62 | 1.13 | **2.10** | **0.117** | **41%** |
| 24 h | **lamp_obs** | **1.61** | **1.12** | 2.11 | **0.117** | 40% |
| 12 h | climatology | 6.95 | 4.87 | 3.57 | 0.203 | 6% |
| 12 h | naive sigma = 3 | 2.63 | 1.86 | 2.65 | 0.142 | 22% |
| 12 h | normal + spread | 1.88 | 1.39 | 2.38 | 0.127 | 34% |
| 12 h | empirical_gfs | 1.71 | 1.22 | 2.21 | 0.120 | 41% |
| 12 h | lamp | 1.47 | 1.03 | 2.03 | 0.111 | 45% |
| 12 h | **lamp_obs** | **1.26** | **0.88** | **1.88** | **0.100** | **54%** |

`lamp` is `empirical_gfs` plus the LAMP covariate; `lamp_obs` adds the observation covariates and the observed floor. RPS is the ranked probability score (discrete CRPS, in F). Bin Brier is the mean squared error of the six bin probabilities. All are "lower is better"; a forecaster who always says 1/6 scores a Bin Brier of 0.139. The 30 h and 18 h leads are in `reports/RESULTS.md`.

Reading the table:
- The fitted model beats the fixed-sigma placeholder on every score at every lead.
- At day-ahead leads the error families are within noise of each other once sigma depends on spread. The choice of family matters at 12 h, where errors are skewed.
- LAMP helps at every lead. The observations add little at 24 h and a lot at 36 h, 18 h and 12 h, where a recent reading or a verified high is fresh.

**Calibration** of `lamp_obs`, all leads and bins pooled:

| Forecast probability | Cases | Mean forecast | Observed frequency |
| --- | --- | --- | --- |
| 0 to 0.1 | 5,578 | 0.028 | 0.027 |
| 0.1 to 0.2 | 1,786 | 0.148 | 0.146 |
| 0.2 to 0.3 | 1,514 | 0.250 | 0.242 |
| 0.3 to 0.4 | 1,623 | 0.349 | 0.383 |
| 0.4 to 0.5 | 843 | 0.442 | 0.454 |
| 0.5 to 0.6 | 186 | 0.532 | 0.419 |
| 0.6 to 0.9 | 105 | 0.74 | 0.55 |
| above 0.9 | 32 | 0.98 | 1.00 |

Below 0.5, where 97% of the cases are, forecasts and frequencies agree within about 4 points. Between 0.5 and 0.9 the model is overconfident: when it says 53% the bin happens 42% of the time, and its calls between 60% and 90% come true about half the time. Day-ahead, these are mostly open-ended tail bins on days when a front arrives earlier than the guidance says. On the event day they also come from the observed floor: the official high is read from continuous data and often ends a degree above the warmest hourly report, so piling the probability on the floor value is too sharp. Any probability between one half and 0.9 from this model must be shrunk before it is used.

## 5. Validation against the market
The model being skilful against outcomes says nothing about whether it beats Kalshi. `src.kalshi_history` and `src.market_backtest` test that directly.

**Prices.** Kalshi publishes hourly candlesticks with the closing bid and ask of every market, back to 2021. For each of the 360 cold-season events from 2023-11-01 to 2026-11-30 we take the bid/ask standing at five decision times: 11:00, 16:00 and 22:00 EST on the day before the target day (D-1), and 04:00 and 10:00 EST on the target day (D). Markets open at 10:00 EST on D-1. A quote is the close of the last candle that ended at or before the decision time, never a later one.

**Model at the same moment.** At each decision time the model uses the newest NBM run whose nominal time is at least 2 hours earlier (bulletins are public well within that), re-fitted on days verified before that run. The observed floor uses the thermometer readings up to 15 minutes before the decision time.

**Market probability.** Bid/ask midpoint of each bin, rescaled so the six sum to 1.

**Tightly quoted events.** In 2023-24 these markets were thin: the median spread at 16:00 D-1 was 9 cents and the mean 25 cents, against 4, 1 and 1 cents in the three seasons after. A midpoint of a 50-cent spread is not an opinion, so the fair comparison uses only events in which every bin had a spread of at most 10 cents. Both views are reported.

Brier score per contract bin, tightly quoted events (lower is better):

| Decision time (EST) | Events | Climatology | Raw NBM, sigma = 3 | Earlier model | Model | Market | Blend |
| --- | --- | --- | --- | --- | --- | --- | --- |
| D-1 11:00 | 192 | 0.208 | 0.135 | 0.124 | 0.118 | **0.112** | **0.112** |
| D-1 16:00 | 186 | 0.207 | 0.136 | 0.124 | 0.120 | **0.113** | **0.113** |
| D-1 22:00 | 181 | 0.207 | 0.135 | 0.121 | 0.116 | **0.110** | **0.110** |
| D 04:00 | 147 | 0.210 | 0.135 | 0.109 | 0.104 | **0.093** | 0.094 |
| D 10:00 | 199 | 0.205 | 0.145 | 0.107 | 0.094 | **0.085** | **0.085** |

"Earlier model" is `empirical_gfs` (NBM and GFS); "Model" is `lamp_obs`. On the event day both are floored at the high already observed. A book counts only when all six bins have a quote at most one hour old, which is why there are fewer events than days. All events, including the thin early ones: model 0.120, market 0.116, blend 0.115 at D-1 16:00.

What this says, plainly:
- **The market is still better than the model at every decision time.** At D-1 16:00 the paired difference in Brier (model minus market) is +0.0077, 95% bootstrap interval +0.0023 to +0.0130 over 186 events; the market has the lower Brier on 60% of days. In the most liquid full season, 2025-26, the gap is +0.0078 (+0.0024 to +0.0134).
- **The new covariates close part of the gap**: 46% of it at D-1 11:00, 29% at D-1 16:00, 46% at D-1 22:00, 31% at D 04:00 and 59% at D 10:00. `lamp_obs` has the lower Brier at every decision time, and the interval excludes zero at each: at D-1 16:00 the improvement over `empirical_gfs` is -0.0031 (-0.0057 to -0.0005) on tightly quoted events and -0.0038 (-0.0069 to -0.0009) in the hold-out period; almost all of it comes from LAMP. On the event day the earlier model now has the observed floor too, so what remains (-0.0127 at D 10:00) comes from LAMP and the nowcast error.
- **Blending is within noise of the market.** The blend is a linear pool whose market weight is re-estimated for every day from earlier tightly quoted events only. That weight now ends at 0.70 to 0.85 (it was 0.85 to 1.0 with the earlier model), so the model carries some information the price does not, but the blend's score is not distinguishable from the market's (D-1 16:00: +0.0007, interval -0.0010 to +0.0023; D 10:00: -0.0002, interval -0.0021 to +0.0015).
- The model only looks competitive in the first season, when quotes were wide and few people traded.

**Where the gap is.** Before the covariates were added, the earlier model was taken apart at D-1 16:00 (this diagnosis used the original PR #2 sample of 225 events and was not re-run). The market-implied mean was closer to the outcome than the model's (mean absolute error 1.47 F against 1.73 F). Giving the model the market's centre while keeping its own width reproduced the market's Brier score; changing the width did nothing. The 27 days (12%) on which the two centres differed by more than 1.5 F carried 42% of the gap, and on 23 of them the model was too warm, mostly ahead of a front. So the difference is information about the centre on a minority of days, not the shape of the distribution, which is why the new covariates all act on the centre.

So the edge hypothesis "public guidance plus a fitted error model is sharper than Kalshi's price" is not supported by the data. The market also prices in higher-resolution guidance (HRRR, ECMWF) and forecaster judgement that this model does not read.

## 6. From probabilities to bets
`src.betting` holds the rule; `src.daily_bet` applies it to the live market; `src.market_backtest` replays it on history.

- **Probability used for betting.** `q = (1 - w) * model + w * market`, with `w` the market weight. Given section 5, `w` should be high: the default assumption is that the market is right.
- **Price.** YES is bought at the ask; NO costs `1 - yes bid`. The spread is always paid. Kalshi's taker fee (`0.07 * p * (1 - p)` per contract) is not part of the course game and is applied as a stress test only.
- **Edge and expected profit.** `edge = q - p`. For a stake `s`, expected profit is `s * q / p - s` (the course formula).
- **Stake.** Fractional Kelly: full Kelly for a binary contract is `f* = (q - p) / (1 - p)` of the bankroll; the stake is `kelly_fraction * f* * 1000`, rounded down to whole dollars and capped at 200. A fraction well below 1 is used because the back-test shows that realised profit runs far below what the stated edges promise.
- **Selection.** Both sides of all six bins are candidates. A candidate must have a two-sided quote, a spread and price inside the configured limits, an edge of at least `min_edge` and a win probability of at least `min_win_prob`. Among those, the one with the highest expected log growth is taken. If none passes, the answer is "no bet" and the cash stays.
- **Five bets.** The historical game simulator assumes a missing bet is scored as a 50% forecast with no stake. When the events left equal the bets left, a bet is forced: among tradeable candidates within `forced_edge_tolerance` of the best edge, the side most likely to win, at the minimum stake.
- **Timing.** Bets are placed the day before the target day. Same-day bets require an observed floor. The confirmed course dates and submission workflow are in the README.

All parameters live in `Strategy`. The repository ships neutral example values (`strategy.example.json`); the values the team trades with are in a git-ignored `strategy.local.json`, and the back-test results for them are written to the git-ignored `reports/` folder.

**How the rule is evaluated.** `market_backtest` places at most one bet per past event and settles it at the real outcome, reports hit rate against stated win probability, return on stake with a bootstrap interval, the Brier score of the bets, a sensitivity grid over the main parameters, and a replay of the five-bet game on every historical two-week window. Results are split at 2025-11-01: parameters are meant to be chosen on earlier events and checked on later ones. The parameters proposed for the team were written after seeing the whole table, so the later period is not a clean hold-out and is not presented as one.

## 7. Limitations
- **No demonstrated edge over the market.** Section 5: the market scores better than the model, and a blend is not distinguishable from the market. A back-test profit of the betting rule, where one appears, is not statistically distinguishable from zero.
- **Overconfident above one half.** Section 4: probabilities between 0.5 and 0.9 come true less often than stated, day-ahead in the open-ended tail bins and on the event day at the observed floor.
- **Hourly readings, not the official running maximum.** The observed floor is built from hourly reports. The official high comes from continuous data and can be a degree or two higher, and special reports are in whole degrees Celsius. On the event day the market sees the same sensor at higher frequency. Probabilities are most trustworthy the day before.
- **Guidance not used.** The model reads the NBM bulletin, GFS MOS and LAMP. It does not use ECMWF or HRRR guidance or the NWS forecaster's own forecast, all of which the market can price in. NAM MOS was tested and dropped.
- **Covariates chosen on the full sample.** Each coefficient is fitted on earlier days only, but which covariates to include was decided after looking at scores for the whole period.
- **Days whose high falls at midnight.** The NBM bulletin's daily maximum can describe a different period from the midnight-to-midnight climate day the contract settles on. When a front makes the temperature fall all day, or rise through the following night, the bulletin maximum sits several degrees above every temperature the same bulletin forecasts inside the climate day, and the fitted correction, which is an average over ordinary days, leaves the model too warm. On the 7 to 9 past cold-season days per lead (of about 395) where the bulletin maximum was at least 3 F above its own in-day temperatures, the outcome ran 1 to 3 F colder relative to the forecast than on other days. GFS MOS and LAMP pull the centre only part of the way back. The sample is too small to model, so nothing corrects for it; a large disagreement between NBM and both GFS and LAMP in the bet rationale is the visible sign, and on such days the market is the better guide.
- **LAMP archive.** Before recent months the archive holds four LAMP runs a day, so in the back-test LAMP is sometimes several hours older than what was really available; live, the newest run that was public before the NBM run is used. `src.build_dataset --expanded` builds these inputs.
- **Quotes, not fills.** Back-test prices are the best bid/ask at the end of an hour. Size at that price is not checked; the course game has no size limit, a real account does.
- **Sample size.** About 450 training days per fit, 390 validation days and 186 tightly quoted market days. Differences in the third decimal are not meaningful.
- **Model upgrades.** The NBM and LAMP change over time; the 5-year window mixes versions.
- **One season validated.** The headline numbers are for Nov-Feb, the season of the betting window. Other months can be scored with `--months all`.
- **Tails.** Bust days (errors of 6 F or more, about 3% of days) drive most of the log-score loss. The empirical family widens the tails but cannot anticipate a specific bust.

## 8. Reproducibility and privacy
- `python -m src.reproduce` runs the downloads, the validation and the market back-test in order and collects every table and figure in `reports/`, with the headline numbers in `reports/RESULTS.md`. `--end YYYY-MM-DD` freezes the sample; `--offline` reuses downloaded data. Bootstrap seeds are fixed, so the same data gives the same numbers.
- Raw downloads are cached under `data/raw/`; derived tables under `data/processed/`. Both are git-ignored, as are `reports/`, `bets/` (bet log, email drafts, rehearsals) and `strategy.local.json`.
- Every table records dates, run times (UTC), lead hours, units and station IDs.
- Never commit credentials, `.env`, personal information, or private bet selections.
