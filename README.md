# Probabilistic Weather Forecasting

An applied forecasting project combining historical weather observations, operational forecasts, probabilistic modeling, and prediction-market price analysis.

**Initial research case:** New York City daily maximum temperature.

> **Status:** Data pipeline, fitted probability model (three guidance sources plus thermometer readings), rolling-origin validation, comparison against historical Kalshi prices, betting rule with back-test, and a daily routine that drafts (never sends) the bet email are implemented. One command reproduces every number: `python -m src.reproduce`.

## Research questions
1. How accurately can historical observations and National Weather Service (NWS) forecasts estimate NYC daily highs?
2. How can forecast uncertainty be translated into probabilities for exact-temperature and range outcomes?
3. How do model probabilities compare with market-implied probabilities after contract rules, quote timing, and costs are considered?
4. Are forecasts calibrated out of sample?

## Structure
```
data/{raw,processed}/       # Local data; excluded from Git
notebooks/                  # Exploratory analysis
src/
  config.py                 # Station, timezone, model and market settings
  data_sources.py           # NWS CLI, GHCN-Daily, IEM MOS and hourly-observation archives, NWS API, Kalshi public API
  build_dataset.py          # Download everything; build the forecast/observation table and its covariates
  probability_model.py      # HighDistribution (pmf over integer highs) and contract-bin probabilities
  error_model.py            # Fitted forecast-error model (bias, covariates, spread-dependent sigma, 3 families)
  climatology.py            # Day-of-year baseline
  evaluation.py             # Brier, ranked probability score, log score, calibration
  validate_model.py         # Rolling-origin validation against baselines
  predict.py                # Today's probabilities for the open Kalshi events
  kalshi_history.py         # Historical Kalshi quotes (hourly bid/ask) at fixed decision times
  betting.py                # Edge, expected profit, fractional Kelly, bet selection, Strategy settings
  market_backtest.py        # Model vs market scores; betting rule and five-bet game on past events
  daily_bet.py              # Daily routine: best bet or "no bet", email draft, bet log, rehearsal mode
  reproduce.py              # One command: download, validate, back-test, collect report tables and figures
  market_analysis.py        # Small edge helper (legacy)
  run_pipeline.py           # build_dataset + predict in one command
tests/                      # Unit tests (no network needed)
docs/methodology.md         # Assumptions, model, validation and betting rule
strategy.example.json       # Template for the private strategy.local.json
```

## Quick start
Python 3.11 or newer.

```bash
git clone https://github.com/adambhatti05/probabilistic-weather-forecasting.git
cd probabilistic-weather-forecasting
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env               # Windows: Copy-Item .env.example .env
pytest                             # 86 tests, about 5 seconds, offline
```

### Reproduce every number and figure

```bash
python -m src.reproduce                    # everything below, in order; writes reports/RESULTS.md
python -m src.reproduce --offline          # reuse downloaded data, no network
python -m src.reproduce --end 2026-11-30   # freeze the sample at a date
```

A first run takes about an hour, nearly all of it rate-limited downloads (cached afterwards). The steps can also be run one at a time:

```bash
python -m src.build_dataset     # observations, forecast archives, live Kalshi markets (~25 min first time)
python -m src.kalshi_history    # hourly Kalshi quotes of past events (~45 min first time)
python -m src.validate_model    # model vs outcomes (~10 min)
python -m src.market_backtest   # model vs market, betting rule, five-bet game (~4 min)
python -m src.predict           # probabilities for today's and tomorrow's Kalshi bins
```

`build_dataset` caches every finished month under `data/raw/`, so re-running it only fetches what is new. Run it once a day before `predict` or `daily_bet`, because yesterday's verified high becomes training data.

If your `.env` predates the LAMP addition, set `MOS_MODELS=NBS,GFS,LAV` and `ASOS_STATION=NYC` (see `.env.example`) and run `build_dataset` once; `predict` stops with a clear message if the forecast table is in the old format.

### Daily betting routine

```bash
cp strategy.example.json strategy.local.json   # once; edit privately, never commit
python -m src.build_dataset --skip-ghcn         # refresh data
python -m src.daily_bet                         # best bet for tomorrow's event, or "no bet"
#   take the screenshot, check the draft in bets/, send the email yourself
python -m src.daily_bet --record --sent-at "2026-12-08 16:05"
python -m src.daily_bet --settle                # later: outcomes, profit, Brier
```

`daily_bet` fetches the newest model runs and the last days of hourly readings itself, then prints the six bins (model, market, blend, bid/ask), the candidate bets and one recommendation. It writes an email draft with the items the course asks for (screenshot reminder, contract link, exact resolution question, side, entry price, amount, win probability). It never sends anything. It refuses bets outside the course window, a second bet on the same event and a sixth bet, and it forces a bet when the remaining events equal the remaining bets.

Practice first: `python -m src.daily_bet --rehearsal` runs the same routine on the live market at any date and keeps its files in `bets/rehearsal/`.

Set a descriptive `NWS_USER_AGENT` in your local `.env` with a contact email before calling the NWS API. `BET_EMAIL_TO` and `TEAM_NAME` fill the draft's header.

## Data sources
| What | Source | Role |
| --- | --- | --- |
| Observed daily high | NWS Daily Climate Report (CLI) for Central Park, `KNYC`, via the Iowa Environmental Mesonet (IEM) | **Truth.** Kalshi's contract names "New York City (CLINYC)". Over the 68 events settled between 2026-09-24 and 2026-11-30 the settled value equalled the CLI high every time (`data/processed/settlement_check.csv`). |
| Long observation record | NOAA GHCN-Daily `USW00094728` | Cross-check only. Agrees with CLI on 99.6% of days since 2002. |
| Historical forecasts | National Blend of Models text bulletin (NBS), GFS MOS and LAMP (`LAV`, hourly temperatures) for `KNYC`, IEM archive, every archived run since Oct 2021 | Forecasts exactly as issued, so back-tests have no look-ahead. |
| Hourly thermometer readings | IEM ASOS archive, station `NYC` (the same Central Park sensor) | What had been measured by the time of a forecast: recent forecast errors and the high so far on the target day. |
| Live official forecast | NWS API point forecast | Logged on every `predict` run; shown for comparison. |
| Contract bins and prices | Kalshi public market-data API, series `KXHIGHNY` | The six bins of each event, bid/ask, settlement values. |
| Historical prices | Kalshi hourly candlesticks (live and `/historical` endpoints), back to 2021 | The bid/ask that was on screen at each decision time, for the model-versus-market back-test. |

Kalshi currently lists The Weather Company (weather.com/kalshi) as the publisher of the settlement value for the CLINYC site. Re-read the rules of the specific event before relying on any number here.

## Modeling approach
For one model run, the point forecast of the calendar-day high is the larger of the bulletin's daytime maximum and the warmest 3-hourly temperature inside the midnight-to-midnight climate day. The error model then says how wrong that number tends to be:

```
observed - forecast = bias + sum_k c_k * x_k + sigma(spread) * Z
```

* The covariates `x_k` are what else was known when the forecast was issued: how far GFS MOS and LAMP sit from the NBM, how the NBM changed since its previous run, how far the previous run is from the thermometer right now, and how yesterday's forecast verified.
* The `c_k` come from a ridge regression; `bias` and `sigma` are then fitted by maximum likelihood. Everything is fitted separately for each lead time, on past days from the same season (within 45 days of the target's day of year, last 5 years), using only days already verified when the forecast was issued.
* `sigma` grows with the NBM ensemble spread, so the distribution is wider on days the models disagree.
* `Z` is taken from the kernel-smoothed empirical distribution of past standardised errors (Normal and Student-t are available for comparison).
* On the target day itself, temperatures below the high already measured are ruled out.
* The result is a probability for every integer temperature, which is summed into the six contract bins. The six probabilities always sum to 1.

Validation on 390 cold-season days (Nov-Feb, 2023-11-01 to 2026-11-30), scored on the real Kalshi bins. Lead is measured to 7 PM EST on the target day, so 24 h is the evening before and 12 h is the morning of the day:

| Model | MAE at 24 h (F) | Bin Brier at 24 h | MAE at 12 h (F) | Bin Brier at 12 h |
| --- | --- | --- | --- | --- |
| Climatology (no forecast) | 6.96 | 0.204 | 6.95 | 0.203 |
| Raw NBM, Normal, sigma = 3 F (old placeholder) | 2.00 | 0.131 | 2.63 | 0.142 |
| Fitted model, NBM and GFS only (`empirical_gfs`) | 1.68 | 0.119 | 1.71 | 0.120 |
| Fitted model with LAMP and observations (`lamp_obs`, default) | **1.61** | **0.117** | **1.26** | **0.100** |

Lower is better in every column.

## Model versus market
The same days scored against the Kalshi bid/ask that was on screen at fixed decision times (events where every bin had a spread of at most 10 cents; Brier per bin):

| Decision time (EST) | Events | Earlier model | Model | Market | Blend |
| --- | --- | --- | --- | --- | --- |
| Day before, 11:00 | 194 | 0.123 | 0.118 | **0.112** | 0.113 |
| Day before, 16:00 | 225 | 0.123 | 0.121 | **0.115** | 0.115 |
| Day before, 22:00 | 223 | 0.119 | 0.115 | **0.108** | 0.108 |
| Event day, 04:00 | 168 | 0.117 | 0.101 | **0.090** | 0.090 |
| Event day, 10:00 | 233 | 0.121 | 0.096 | 0.087 | **0.086** |

"Earlier model" is `empirical_gfs`. Adding LAMP and the thermometer readings closes between a fifth (16:00 the day before) and three quarters (event-day morning) of the gap to the market, but **the market is still better than the model at every decision time** (at 16:00 the day before: difference +0.007, 95% interval +0.002 to +0.012), and a blend of the two is within noise of the market at every time. The betting rule therefore leans on the market price and bets small. See [docs/methodology.md](docs/methodology.md) for all leads, calibration, the betting rule and known limitations.

## Integrity and reproducibility
- Preserve retrieval timestamps, units, timezones, station identifiers, and contract URLs.
- Avoid look-ahead bias: historical forecasts must reflect information available at the simulated prediction time.
- Compare chronological out-of-sample forecasts; report calibration and proper scoring rules.
- Account for bid/ask spread, liquidity, fees, and slippage in market analysis.
- Never commit credentials, `.env`, personal information, or private bet decisions. This public repository contains code and general methodology only.
- This project does not place trades, connect to funded accounts or send email. `daily_bet` writes a draft; a person sends it.

## Contributors
- Adam Bhatti
- Ziran Wei (zw3186nb)
