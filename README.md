# Probabilistic Weather Forecasting

An applied forecasting project combining historical weather observations, operational forecasts, probabilistic modeling, and prediction-market price analysis.

**Initial research case:** New York City daily maximum temperature.

> **Status:** Data pipeline, fitted probability model, rolling-origin validation, comparison against historical Kalshi prices, betting rule with back-test, and a daily routine that drafts (never sends) the bet email are implemented. One command reproduces every number: `python -m src.reproduce`.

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
  data_sources.py           # NWS CLI, GHCN-Daily, IEM MOS archive, NWS API, Kalshi public API
  build_dataset.py          # Download everything; build the forecast/observation table
  probability_model.py      # HighDistribution (pmf over integer highs) and contract-bin probabilities
  error_model.py            # Fitted forecast-error model (bias, spread-dependent sigma, 3 families)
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
pytest                             # 74 tests, about 4 seconds, offline
```

### Reproduce every number and figure

```bash
python -m src.reproduce                    # everything below, in order; writes reports/RESULTS.md
python -m src.reproduce --offline          # reuse downloaded data, no network
python -m src.reproduce --end 2026-11-30   # freeze the sample at a date
```

A first run takes about an hour, nearly all of it rate-limited downloads (cached afterwards). The steps can also be run one at a time:

```bash
python -m src.build_dataset     # observations, forecast archive, live Kalshi markets (~10 min first time)
python -m src.kalshi_history    # hourly Kalshi quotes of past events (~45 min first time)
python -m src.validate_model    # model vs outcomes (~6 min)
python -m src.market_backtest   # model vs market, betting rule, five-bet game (~2 min)
python -m src.predict           # probabilities for today's and tomorrow's Kalshi bins
```

`build_dataset` caches every finished month under `data/raw/`, so re-running it only fetches what is new. Run it once a day before `predict` or `daily_bet`, because yesterday's verified high becomes training data.

### Daily betting routine

```bash
cp strategy.example.json strategy.local.json   # once; edit privately, never commit
python -m src.build_dataset --skip-ghcn         # refresh data
python -m src.daily_bet                         # best bet for tomorrow's event, or "no bet"
#   take the screenshot, check the draft in bets/, send the email yourself
python -m src.daily_bet --record --sent-at "2026-12-08 16:05"
python -m src.daily_bet --settle                # later: outcomes, profit, Brier
```

`daily_bet` prints the six bins (model, market, blend, bid/ask), the candidate bets and one recommendation. It writes an email draft with the items the course asks for (screenshot reminder, contract link, exact resolution question, side, entry price, amount, win probability). It never sends anything. It refuses bets outside the course window, a second bet on the same event and a sixth bet, and it forces a bet when the remaining events equal the remaining bets.

Practice first: `python -m src.daily_bet --rehearsal` runs the same routine on the live market at any date and keeps its files in `bets/rehearsal/`.

Set a descriptive `NWS_USER_AGENT` in your local `.env` with a contact email before calling the NWS API. `BET_EMAIL_TO` and `TEAM_NAME` fill the draft's header.

## Data sources
| What | Source | Role |
| --- | --- | --- |
| Observed daily high | NWS Daily Climate Report (CLI) for Central Park, `KNYC`, via the Iowa Environmental Mesonet (IEM) | **Truth.** Kalshi's contract names "New York City (CLINYC)". Over the 68 events settled between 2026-09-24 and 2026-11-30 the settled value equalled the CLI high every time (`data/processed/settlement_check.csv`). |
| Long observation record | NOAA GHCN-Daily `USW00094728` | Cross-check only. Agrees with CLI on 99.6% of days since 2002. |
| Historical forecasts | National Blend of Models text bulletin (NBS) and GFS MOS for `KNYC`, IEM archive, every run since Oct 2021 | Forecasts exactly as issued, so back-tests have no look-ahead. |
| Live official forecast | NWS API point forecast | Logged on every `predict` run; shown for comparison. |
| Contract bins and prices | Kalshi public market-data API, series `KXHIGHNY` | The six bins of each event, bid/ask, settlement values. |
| Historical prices | Kalshi hourly candlesticks (live and `/historical` endpoints), back to 2021 | The bid/ask that was on screen at each decision time, for the model-versus-market back-test. |

Kalshi currently lists The Weather Company (weather.com/kalshi) as the publisher of the settlement value for the CLINYC site. Re-read the rules of the specific event before relying on any number here.

## Modeling approach
For one model run, the point forecast of the calendar-day high is the larger of the bulletin's daytime maximum and the warmest 3-hourly temperature inside the midnight-to-midnight climate day. The error model then says how wrong that number tends to be:

```
observed - forecast = bias + c * (GFS - NBM) + sigma(spread) * Z
```

* `bias`, `c` and `sigma` are fitted by maximum likelihood, separately for each lead time, on past days from the same season (within 45 days of the target's day of year, last 5 years), using only days already verified when the forecast was issued.
* `sigma` grows with the NBM ensemble spread, so the distribution is wider on days the models disagree.
* `Z` is taken from the kernel-smoothed empirical distribution of past standardised errors (Normal and Student-t are available for comparison).
* The result is a probability for every integer temperature, which is summed into the six contract bins. The six probabilities always sum to 1.

Validation on 390 cold-season days (Nov-Feb, 2023-11-01 to 2026-11-30), forecast issued the evening before (24 h lead), scored on the real Kalshi bins:

| Model | MAE (F) | Ranked probability score | Log score | Bin Brier |
| --- | --- | --- | --- | --- |
| Climatology (no forecast) | 6.96 | 4.88 | 3.57 | 0.204 |
| Raw NBM, Normal, sigma = 3 F (old placeholder) | 2.00 | 1.47 | 2.42 | 0.131 |
| Fitted model (default) | **1.68** | **1.17** | **2.15** | **0.119** |

Lower is better in every column.

## Model versus market
The same days scored against the Kalshi bid/ask that was on screen at fixed decision times (events where every bin had a spread of at most 10 cents; Brier per bin):

| Decision time (EST) | Events | Model | Market | Blend |
| --- | --- | --- | --- | --- |
| Day before, 16:00 | 225 | 0.124 | **0.115** | 0.115 |
| Day before, 22:00 | 223 | 0.119 | **0.108** | 0.109 |
| Event day, 10:00 | 233 | 0.121 | **0.087** | 0.088 |

The market is better than the model at every decision time (at 16:00 the day before: difference +0.009, 95% interval +0.004 to +0.014), and blending the two does not beat the market. The betting rule therefore leans heavily on the market price and bets small. See [docs/methodology.md](docs/methodology.md) for all leads, calibration, the betting rule and known limitations.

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
