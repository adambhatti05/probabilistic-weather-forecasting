# Probabilistic Weather Forecasting

An applied forecasting project combining historical weather observations, operational forecasts, probabilistic modeling, and prediction-market price analysis.

**Initial research case:** New York City daily maximum temperature.

> **Status:** Data pipeline, fitted probability model and rolling-origin validation are implemented. Market-price comparison and bet sizing are not part of this code yet.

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
  market_analysis.py        # Model vs. market comparison
  run_pipeline.py           # build_dataset + predict in one command
tests/                      # Unit tests (no network needed)
docs/methodology.md         # Assumptions, model and validation results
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
pytest                             # 43 tests, about 2 seconds, offline
```

Then, in order:

```bash
python -m src.build_dataset    # ~10 min the first time (rate-limited archive), ~30 s afterwards
python -m src.validate_model   # ~6 min; prints the score table, writes data/processed/validation_*.{csv,png}
python -m src.predict          # probabilities for today's and tomorrow's Kalshi bins
```

`build_dataset` caches every finished month under `data/raw/`, so re-running it only fetches what is new. Run it once a day before `predict`, because yesterday's verified high becomes training data. `predict` appends each run to `data/processed/prediction_log.csv`, a timestamped record of what the model said before the outcome was known.

Set a descriptive `NWS_USER_AGENT` in your local `.env` with a contact email before calling the NWS API.

## Data sources
| What | Source | Role |
| --- | --- | --- |
| Observed daily high | NWS Daily Climate Report (CLI) for Central Park, `KNYC`, via the Iowa Environmental Mesonet (IEM) | **Truth.** Kalshi's contract names "New York City (CLINYC)". Over the 68 events settled between 2026-09-24 and 2026-11-30 the settled value equalled the CLI high every time (`data/processed/settlement_check.csv`). |
| Long observation record | NOAA GHCN-Daily `USW00094728` | Cross-check only. Agrees with CLI on 99.6% of days since 2002. |
| Historical forecasts | National Blend of Models text bulletin (NBS) and GFS MOS for `KNYC`, IEM archive, every run since Oct 2021 | Forecasts exactly as issued, so back-tests have no look-ahead. |
| Live official forecast | NWS API point forecast | Logged on every `predict` run; shown for comparison. |
| Contract bins and prices | Kalshi public market-data API, series `KXHIGHNY` | The six bins of each event, bid/ask, settlement values. |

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

Validation on 390 cold-season days (Nov-Feb, 2023-11-01 to 2026-11-30), forecast issued the evening before (24 h lead):

| Model | MAE (F) | Ranked probability score | Log score | Bin Brier |
| --- | --- | --- | --- | --- |
| Climatology (no forecast) | 6.96 | 4.88 | 3.57 | 0.201 |
| Raw NBM, Normal, sigma = 3 F (old placeholder) | 2.00 | 1.47 | 2.42 | 0.129 |
| Fitted model (default) | **1.68** | **1.17** | **2.15** | **0.118** |

Lower is better in every column. See [docs/methodology.md](docs/methodology.md) for all leads, the calibration check and known limitations.

## Integrity and reproducibility
- Preserve retrieval timestamps, units, timezones, station identifiers, and contract URLs.
- Avoid look-ahead bias: historical forecasts must reflect information available at the simulated prediction time.
- Compare chronological out-of-sample forecasts; report calibration and proper scoring rules.
- Account for bid/ask spread, liquidity, fees, and slippage in market analysis.
- Never commit credentials, `.env`, personal information, or private bet decisions. This public repository contains code and general methodology only.
- This project does not place trades or connect to funded accounts.

## Contributors
- Adam Bhatti
- Ziran Wei (zw3186nb)
