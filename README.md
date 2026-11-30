# Probabilistic Weather Forecasting

An applied forecasting project combining historical weather observations, operational forecasts, probabilistic modeling, and prediction-market price analysis.

**Initial research case:** New York City daily maximum temperature.

> **Status:** Research scaffold. Settlement-station verification, data validation, backtesting, and market evaluation are in progress. No performance claims are made.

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
  config.py                 # Location, timezone, station configuration
  data_sources.py           # NOAA GHCN-Daily and NWS API clients
  probability_model.py      # Probability distributions over integer highs
  market_analysis.py        # Model vs. market comparison
  evaluation.py             # Brier score and calibration
  run_pipeline.py           # Initial data download
tests/                      # Unit tests
docs/methodology.md          # Assumptions and validation plan
```

## Quick start
Python 3.11 or 3.12 is recommended.

```bash
git clone https://github.com/adambhatti05/probabilistic-weather-forecasting.git
cd probabilistic-weather-forecasting
python -m venv .venv
```

Activate the environment:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install and run:

```bash
pip install -r requirements.txt
cp .env.example .env  # Windows: Copy-Item .env.example .env
python -m src.run_pipeline
pytest
jupyter lab
```

Set a descriptive `NWS_USER_AGENT` in your local `.env` with a contact email before calling the NWS API.

## Data sources
- **NOAA GHCN-Daily:** historical daily maximum temperature (TMAX).
- **National Weather Service API:** operational hourly forecasts aggregated to local calendar-day highs.

The configured station `USW00094728` is a **candidate Central Park station for exploration only**. Verify the exact station and observation source in the relevant market's settlement rules before treating it as the contract target. Nearby stations are not interchangeable.

## Modeling approach
The initial baseline represents uncertainty around a point forecast with a Normal distribution and converts it into probabilities for rounded integer daily highs and inclusive ranges. The default standard deviation is a placeholder, not a fitted result. Estimate forecast-error distributions from historical forecast/observation pairs and validate with rolling-origin backtests before relying on probabilities.

See [docs/methodology.md](docs/methodology.md) for assumptions and safeguards.

## Integrity and reproducibility
- Preserve retrieval timestamps, units, timezones, station identifiers, and contract URLs.
- Avoid look-ahead bias: historical forecasts must reflect information available at the simulated prediction time.
- Compare chronological out-of-sample forecasts; report calibration and proper scoring rules.
- Account for bid/ask spread, liquidity, fees, and slippage in market analysis.
- Never commit credentials, `.env`, personal information, or private bet decisions. This public repository contains code and general methodology only.
- This project does not place trades or connect to funded accounts.

## Contributors
- Adam Bhatti
- Ziran (GitHub username to be added)
