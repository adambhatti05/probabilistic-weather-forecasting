# Probabilistic Weather Forecasting

An applied forecasting project combining historical weather observations, operational forecasts, probabilistic modeling, and prediction-market price analysis.

**Initial research case:** New York City daily maximum temperature.

> **Default model: `lamp_obs`.** The dashboard and the daily betting command price the six NYC contracts with the model that reads the NBM, GFS MOS, LAMP and the hourly Central Park readings. The earlier NBM and GFS model, `empirical_gfs`, stays in the code as the comparison baseline and can be selected with `BET_MODEL=empirical_gfs` in the private `.env` (see "Daily recommendation"). `lamp_obs` was chosen because it scored better than `empirical_gfs` on past days at every lead time and every decision time we tested. Kalshi's prices still scored better than either model, so the betting rule blends the model with the market and neither model has shown a profit. The research commands (`validate_model`, `market_backtest`, `reproduce`, `predict`) keep their `--experimental` switch: without it they score the baseline alone, with it they compare both.

## Project closeout — December 19, 2026

**Live betting phase closed.** The executed sample is frozen at ten positions. All ten have settled (three wins, seven losses); the December 19 settlement was recorded on December 20 from Kalshi's public market record. See the [betting closeout report](docs/betting_closeout.md) and [executed position ledger](bets/kalshi_positions.csv) for the reconciled results, deviations and pending checks. The course email submissions remain a separate private record and have not been verified by the public ledger. Do not generate new official proposals or add new executions for this project; historical replay, forecast evaluation and settlement reconciliation remain available. The dashboard's Betting Recommendations view still runs the live rule as a demonstration (no draft, nothing recorded), and its Final Presentation view holds the class presentation. The operational recommendation instructions below are retained for reproducibility, not as a request to continue betting.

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
pytest                             # offline tests
```

### Local Streamlit dashboard

With the virtual environment active and requirements installed, launch from the repository root:

```bash
streamlit run dashboard.py
```

Open `http://127.0.0.1:8501`. The seven sections cover the daily forecast, bin probabilities, market quotes, recommendations, the course submission tracker, the public Kalshi bet ledger and historical model performance. Click **Load forecast**: the nearest event that is open for trading on Kalshi is selected automatically (switch that off to pick any date, or use **Historical replay**). Market Comparison shows model, market and blended probabilities for YES and NO next to the prices a buyer pays; Betting Recommendations shows one recommended contract with its ticker and Kalshi link, or **NO BET** with the reason. On Windows: `py -m venv .venv`, `.venv\Scripts\Activate.ps1`, `pip install -r requirements.txt`, `python -m src.build_dataset --expanded --skip-ghcn --skip-kalshi`, `streamlit run dashboard.py`. Setup, data sources, score definitions, and the manual draft and recording steps are in the [project guide](docs/understanding_the_project.md).

### Reproduce every number and figure

```bash
python -m src.reproduce                    # baseline model (empirical_gfs) and benchmarks, writes reports/RESULTS.md
python -m src.reproduce --experimental --report-dir reports/expanded  # default model (lamp_obs) against the baseline and the market
python -m src.reproduce --offline          # reuse downloaded data, no network
python -m src.reproduce --end 2026-11-30   # freeze the sample at a date
```

A first run takes about an hour, nearly all of it rate-limited downloads (cached afterwards). The steps can also be run one at a time:

```bash
python -m src.build_dataset --expanded   # observations, forecast archives (NBM, GFS, LAMP), hourly readings, live Kalshi markets (~30 min first time)
python -m src.kalshi_history    # hourly Kalshi quotes of past events (~45 min first time)
python -m src.validate_model --experimental    # models vs outcomes (~10 min)
python -m src.market_backtest --experimental   # model vs market, betting rule, five-bet game (~4 min)
python -m src.predict --experimental           # probabilities for today's and tomorrow's Kalshi bins
```

`build_dataset` caches every finished month under `data/raw/`, so re-running it only fetches what is new. Run it before every `daily_bet` run and before loading a live forecast in the dashboard. Yesterday's verified high becomes training data, and `lamp_obs` takes the LAMP run, the previous NBM run and the thermometer readings behind today's decision from these files. If they are older than the NBM run a live decision uses, `daily_bet` and the dashboard stop with a message that asks for a rebuild instead of pricing the bet without those inputs.

### Daily recommendation and manual submission

Use one shared private log for the team. From the repository root, with the virtual environment active, run the following on a machine that can reach `mesonet.agron.iastate.edu` and `api.elections.kalshi.com`.

```bash
python -m src.build_dataset --expanded --skip-ghcn --skip-kalshi
python -m src.daily_bet --rehearsal
python -m src.daily_bet
```

The first command downloads the climate reports, the NBM, GFS and LAMP archives and the hourly Central Park readings. The daily command fetches current guidance and the book separately. Both rehearsal and official mode can return **no bet**. For an explicit event use `--date YYYY-MM-DD`. For a same-day event the command needs a Central Park observation. It can use a verified whole-degree floor supplied with `--observed-max-so-far`. A future day's distribution cannot use today's floor.

Read the six bin probabilities and the ranked YES and NO candidates. The sent probability is the blended probability **of the selected side winning**. Expected profit for a virtual stake of $s at price $p with win probability $q is `s * (q / p - 1)`. The strategy uses fractional Kelly and the course cap. Example parameters are in `strategy.example.json`. To change the market weight or thresholds, copy it to the ignored `strategy.local.json`. Set `TEAM_NAME`, `BET_EMAIL_TO` and the NWS contact in your private `.env`.

**Which model prices the bet.** The default is `lamp_obs` (NBM, GFS MOS, LAMP and the hourly Central Park readings). It needs the expanded data set, which is why the first command above has `--expanded`. `BET_MODEL=empirical_gfs` in `.env` selects the NBM and GFS baseline instead; an existing `.env` that still says `BET_MODEL=empirical_gfs` overrides the default, so check it. The dashboard sidebar and the first line of the daily command show the configured model, and both save it in each proposal and bet record. If an input of `lamp_obs` is missing (no expanded history, a history older than the NBM run in use, or hourly readings that cannot be refreshed), both stop with an error that names the missing input. Neither switches to `empirical_gfs` by itself. Restart Streamlit after changing the setting. A team should agree on one setting and keep it for all five submissions.

The official command writes a proposal and email draft under `bets/`. Check the exact ticker, contract rules and entry price against the screen. Attach the screenshot, including the quote and time. Refresh the draft if the price changed or the quote is over five minutes old. After **manually sending** it, record the actual email time, including seconds, before generating another recommendation.

```bash
python -m src.daily_bet --record --sent-at "YYYY-MM-DD HH:MM:SS"  # Eastern, or supply an ISO timestamp with offset
python -m src.daily_bet --settle
```

The course allows submissions beginning December 2, 2026 ET. The last permitted settlement is December 21 at 11:59 PM ET. The final email cutoff is December 22 at 8:30 AM ET. Each contract must still be open when the email is sent. Eligibility uses the exchange's expected expiration (or expiration if unavailable) plus its settlement timer. Finalized results with a missing or late actual settlement timestamp are flagged in the official summary. The target is five submissions across five events. The shared log caps the count at five and enforces one entry per event, at most $200 per event and $1,000 total. A calendar estimate may prioritize a tradeable candidate near the deadline. An unusable book always produces no draft.

### Rehearse without submitting

A rehearsal uses `bets/rehearsal/`. It writes a draft only when a candidate qualifies. Follow the printed `--rehearsal --record --sent-at` command to simulate submission. Use `--rehearsal --settle` to score it. A historical replay uses cached forecasts and the bid/ask candle available at the configured decision time.

```bash
python -m src.kalshi_history --start 2026-11-30 --end 2026-11-30
python -m src.daily_bet --rehearsal --replay --date 2026-11-30
```

The example date is a lookup, and a complete book or qualifying bet depends on the archive. For an offline test that exercises the HTTP parsers, recommendation, draft, recording and settlement using explicitly synthetic data, run `python -m pytest -q -s -k rehearsal_through_cli`. If HTTPS reports “Tunnel connection failed: 403 Forbidden”, the proxy did not reach the provider. Run the live commands on a network that permits both hosts. A genuine official recommendation always requires fresh market data.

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

* The baseline `empirical_gfs` fits the bias, the GFS-minus-NBM coefficient and spread-dependent uncertainty together by maximum likelihood.
* In the default `lamp_obs`, the covariates `x_k` are what else was known when the forecast was issued: how far GFS MOS and LAMP sit from the NBM, how the NBM changed since its previous run, how far the previous run is from the thermometer right now, and how yesterday's forecast verified.
* In `lamp_obs`, the `c_k` come from a ridge regression; `bias` and `sigma` are then fitted by maximum likelihood. Everything is fitted separately for each lead time, on past days from the same season (within 45 days of the target's day of year, last 5 years), using only days already verified when the forecast was issued.
* `sigma` grows with the NBM ensemble spread, so the distribution is wider on days the models disagree.
* `Z` is taken from the kernel-smoothed empirical distribution of past standardised errors (Normal and Student-t are available for comparison).
* On the target day itself, temperatures below the high already measured are ruled out.
* The result is a probability for every integer temperature, which is summed into the six contract bins. The six probabilities always sum to 1.

The tables below were re-run on 2026-12-03 with the corrected timestamp and book filters (`python -m src.reproduce --offline --experimental --end 2026-11-30`). The scores against outcomes are unchanged to the second decimal. The market comparison has fewer events than the original PR #3 tables, because a book now needs six quotes at most one hour old, and both models now respect the observed floor on the event day.

Validation on 390 cold-season days (Nov-Feb, 2023-11-01 to 2026-11-30), scored on the real Kalshi bins. Lead is measured to 7 PM EST on the target day, so 24 h is the evening before and 12 h is the morning of the day:

| Model | MAE at 24 h (F) | Bin Brier at 24 h | MAE at 12 h (F) | Bin Brier at 12 h |
| --- | --- | --- | --- | --- |
| Climatology (no forecast) | 6.96 | 0.204 | 6.95 | 0.203 |
| Raw NBM, Normal, sigma = 3 F (old placeholder) | 2.00 | 0.131 | 2.63 | 0.142 |
| Fitted model, NBM and GFS only (`empirical_gfs`, baseline) | 1.68 | 0.119 | 1.71 | 0.120 |
| Fitted model with LAMP and observations (`lamp_obs`, default) | **1.61** | **0.117** | **1.26** | **0.100** |

Lower is better in every column. `lamp_obs` has the lower MAE and Bin Brier at all five leads tested (36, 30, 24, 18 and 12 h; full table in [docs/methodology.md](docs/methodology.md)), which is why it is the default. Its calibration has a known weak spot: probabilities it puts above one half came true less often than stated.

## Model versus market
The same days scored against the Kalshi bid/ask that was on screen at fixed decision times (events where every bin had a spread of at most 10 cents; Brier per bin):

| Decision time (EST) | Events | Earlier model | Model | Market | Blend |
| --- | --- | --- | --- | --- | --- |
| Day before, 11:00 | 192 | 0.124 | 0.118 | **0.112** | **0.112** |
| Day before, 16:00 | 186 | 0.124 | 0.120 | **0.113** | **0.113** |
| Day before, 22:00 | 181 | 0.121 | 0.116 | **0.110** | **0.110** |
| Event day, 04:00 | 147 | 0.109 | 0.104 | **0.093** | 0.094 |
| Event day, 10:00 | 199 | 0.107 | 0.094 | **0.085** | **0.085** |

"Earlier model" is `empirical_gfs`, "Model" is `lamp_obs`. Adding LAMP and the thermometer readings closes between three tenths (16:00 the day before) and six tenths (event-day morning) of the gap to the market, and `lamp_obs` scores better than `empirical_gfs` at every decision time (at 16:00 the day before: -0.003, 95% interval -0.006 to -0.001). But **the market is still better than either model at every decision time** (at 16:00 the day before, `lamp_obs` minus market: +0.008, 95% interval +0.002 to +0.013), and a blend of the two is within noise of the market at every time. The betting rule therefore blends the model with the market price (`q = (1 - w) * model + w * market`, with the market weight `w` in the private strategy file) and bets small. None of this shows that the rule is profitable: the back-test profit is not statistically distinguishable from zero. See [docs/methodology.md](docs/methodology.md) for all leads, calibration, the betting rule and known limitations.

## Integrity and reproducibility
- Preserve retrieval timestamps, units, timezones, station identifiers, and contract URLs.
- Avoid look-ahead bias: historical forecasts must reflect information available at the simulated prediction time.
- Compare chronological out-of-sample forecasts; report calibration and proper scoring rules.
- Account for bid/ask spread, liquidity, fees, and slippage in market analysis.
- Never commit credentials, `.env`, personal information, or private submission emails/screenshots. The project-wide Kalshi position ledger in `bets/kalshi_positions.csv` is intentionally public and records the team’s executed project positions; the official email-submission log and generated drafts remain local.
- This project does not place trades, connect to funded accounts or send email. `daily_bet` writes a draft; a person sends it.

## Contributors
- Adam Bhatti
- Ziran Wei (zw3186nb)
