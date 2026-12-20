# Understanding Forecasting the Future

**Project closeout (December 19, 2026):** The live betting phase is closed at ten executed positions. See [the closeout report](betting_closeout.md). The dashboard retains historical replay and settlement reconciliation. The recommendations view still shows what the model would pick on the open market, labelled as a live demonstration: the market and forecast checks are unchanged, the course-rule check is left out, and no draft can be generated or recorded. The Final Presentation view holds the class presentation, with the bet results computed from the public ledger. The operational instructions below are retained for reproducibility. Do not add new positions or confuse the public ledger with private official course submissions.

Adam Bhatti and Eric Wei forecast the integer daily high at New York City's Central Park climate station for the Columbia ORCA E2500 prediction-market challenge. The output is a probability for each of six temperature ranges. A separate rule decides whether any contract is worth its quoted price.

## The parts of the project

| Component | What it does |
| --- | --- |
| `src/config.py` and `src/data_sources.py` | Identify the settlement station and climate day. Fetch public observations, weather bulletins, contract questions, strikes and bid/ask prices. |
| `src/build_dataset.py` | Join past forecasts to the observed high on the day they predicted. Save the training table in `data/processed/forecast_pairs.csv`. |
| `src/error_model.py` and `src/predict.py` | Learn from past forecast errors and apply that correction to an eligible NBM run. |
| `src/probability_model.py` | Represent possible integer highs and add up the probability inside each contract's exact boundaries. |
| `src/betting.py` and `src/daily_bet.py` | Price YES and NO, rank candidates, enforce the course rules, generate a draft and score a manually submitted bet. |
| `src/kalshi_history.py`, `src/validate_model.py` and `src/market_backtest.py` | Reconstruct historical quotes, score forecasts on later observations and test the betting rule on past events. |
| `dashboard.py` and `src/dashboard_data.py` | Present those calculations in Streamlit and connect the explicit draft and record actions to the existing private log. |

## Weather and market data

Central Park's KNYC daily climate report is the training outcome. The climate day runs from midnight to midnight on Eastern **standard** time, including in summer. NOAA GHCN-Daily is a longer independent cross-check. Kalshi's wording and final determination govern each contract. The tracker reads the public finalization result to settle it.

The Iowa Environmental Mesonet archives issued weather guidance. NBM blends several weather models. Its NBS bulletin gives a forecast high and an ensemble spread, a measure of disagreement. GFS MOS is a statistical forecast based on the Global Forecast System and past station behavior. LAMP is shorter-range guidance that updates more frequently. NYC ASOS reports are individual Central Park thermometer readings. A reading of 43°F says the day's high has reached at least that temperature. It does not establish the final high.

Kalshi's public market API supplies the six contracts for one event. Each has its own ticker, question, resolution terms and prices. The dashboard links to the event page (Kalshi has no page for a single bracket) and to the individual market's public API record. Historical replays use hourly candles that ended at or before the chosen decision time. Historical prices describe an opportunity at that time, with no guarantee of an actual fill.

## From one forecast to six probabilities

1. The model selects the latest eligible NBM run known at the decision. A run must be between two and nine hours old.
2. It finds comparable past forecasts with similar lead times and seasons. It fits bias, the weight on each extra input and how uncertainty changes with NBM spread. For example, a forecast that historically runs a degree cold may warrant a higher predicted high.
3. The distribution of past corrected errors gives the model a range of possible highs, with a probability for each integer. On the target day a published observation floor rules out impossible lower temperatures. For the floor, observations must be at least 15 minutes old.
4. The model sums those integer probabilities into the actual Kalshi ranges. A 44–45°F contract includes both 44 and 45. The six non-overlapping ranges cover every temperature, so the unrounded probabilities must sum to 100%.
5. The default model, `lamp_obs`, uses the GFS MOS and LAMP disagreement with the NBM, how the NBM forecast changed since its previous run, and the hourly Central Park thermometer readings. The dashboard and the daily betting command both use it, and it needs the history built with `--expanded`. The earlier model, `empirical_gfs` (NBM and GFS only), is kept as the comparison baseline: set `BET_MODEL=empirical_gfs` in your private `.env` and restart Streamlit to select it. If an input of `lamp_obs` is missing or the local history is older than the NBM run in use, the dashboard and the command stop with an error and ask for a rebuild; they do not switch model. Use `--experimental` with the research commands to score both models side by side.

## Price, expected value and stake

The YES ask is what buying YES costs. Buying NO costs one dollar minus the YES bid. Averaging each bin's bid and ask gives its midpoint. Dividing the six midpoints by their sum gives the market-implied probability distribution. The private strategy sets how much weight to give that distribution when blending it with the model.

For an **illustrative calculation**, suppose a side costs $0.40 and our blended chance of winning is 50%. Its edge is 10 percentage points. A $20 virtual stake buys $50 of payout if it wins. Expected profit is `0.50 × $50 − $20 = $5`. The team logs the probability that the chosen side wins, including for NO. Fees, if enabled in the strategy, increase the entry cost used to screen opportunities. The course payout uses the submitted entry price.

Fractional Kelly sizes a position by its probability advantage and downside. With probability `q` and effective price `p`, full Kelly is `(q − p) / (1 − p)` of the bankroll. The strategy takes a fraction of that, rounds down and applies its cap. The dashboard ranks sides that clear the spread, price, probability, edge and stake rules by expected log growth at that stake. **NO BET** means there is no eligible official recommendation. The dashboard always disables the CLI's calendar-driven forced choice.

## Run the dashboard

From the repository root, with Python 3.11 or later:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run dashboard.py
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. Open `http://127.0.0.1:8501`. The project configuration binds the server to the local computer. For live data, the machine needs HTTPS access to `mesonet.agron.iastate.edu` and `api.elections.kalshi.com`. The dashboard uses public market data. Configure the optional draft recipient, team name and strategy locally as described in the README.

**Daily Overview.** Build or refresh the training archive with the following command. Select **Live market** and click **Load forecast**. With **Pick the open market automatically** on, the dashboard asks Kalshi which events are open for trading and loads the nearest one that also has a usable forecast: the day the command line would choose (tomorrow once its market has opened at 10:00 Eastern, otherwise today) first, then any other open event. Switch it off to choose any date yourself. The page shows the mean high, central 80% interval, latest available reading and source timestamps. A market outage can leave a usable weather forecast. A same-day forecast needs a valid observation floor.

```bash
python -m src.build_dataset --expanded --skip-ghcn --skip-kalshi
```

Run it again before each live session: the default model refuses a live forecast when these files are older than the NBM run it uses.

**Temperature Probabilities.** View the six-bin chart and download its PNG or CSV. If no current analysis exists, the page can display a complete, timestamped snapshot from `prediction_log.csv` for that target date and configured model. A saved forecast with synthetic bin boundaries is labeled explicitly and is for inspection only.

**Kalshi Market Comparison.** Two tables that must not be confused.

*Probabilities.* For each of the six brackets: model, market and blended probability of YES, and the same three for NO. YES means the day's high lands inside the bracket, NO means outside, so NO = 1 − YES.

| Source | Formula |
|---|---|
| Model | share of the fitted distribution of the daily high inside the bracket; uses no prices |
| Market | `mid_i / Σ mid`, with `mid_i = (YES bid_i + YES ask_i) / 2` over the six brackets |
| Blended | `(1 − market_weight) × model + market_weight × market`; on the event day, brackets below the high already measured are set to 0 and the rest rescaled |

Each YES column sums to 100%. The chart and the "Model − Market" column show where the forecast and Kalshi disagree.

*Prices.* What a contract costs now: **Buy YES** is the YES ask, **Buy NO** is `1 − YES bid` (Kalshi lists it as the NO ask), plus the YES bid and the spread. The midpoint appears only as the input to the market probability; nobody can trade at it. A price equals a probability only by coincidence.

Expand a bracket to see the full question and resolution terms. Kalshi has a page per event and none per bracket (a market ticker in the address lands on a different day's event), so every link opens the event page and the bracket and ticker are shown beside it.

**Betting Recommendations.** The top of the page is one of three things.

- **Recommended bet**: date, bracket, side, ticker, a button to the Kalshi event, the three YES probabilities, blended NO, the executable price, edge, expected value, stake, expected profit, the win and loss amounts, and one sentence on why this side was chosen.
- **NO BET — Market unavailable, closed, stale, or forecast unavailable**, with the exact check that failed.
- **NO BET — no side passes the strategy filters**, with the three closest candidates and the rule each one misses.

A recommendation is shown only when every check passes: six contracts of the right event, status active, inside the open and close times, prices read within five minutes, a forecast for the target date, model and market on the same event, the recommendation priced at the book's ask, and the course rules (window, five bets, one per event, bankroll). The checks are listed on the page with the facts behind them.

| Number | Formula |
|---|---|
| Win probability `q` | blended YES for a YES contract, blended NO for a NO contract |
| Executable price `p` | YES ask, or `1 − YES bid` for NO |
| Edge | `q − p` |
| Expected value per $1 | `q / p − 1` |
| Kelly stake | `floor(min(kelly_fraction × (q − p) / (1 − p) × 1000, 200))` |
| Expected profit | `stake × (q / p − 1)`; an average, not a guarantee |

**Generate manual email draft** reads the Kalshi book again and repeats the analysis on it. If the recommended contract or side changed, or nothing qualifies any more, the draft is refused; otherwise the draft and the page show the newly read price. Inspect the exact ticker, question, side, entry price, stake and probability, check the price on Kalshi, attach the screenshot and send the email yourself. The dashboard never forces a bet: when the bets still to place equal the events left it says so and points to `python -m src.daily_bet`, which applies the forced-bet rule.

**Course Submission Tracker.** Use a single shared private log for the team. Only after sending, enter the actual send time, upload the same PNG or JPEG screenshot, check the confirmation and press **Record submitted bet**. A valid on-time email can be logged later. The checks use the email time. Recording saves `bets/bet_log.csv` and a screenshot reference under `bets/screenshots/`. Older or CLI-only records can have a blank reference. **Check public settlement results** updates resolved contracts. Available cash includes payouts. Remaining betting capacity also accounts for the cumulative stake allowance and unused bet slots. Only settlements confirmed within the deadline count in course summary statistics.

The team must submit five bets on distinct events, with a $1,000 virtual bankroll and at most $200 per event. Submission opened December 2, 2026 ET. The latest permitted settlement is December 21 at 11:59 PM ET. The final email deadline is December 22 at 8:30 AM ET, and the market must still be open at submission. The default `bets/`, including drafts, screenshots and practice files, is ignored by Git. Keep a custom `BETS_DIR` outside the checkout or explicitly ignored.

**Model Performance.** Build the expanded history, download the actual historical contract bins and run the rolling validation:

```bash
python -m src.build_dataset --expanded
python -m src.kalshi_history
python -m src.validate_model --experimental
```

Select a lead time. MAE is the average absolute difference between the predicted and observed high in °F. Bin Brier averages the squared probability errors over six contracts. The tracker uses a separate binary Brier score for each submitted side, `(submitted probability − outcome)²`, where the outcome is 1 for a win and 0 for a loss. RPS measures cumulative probability error across ordered temperatures, so it accounts for distance. Lower is better for all three validation scores.

The calibration chart groups forecasts with similar probabilities. If bins forecast near 30% occurred 30% of the time, the group sits on the diagonal. The dashboard reads generated validation cases, checks their observed high against the local CLI table, and filters to actual Kalshi bins. Comparisons between models use matching target dates and leads. Older validation files can supply metrics. Regenerate them for per-bin calibration. Report downloads include the sample dates and source.

For a **historical replay**, select that data source, choose a target date covered by both the weather and Kalshi archives, and click **Load forecast**. Replays are read-only. Synthetic test fixtures live in temporary test directories and never seed the official tracker.

The station locator uses NYC Department of City Planning geography. The marker uses the Central Park station coordinates from the project configuration. [Map data source](https://github.com/dwillis/nyc-maps)
