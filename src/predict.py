"""Today's model probabilities for the open Kalshi NYC daily-high events.

Run with::

    python -m src.build_dataset        # once per day, refreshes training data
    python -m src.predict              # tomorrow's and today's events
    python -m src.predict --date 2026-12-08
    python -m src.predict --date 2026-12-08 --observed-max-so-far 44

What it does
------------
1. pulls the newest NBM (NBS) and GFS MOS runs,
2. fits the forecast-error model on past days at the same lead time and
   season (verified days only, so nothing here can peek at the answer),
3. converts the forecast into a probability for each contract bin,
4. prints the bins next to the current Kalshi bid/ask and a climatology
   baseline, and appends everything to ``data/processed/prediction_log.csv``
   so there is a timestamped record of what the model said before the outcome.

This script only reports probabilities. Deciding whether and how much to bet
is a separate step.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src import data_sources as ds
from src.build_dataset import (PRIMARY_MODEL, SECONDARY_MODEL, attach_second_opinion, build_forecast_pairs,
                               load_observed, load_pairs)
from src.climatology import climatology_distribution
from src.config import (KALSHI_SERIES_TICKER, MOS_STATION, NYC_LATITUDE, NYC_LONGITUDE, NYC_TIMEZONE,
                        PROCESSED_DATA_DIR)
from src.error_model import ForecastErrorModel, select_training
from src.probability_model import HighDistribution, bin_probabilities, default_bins
from src.validate_model import issue_date

DEFAULT_SPEC = {"family": "empirical", "use_spread": True, "use_second_opinion": True}
MIN_TRAIN = 60


def kalshi_event_ticker(series_ticker: str, target_date) -> str:
    """('KXHIGHNY', 2026-12-02) -> 'KXHIGHNY-26DEC02'."""
    return f"{series_ticker}-{pd.Timestamp(target_date):%y%b%d}".upper()


def latest_forecast_rows(history: pd.DataFrame, live_raw: list[pd.DataFrame], observed: pd.DataFrame) -> pd.DataFrame:
    """Merge freshly fetched runs into the archived pairs table (live rows win)."""
    live_daily = [ds.mos_daily_high_forecasts(raw) for raw in live_raw if len(raw)]
    if not live_daily:
        return history
    live = build_forecast_pairs(pd.concat(live_daily, ignore_index=True), observed)
    base = history.drop(columns=["second_opinion_f"], errors="ignore")
    merged = pd.concat([base, live], ignore_index=True).drop_duplicates(["model", "runtime_utc", "target_date"], keep="last")
    return attach_second_opinion(merged)


def predict_target(pairs: pd.DataFrame, target_date, spec: dict | None = None, season_window_days: int = 45,
                   lookback_years: float = 5.0, observed_max_so_far: float | None = None) -> dict:
    """Fit on legal history and predict one target day from the newest run.

    Returns the distribution plus everything needed to explain it.
    """
    spec = DEFAULT_SPEC if spec is None else spec
    target = pd.Timestamp(target_date).normalize()
    runs = pairs[(pairs["model"] == PRIMARY_MODEL) & (pairs["target_date"] == target) & pairs["forecast_f"].notna()]
    if runs.empty:
        raise ValueError(f"No {PRIMARY_MODEL} forecast covers {target:%Y-%m-%d} yet")
    run = runs.sort_values("runtime_utc").iloc[-1]
    as_of = issue_date(run["runtime_utc"])
    verified = pairs[(pairs["model"] == PRIMARY_MODEL) & pairs["observed_f"].notna()]
    train = select_training(verified, as_of, target, int(run["lead_hours"]), season_window_days, lookback_years)
    if len(train) < MIN_TRAIN:
        raise ValueError(f"Only {len(train)} training days at lead {run['lead_hours']}h; run src.build_dataset first")
    model = ForecastErrorModel(**spec).fit(train["forecast_f"], train["observed_f"], train["spread_f"],
                                           second_opinion_f=train.get("second_opinion_f"))
    dist = model.predict(run["forecast_f"], run["spread_f"], run.get("second_opinion_f"))
    if observed_max_so_far is not None:
        # The day's high can only go up from what has already been measured.
        dist = dist.truncated_below(observed_max_so_far)
    return {"target_date": target, "distribution": dist, "model": model, "run": run, "n_train": len(train),
            "train_last_day": train["target_date"].max()}


def probability_table(dist: HighDistribution, bins: pd.DataFrame, baseline: HighDistribution | None = None) -> pd.DataFrame:
    table = bin_probabilities(dist, bins)
    if baseline is not None:
        table["climatology_prob"] = bin_probabilities(baseline, bins)["model_prob"].to_numpy()
    return table


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--date", action="append", help="target day YYYY-MM-DD (repeatable); default: today and tomorrow")
    parser.add_argument("--observed-max-so-far", type=float, default=None,
                        help="highest temperature already recorded today (only with a single --date equal to today)")
    parser.add_argument("--offline", action="store_true", help="use only data/processed files; no network calls")
    args = parser.parse_args(argv)

    processed = Path(PROCESSED_DATA_DIR)
    pairs, observed = load_pairs(), load_observed()
    now_local = pd.Timestamp.now(tz=NYC_TIMEZONE)
    today = now_local.tz_localize(None).normalize()
    targets = [pd.Timestamp(d) for d in args.date] if args.date else [today, today + pd.Timedelta(days=1)]
    if args.observed_max_so_far is not None and len(targets) != 1:
        parser.error("--observed-max-so-far needs exactly one --date")

    if not args.offline:
        live = [ds.fetch_latest_mos(MOS_STATION, model) for model in (PRIMARY_MODEL, SECONDARY_MODEL)]
        pairs = latest_forecast_rows(pairs, live, observed)
        try:  # keep an honest archive of the official NWS forecast as a by-product
            nws = ds.fetch_nws_daily_high_forecast(NYC_LATITUDE, NYC_LONGITUDE, NYC_TIMEZONE)
            ds.append_forecast_snapshot(nws, processed / "nws_forecast_log.csv", source="nws_hourly_point_forecast")
        except Exception as exc:
            print(f"(NWS snapshot skipped: {exc})")
            nws = None
    else:
        nws = None

    pd.set_option("display.width", 200)
    retrieved = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    log_rows = []
    for target in targets:
        try:
            result = predict_target(pairs, target, observed_max_so_far=args.observed_max_so_far)
        except ValueError as exc:
            print(f"\n{target:%Y-%m-%d}: {exc}")
            continue
        dist, run, model = result["distribution"], result["run"], result["model"]

        bins, bin_source = None, "synthetic"
        if not args.offline:
            try:
                markets = ds.fetch_kalshi_markets(KALSHI_SERIES_TICKER, event_ticker=kalshi_event_ticker(KALSHI_SERIES_TICKER, target))
                if len(markets) >= 2:
                    bins, bin_source = markets, "kalshi"
            except Exception as exc:
                print(f"(Kalshi lookup failed: {exc})")
        if bins is None:
            bins = default_bins(run["forecast_f"])
        table = probability_table(dist, bins, climatology_distribution(observed, today))

        print(f"\n=== {target:%a %Y-%m-%d} | NBM run {run['runtime_utc']:%Y-%m-%d %H}Z, lead {int(run['lead_hours'])}h ===")
        second = run.get("second_opinion_f")
        print(f"NBM forecast {run['forecast_f']:.0f}F (spread {run['spread_f']:.0f}F)"
              + (f", GFS MOS {run['forecast_f'] + second:.0f}F" if pd.notna(second) else "")
              + (f", NWS point forecast {nws.loc[nws['date'] == target, 'forecast_high_f'].iloc[0]:.0f}F"
                 if nws is not None and (nws["date"] == target).any() else ""))
        print(f"Model: mean {dist.mean:.1f}F, sd {dist.std:.1f}F, 80% interval {dist.quantile(0.1)}-{dist.quantile(0.9)}F "
              f"| trained on {result['n_train']} days up to {result['train_last_day']:%Y-%m-%d} | {model.summary()}")
        if int(run["lead_hours"]) <= 8 and args.observed_max_so_far is None:
            print("NOTE: the day is mostly over. Pass --observed-max-so-far, otherwise the model ignores what already happened.")
        columns = ["label", "model_prob", "climatology_prob"] + (["yes_bid", "yes_ask", "last_price"] if bin_source == "kalshi" else [])
        print(table[columns].round(3).to_string(index=False))
        print(f"(bins: {bin_source}; probabilities sum to {table['model_prob'].sum():.3f})")

        for row in table.itertuples(index=False):
            log_rows.append({
                "retrieved_at_utc": retrieved, "target_date": target.date(), "run_utc": run["runtime_utc"],
                "lead_hours": int(run["lead_hours"]), "forecast_f": run["forecast_f"], "spread_f": run["spread_f"],
                "second_opinion_f": second, "observed_max_so_far": args.observed_max_so_far,
                "bin_source": bin_source, "ticker": getattr(row, "ticker", None), "label": row.label,
                "low_f": row.low_f, "high_f": row.high_f, "model_prob": row.model_prob,
                "climatology_prob": row.climatology_prob,
                "yes_bid": getattr(row, "yes_bid", np.nan), "yes_ask": getattr(row, "yes_ask", np.nan),
            })

    if log_rows:
        log_path = processed / "prediction_log.csv"
        new = pd.DataFrame(log_rows)
        if log_path.exists():
            new = pd.concat([pd.read_csv(log_path), new], ignore_index=True)
        new.to_csv(log_path, index=False)
        print(f"\nAppended {len(log_rows)} rows to {log_path}")


if __name__ == "__main__":
    main()
