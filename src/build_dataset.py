"""Download every input and build the forecast/observation training table.

Run with::

    python -m src.build_dataset            # full refresh (cached months are reused)
    python -m src.build_dataset --start 2023-10-01

Outputs (all under ``data/processed/``, which is git-ignored):

``observed_highs.csv``       NWS CLI daily highs for Central Park
``forecast_pairs.csv``       one row per (model run, target day) with the
                             forecast, ensemble spread and the observed high
``kalshi_markets.csv``       contract bins, prices and settlement values
``settlement_check.csv``     Kalshi settled value vs CLI high, per event
``ghcn_daily_highs.csv``     GHCN-Daily record (long climatology; optional)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src import data_sources as ds
from src.config import (CLI_STATION, GHCN_STATION_ID, KALSHI_SERIES_TICKER, MOS_MODELS, MOS_STATION,
                        PROCESSED_DATA_DIR, RAW_DATA_DIR)

PAIR_COLUMNS = [
    "model", "runtime_utc", "target_date", "lead_hours", "forecast_f",
    "fcst_max_f", "fcst_hourly_max_f", "spread_f", "n_hours", "observed_f",
]
PRIMARY_MODEL = "NBS"
SECONDARY_MODEL = "GFS"
# GFS MOS reaches the public roughly 5 hours after its nominal run time, so
# only runs at least this old were available when an NBM run was issued.
SECONDARY_MIN_AGE_HOURS = 6


def combined_forecast(daily: pd.DataFrame) -> pd.Series:
    """Single point forecast of the calendar-day high from one model run.

    The bulletin's "max" only covers the daytime period. In the cold season the
    calendar-day high is sometimes set just after midnight ahead of a cold
    front, so we take the larger of the daytime max and the warmest 3-hourly
    temperature inside the climate day.
    """
    return pd.Series(np.fmax(daily["fcst_max_f"].to_numpy(float), daily["fcst_hourly_max_f"].to_numpy(float)), index=daily.index)


def build_forecast_pairs(mos_daily: pd.DataFrame, observed: pd.DataFrame, max_lead_hours: int = 72) -> pd.DataFrame:
    """Join daily forecasts to observed highs. Unverified (future) days are kept
    with ``observed_f = NaN`` so the same table drives live prediction."""
    daily = mos_daily[mos_daily["lead_hours"] <= max_lead_hours].copy()
    daily["forecast_f"] = combined_forecast(daily)
    daily = daily.rename(columns={"fcst_spread_f": "spread_f"})
    truth = observed[["date", "high_f"]].rename(columns={"date": "target_date", "high_f": "observed_f"})
    pairs = daily.merge(truth, on="target_date", how="left")
    return pairs[PAIR_COLUMNS].sort_values(["model", "runtime_utc", "target_date"]).reset_index(drop=True)


def attach_second_opinion(pairs: pd.DataFrame, primary: str = PRIMARY_MODEL, secondary: str = SECONDARY_MODEL,
                          min_age_hours: int = SECONDARY_MIN_AGE_HOURS, max_age_hours: int = 24) -> pd.DataFrame:
    """Add ``second_opinion_f`` = secondary forecast minus primary forecast.

    Each primary run is matched to the newest secondary run for the same
    target day that was already public when the primary run came out. Rows of
    other models, and primary rows without a match, get NaN.
    """
    out = pairs.copy()
    out["second_opinion_f"] = np.nan
    main = out[out["model"] == primary]
    other = pairs.loc[(pairs["model"] == secondary) & pairs["forecast_f"].notna(), ["runtime_utc", "target_date", "forecast_f"]]
    if main.empty or other.empty:
        return out
    other = other.rename(columns={"runtime_utc": "secondary_runtime", "forecast_f": "secondary_f"})
    other["available_utc"] = other["secondary_runtime"] + pd.Timedelta(hours=min_age_hours)
    left = main[["runtime_utc", "target_date", "forecast_f"]].reset_index().sort_values("runtime_utc")
    matched = pd.merge_asof(left, other.sort_values("available_utc"), left_on="runtime_utc", right_on="available_utc",
                            by="target_date", tolerance=pd.Timedelta(hours=max_age_hours - min_age_hours))
    out.loc[matched["index"].to_numpy(), "second_opinion_f"] = (matched["secondary_f"] - matched["forecast_f"]).to_numpy()
    return out


def load_pairs(path=None) -> pd.DataFrame:
    path = Path(path or Path(PROCESSED_DATA_DIR) / "forecast_pairs.csv")
    return pd.read_csv(path, parse_dates=["runtime_utc", "target_date"])


def load_observed(path=None) -> pd.DataFrame:
    path = Path(path or Path(PROCESSED_DATA_DIR) / "observed_highs.csv")
    return pd.read_csv(path, parse_dates=["date"])


def settlement_check(markets: pd.DataFrame, observed: pd.DataFrame) -> pd.DataFrame:
    """Does the value Kalshi settled on equal the CLI high? ``diff_f`` should be 0."""
    settled = ds.kalshi_settlements(markets)
    check = settled.merge(observed[["date", "high_f"]], left_on="target_date", right_on="date", how="left")
    check["diff_f"] = check["settled_high_f"] - check["high_f"]
    return check.drop(columns="date").rename(columns={"high_f": "cli_high_f"})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--start", default="2021-10-01", help="first forecast run date to download (UTC)")
    parser.add_argument("--obs-start-year", type=int, default=2002, help="first year of CLI observations")
    parser.add_argument("--skip-ghcn", action="store_true")
    parser.add_argument("--skip-kalshi", action="store_true")
    args = parser.parse_args(argv)

    raw, processed = Path(RAW_DATA_DIR), Path(PROCESSED_DATA_DIR)
    raw.mkdir(parents=True, exist_ok=True)
    processed.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] NWS CLI daily highs for {CLI_STATION} ...")
    observed = ds.download_cli_history(CLI_STATION, args.obs_start_year, cache_dir=raw / "cli")
    observed.to_csv(processed / "observed_highs.csv", index=False)
    print(f"      {len(observed):,} days, {observed['date'].min():%Y-%m-%d} to {observed['date'].max():%Y-%m-%d}")

    print(f"[2/4] Forecast archive ({', '.join(MOS_MODELS)}) for {MOS_STATION} from {args.start} ...")
    daily = []
    for model in MOS_MODELS:
        archive = ds.download_mos_archive(MOS_STATION, model, args.start, cache_dir=raw / "mos")
        daily.append(ds.mos_daily_high_forecasts(archive))
    pairs = attach_second_opinion(build_forecast_pairs(pd.concat(daily, ignore_index=True), observed))
    pairs.to_csv(processed / "forecast_pairs.csv", index=False)
    print(f"      {len(pairs):,} forecast rows, {pairs['observed_f'].notna().sum():,} verified")

    if not args.skip_kalshi:
        print(f"[3/4] Kalshi markets for {KALSHI_SERIES_TICKER} ...")
        markets = ds.fetch_kalshi_markets(KALSHI_SERIES_TICKER)
        markets.to_csv(processed / "kalshi_markets.csv", index=False)
        check = settlement_check(markets, observed)
        check.to_csv(processed / "settlement_check.csv", index=False)
        compared = check["diff_f"].notna().sum()
        print(f"      {len(markets):,} markets; settled value equals CLI high on "
              f"{int((check['diff_f'] == 0).sum())} of {int(compared)} settled events")

    if not args.skip_ghcn:
        print(f"[4/4] GHCN-Daily {GHCN_STATION_ID} ...")
        try:
            ghcn = ds.download_ghcn_daily(GHCN_STATION_ID, raw / f"{GHCN_STATION_ID}.dly")
            ghcn.to_csv(processed / "ghcn_daily_highs.csv", index=False)
            cmp = ds.compare_observation_sources(observed, ghcn)
            print(f"      {len(ghcn):,} days; CLI equals GHCN on {(cmp['diff_f'] == 0).mean():.1%} of {len(cmp):,} overlapping days")
        except Exception as exc:  # GHCN is optional; never block the pipeline on it
            print(f"      skipped ({exc})")
    print("Done.")


if __name__ == "__main__":
    main()
