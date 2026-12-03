"""Download every input and build the forecast/observation training table.

Run with::

    python -m src.build_dataset            # full refresh (cached months are reused)
    python -m src.build_dataset --start 2023-10-01

Outputs (all under ``data/processed/``, which is git-ignored):

``observed_highs.csv``       NWS CLI daily highs for Central Park
``forecast_pairs.csv``       one row per (model run, target day) with the
                             forecast, ensemble spread, the covariates known
                             when the run came out, and the observed high
``hourly_obs.csv``           hourly thermometer readings (IEM ASOS archive)
``forecast_temps.csv``       the primary model's 3-hourly temperatures for
                             the first half day of each run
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
from src.config import (ASOS_STATION, CLI_STATION, GHCN_STATION_ID, KALSHI_SERIES_TICKER, MOS_MODELS, MOS_STATION,
                        PROCESSED_DATA_DIR, RAW_DATA_DIR, STANDARD_UTC_OFFSET_HOURS)

PAIR_COLUMNS = [
    "model", "runtime_utc", "target_date", "lead_hours", "forecast_f",
    "fcst_max_f", "fcst_hourly_max_f", "spread_f", "n_hours", "observed_f", "verification_utc",
]
PRIMARY_MODEL = "NBS"
SECONDARY_MODEL = "GFS"
# GFS MOS reaches the public roughly 5 hours after its nominal run time, so
# only runs at least this old were available when an NBM run was issued.
SECONDARY_MIN_AGE_HOURS = 6
# Second opinions: column -> (model, hours from its nominal run time until the
# bulletin is public). LAMP follows its run by less than an hour.
OPINIONS = {
    "second_opinion_f": ("GFS", SECONDARY_MIN_AGE_HOURS),
    "opinion_lav_f": ("LAV", 1),
}
OPINION_LABELS = {"second_opinion_f": "GFS MOS", "opinion_lav_f": "LAMP"}
# A guidance run whose hourly temperatures stop before the evening cannot give
# a daily high unless the thermometer fills in the hours before the run.
MIN_DAY_COVERAGE_HOURS = 20
HOURLY_MODELS = ("LAV",)  # no bulletin maximum: the high is the max hourly value
# An NBM bulletin is public roughly an hour after its nominal run time and the
# pipeline never uses a run sooner than two hours after it (RUN_DELAY_HOURS in
# src.market_backtest), so the thermometer readings of that interval are fair
# game for describing the run.
OBS_CUTOFF_AFTER_RUN = pd.Timedelta(minutes=105)
OBSERVATION_COVARIATES = ["trend_f", "nowcast_error_f", "recent_high_error_f", "warming_f", "obs_max_so_far_f"]
COVARIATE_COLUMNS = list(OPINIONS) + OBSERVATION_COVARIATES
TEMP_COLUMNS = ["runtime_utc", "ftime_utc", "temp_f"]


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
    if "product_id" in observed:
        issue = observed["product_id"].astype("string").str.extract(r"^(\d{12})", expand=False)
        truth["verification_utc"] = pd.to_datetime(issue, format="%Y%m%d%H%M", errors="coerce")
    else:
        truth["verification_utc"] = pd.NaT
    pairs = daily.merge(truth, on="target_date", how="left")
    return pairs[PAIR_COLUMNS].sort_values(["model", "runtime_utc", "target_date"]).reset_index(drop=True)


def attach_second_opinion(pairs: pd.DataFrame, primary: str = PRIMARY_MODEL, secondary: str = SECONDARY_MODEL,
                          min_age_hours: int = SECONDARY_MIN_AGE_HOURS, max_age_hours: int = 24,
                          column: str = "second_opinion_f", hourly: "HourlyObs | None" = None) -> pd.DataFrame:
    """Add ``column`` = secondary forecast minus primary forecast.

    Each primary run is matched to the newest secondary run for the same
    target day that was already public when the primary run came out. Rows of
    other models, and primary rows without a match, get NaN.

    Hourly-only guidance (LAMP) has no bulletin maximum. Its high is the
    warmest hourly value inside the climate day, which is only a daily high
    when the run covers the day. For a run issued during the day, the
    thermometer readings before the run (``hourly``) fill in the missing hours.
    """
    out = pairs.copy()
    out[column] = np.nan
    main = out[out["model"] == primary]
    other = pairs.loc[(pairs["model"] == secondary) & pairs["forecast_f"].notna(),
                      ["runtime_utc", "target_date", "forecast_f", "n_hours"]]
    if secondary in HOURLY_MODELS and len(other):
        other = other.copy()
        day_start = other["target_date"] - pd.Timedelta(hours=STANDARD_UTC_OFFSET_HOURS)
        elapsed = ((other["runtime_utc"] - day_start) / pd.Timedelta(hours=1)).clip(lower=0)
        seen = hourly.max_so_far(other["target_date"], other["runtime_utc"]) if hourly is not None else np.full(len(other), np.nan)
        covered = other["n_hours"] + np.where(np.isfinite(seen), elapsed, 0)
        other["forecast_f"] = np.fmax(other["forecast_f"].to_numpy(float), seen)
        other = other[covered >= MIN_DAY_COVERAGE_HOURS]
    if main.empty or other.empty:
        return out
    other = other.rename(columns={"runtime_utc": "secondary_runtime", "forecast_f": "secondary_f"}).drop(columns="n_hours")
    other["available_utc"] = other["secondary_runtime"] + pd.Timedelta(hours=min_age_hours)
    left = main[["runtime_utc", "target_date", "forecast_f"]].reset_index().sort_values("runtime_utc")
    matched = pd.merge_asof(left, other.sort_values("available_utc"), left_on="runtime_utc", right_on="available_utc",
                            by="target_date", tolerance=pd.Timedelta(hours=max_age_hours - min_age_hours))
    out.loc[matched["index"].to_numpy(), column] = (matched["secondary_f"] - matched["forecast_f"]).to_numpy()
    return out


def attach_opinions(pairs: pd.DataFrame, hourly: "HourlyObs | None" = None, opinions: dict | None = None) -> pd.DataFrame:
    """One difference column per second opinion in ``OPINIONS``."""
    out = pairs
    for column, (model, min_age_hours) in (OPINIONS if opinions is None else opinions).items():
        out = attach_second_opinion(out, secondary=model, min_age_hours=min_age_hours, column=column, hourly=hourly)
    return out


# --------------------------------------------------------------------------- #
# What the thermometer had already said when a run came out
# --------------------------------------------------------------------------- #
class HourlyObs:
    """Fast look-ups in the hourly temperature record (never past a given time)."""

    def __init__(self, frame: pd.DataFrame, utc_offset_hours: int = STANDARD_UTC_OFFSET_HOURS):
        frame = frame.dropna(subset=["valid_utc", "temp_f"]).sort_values("valid_utc")
        self.times = frame["valid_utc"].to_numpy("datetime64[ns]")
        self.temps = frame["temp_f"].to_numpy(float)
        self.offset = np.timedelta64(utc_offset_hours, "h")
        self.days = (self.times + self.offset).astype("datetime64[D]")
        # Routine reports carry the sensor's whole degrees F exactly. Special
        # reports only give whole degrees C, i.e. the true value to within
        # 0.9 F, so for "the high is at least ..." they count at their lowest.
        exact = np.abs(self.temps - np.round(self.temps)) < 0.05
        at_least = np.where(exact, np.round(self.temps), np.ceil(self.temps - 0.9))
        self.day_max_so_far = pd.Series(at_least).groupby(self.days).cummax().to_numpy() if len(frame) else at_least

    def __len__(self) -> int:
        return len(self.times)

    def max_so_far(self, target_dates, at_utc) -> np.ndarray:
        """Whole degrees F the high of each climate day had certainly reached
        by ``at_utc`` (the official high is this or more).

        NaN when that day had no reading by then. ``at_utc`` after the end of
        the day gives the whole day's maximum.
        """
        days = pd.to_datetime(pd.Series(target_dates)).to_numpy("datetime64[D]")
        at = pd.to_datetime(pd.Series(at_utc)).to_numpy("datetime64[ns]")
        day_end = days.astype("datetime64[ns]") + np.timedelta64(24, "h") - self.offset - np.timedelta64(1, "ns")
        index = np.searchsorted(self.times, np.minimum(at, day_end), side="right") - 1
        out = np.full(len(days), np.nan)
        ok = index >= 0
        ok[ok] = self.days[index[ok]] == days[ok]
        out[ok] = self.day_max_so_far[index[ok]]
        return out

    def temp_at(self, when_utc, tolerance: str = "40min") -> np.ndarray:
        """Reading closest to each time, NaN when none is within ``tolerance``."""
        when = pd.to_datetime(pd.Series(when_utc)).to_numpy("datetime64[ns]")
        out = np.full(len(when), np.nan)
        if not len(self.times):
            return out
        right = np.clip(np.searchsorted(self.times, when), 0, len(self.times) - 1)
        left = np.clip(right - 1, 0, len(self.times) - 1)
        nearest = np.where(np.abs(self.times[right] - when) < np.abs(when - self.times[left]), right, left)
        ok = np.abs(self.times[nearest] - when) <= pd.Timedelta(tolerance).to_timedelta64()
        out[ok] = self.temps[nearest[ok]]
        return out


def primary_temps(raw: pd.DataFrame, max_hours: int = 13) -> pd.DataFrame:
    """The 3-hourly temperatures of the first ``max_hours`` of each run."""
    if raw.empty:
        return pd.DataFrame(columns=TEMP_COLUMNS)
    frame = raw[["runtime", "ftime", "tmp"]].copy()
    frame["temp_f"] = pd.to_numeric(frame["tmp"], errors="coerce")
    frame = frame[frame["temp_f"].notna() & (frame["ftime"] - frame["runtime"] <= pd.Timedelta(hours=max_hours))]
    frame = frame.rename(columns={"runtime": "runtime_utc", "ftime": "ftime_utc"})
    return frame[TEMP_COLUMNS].drop_duplicates(["runtime_utc", "ftime_utc"]).reset_index(drop=True)


def _earlier_run(left: pd.DataFrame, right: pd.DataFrame, hours: int, by=None, tolerance_hours: int = 2) -> pd.DataFrame:
    """Join each row of ``left`` to the run issued about ``hours`` earlier."""
    left = left.assign(_wanted=left["runtime_utc"] - pd.Timedelta(hours=hours)).sort_values("_wanted")
    right = right.rename(columns={"runtime_utc": "_earlier"}).sort_values("_earlier")
    return pd.merge_asof(left, right, left_on="_wanted", right_on="_earlier", by=by, direction="nearest",
                         tolerance=pd.Timedelta(hours=tolerance_hours))


def attach_observation_covariates(pairs: pd.DataFrame, hourly: HourlyObs | None, temps: pd.DataFrame | None,
                                  primary: str = PRIMARY_MODEL) -> pd.DataFrame:
    """Covariates of the primary runs that use only what was known when the
    run became usable (``OBS_CUTOFF_AFTER_RUN`` after its nominal time).

    trend_f              this run's forecast minus the forecast for the same
                         day from the run 12 hours earlier
    nowcast_error_f      thermometer minus the 12-hours-earlier run, averaged
                         over that run's 3-hourly temperatures up to this run
                         (positive = the air is warmer than predicted)
    recent_high_error_f  latest daily high known so far (today's from 2 PM
                         local standard time, otherwise yesterday's) minus the
                         forecast for that day made 24 hours before this run
    warming_f            this run's forecast minus that latest daily high
    obs_max_so_far_f     highest reading on the target day itself so far
                         (NaN until the target day has begun)

    Rows of other models keep NaN in every column.
    """
    out = pairs.copy()
    for column in OBSERVATION_COVARIATES:
        out[column] = np.nan
    main = out.loc[(out["model"] == primary) & out["forecast_f"].notna(), ["runtime_utc", "target_date", "forecast_f"]]
    if main.empty:
        return out
    rows = main.reset_index()
    history = main.rename(columns={"forecast_f": "earlier_f"})

    trend = _earlier_run(rows, history, 12, by="target_date")
    out.loc[trend["index"].to_numpy(), "trend_f"] = (trend["forecast_f"] - trend["earlier_f"]).to_numpy()
    if hourly is None or not len(hourly):
        return out

    rows["cutoff"] = rows["runtime_utc"] + OBS_CUTOFF_AFTER_RUN
    out.loc[rows["index"].to_numpy(), "obs_max_so_far_f"] = hourly.max_so_far(rows["target_date"], rows["cutoff"])

    if temps is not None and len(temps):
        scored = temps.assign(error=hourly.temp_at(temps["ftime_utc"]) - temps["temp_f"].to_numpy(float))
        scored = scored[scored["ftime_utc"] - scored["runtime_utc"] <= pd.Timedelta(hours=11)]
        by_run = scored.groupby("runtime_utc", as_index=False)["error"].mean().dropna()
        nowcast = _earlier_run(rows, by_run, 12, tolerance_hours=1)
        out.loc[nowcast["index"].to_numpy(), "nowcast_error_f"] = nowcast["error"].to_numpy()

    local = rows["cutoff"] + pd.Timedelta(hours=STANDARD_UTC_OFFSET_HOURS)
    rows["known_day"] = local.dt.normalize() - pd.to_timedelta((local.dt.hour < 14).astype(int), unit="D")
    rows["known_high"] = hourly.max_so_far(rows["known_day"], rows["cutoff"])
    earlier = history.rename(columns={"target_date": "known_day"})
    recent = _earlier_run(rows, earlier, 24, by="known_day")
    out.loc[recent["index"].to_numpy(), "recent_high_error_f"] = (recent["known_high"] - recent["earlier_f"]).to_numpy()
    out.loc[rows["index"].to_numpy(), "warming_f"] = (rows["forecast_f"] - rows["known_high"]).to_numpy()
    return out


def attach_covariates(pairs: pd.DataFrame, hourly_obs: pd.DataFrame | None = None, temps: pd.DataFrame | None = None) -> pd.DataFrame:
    """Second opinions plus observation covariates, replacing any older ones."""
    base = pairs.drop(columns=[c for c in COVARIATE_COLUMNS if c in pairs.columns])
    hourly = HourlyObs(hourly_obs) if hourly_obs is not None and len(hourly_obs) else None
    return attach_observation_covariates(attach_opinions(base, hourly), hourly, temps)


def load_pairs(path=None) -> pd.DataFrame:
    path = Path(path or Path(PROCESSED_DATA_DIR) / "forecast_pairs.csv")
    pairs = pd.read_csv(path, parse_dates=["runtime_utc", "target_date"])
    if "verification_utc" in pairs:
        pairs["verification_utc"] = pd.to_datetime(pairs["verification_utc"])
    return pairs


def load_hourly_obs(path=None) -> pd.DataFrame:
    path = Path(path or Path(PROCESSED_DATA_DIR) / "hourly_obs.csv")
    return pd.read_csv(path, parse_dates=["valid_utc"]) if path.exists() else pd.DataFrame(columns=ds.HOURLY_OBS_COLUMNS)


def load_forecast_temps(path=None) -> pd.DataFrame:
    path = Path(path or Path(PROCESSED_DATA_DIR) / "forecast_temps.csv")
    return pd.read_csv(path, parse_dates=["runtime_utc", "ftime_utc"]) if path.exists() else pd.DataFrame(columns=TEMP_COLUMNS)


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
    parser.add_argument("--expanded", action="store_true", help="also build LAMP and ASOS research features")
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

    models = tuple(dict.fromkeys((*MOS_MODELS, "LAV"))) if args.expanded else (PRIMARY_MODEL, SECONDARY_MODEL)
    print(f"[2/4] Forecast archive ({', '.join(models)}) for {MOS_STATION} from {args.start} ...")
    daily, temps = [], pd.DataFrame(columns=TEMP_COLUMNS)
    for model in models:
        archive = ds.download_mos_archive(MOS_STATION, model, args.start, cache_dir=raw / "mos")
        daily.append(ds.mos_daily_high_forecasts(archive))
        if args.expanded and model == PRIMARY_MODEL:
            temps = primary_temps(archive)
    pairs = build_forecast_pairs(pd.concat(daily, ignore_index=True), observed)
    if args.expanded:
        temps.to_csv(processed / "forecast_temps.csv", index=False)
        hourly_obs = ds.download_asos_history(ASOS_STATION, pd.Timestamp(args.start).year, cache_dir=raw / "asos")
        hourly_obs.to_csv(processed / "hourly_obs.csv", index=False)
        pairs = attach_covariates(pairs, hourly_obs, temps)
    else:
        pairs = attach_second_opinion(pairs)
    pairs.to_csv(processed / "forecast_pairs.csv", index=False)
    print(f"      {len(pairs):,} forecast rows")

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
