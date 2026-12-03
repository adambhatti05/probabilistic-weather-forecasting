"""Covariates must use only what was known when a forecast run came out."""
import numpy as np
import pandas as pd
import pytest

from src import data_sources as ds
from src.build_dataset import (COVARIATE_COLUMNS, OBS_CUTOFF_AFTER_RUN, HourlyObs, attach_covariates,
                               attach_second_opinion, build_forecast_pairs, primary_temps)
from src.error_model import ForecastErrorModel


def hourly_obs(start="2025-12-01 00:51", days=6, base=40.0, daily_swing=8.0):
    """One reading an hour; warmest around 2 PM EST (19Z)."""
    times = pd.date_range(start, periods=24 * days, freq="h")
    hours_from_peak = ((times.hour + times.minute / 60) - 19 + 12) % 24 - 12
    return pd.DataFrame({"valid_utc": times, "temp_f": base + daily_swing * np.cos(hours_from_peak / 24 * 2 * np.pi)})


def test_parse_iem_asos_drops_missing_values_and_sorts():
    text = "station,valid,tmpf\nNYC,2025-12-01 01:51,41.00\nNYC,2025-12-01 00:51,M\nNYC,2025-12-01 00:55,43.00\n"
    frame = ds.parse_iem_asos(text)
    assert list(frame.columns) == ds.HOURLY_OBS_COLUMNS
    assert frame["temp_f"].tolist() == [43.0, 41.0]
    assert ds.parse_iem_asos("").empty


def test_max_so_far_never_reads_past_the_given_time_or_the_climate_day():
    obs = pd.DataFrame({"valid_utc": pd.to_datetime(["2025-12-02 04:51", "2025-12-02 06:51", "2025-12-02 18:51",
                                                     "2025-12-02 20:51", "2025-12-03 04:51", "2025-12-03 05:51"]),
                        "temp_f": [60.0, 41.0, 50.0, 47.0, 44.0, 70.0]})
    hourly = HourlyObs(obs)
    day = ["2025-12-02"]
    assert np.isnan(hourly.max_so_far(day, ["2025-12-02 05:30"])[0])       # the climate day starts at 05Z; 04:51 is the day before
    assert hourly.max_so_far(day, ["2025-12-02 07:00"])[0] == 41
    assert hourly.max_so_far(day, ["2025-12-02 19:00"])[0] == 50
    assert hourly.max_so_far(day, ["2025-12-05 00:00"])[0] == 50          # whole day; 70 belongs to the next day
    assert hourly.max_so_far(["2025-12-01"], ["2025-12-05 00:00"])[0] == 60


def test_temp_at_picks_the_nearest_reading_within_tolerance():
    hourly = HourlyObs(pd.DataFrame({"valid_utc": pd.to_datetime(["2025-12-02 17:51", "2025-12-02 18:51"]), "temp_f": [48.0, 50.0]}))
    assert hourly.temp_at(["2025-12-02 18:00"])[0] == 48
    assert hourly.temp_at(["2025-12-02 18:30"])[0] == 50
    assert np.isnan(hourly.temp_at(["2025-12-02 21:00"])[0])


def mos_rows(model, runtime, temps, daily_max=None, step_hours=3, first_hours=5):
    """Raw MOS rows for one run: 3-hourly (or hourly) temperatures and optional 00Z maxima."""
    runtime = pd.Timestamp(runtime)
    rows = []
    for i, temp in enumerate(temps):
        ftime = runtime + pd.Timedelta(hours=first_hours + i * step_hours)
        row = {"model": model, "runtime": runtime, "ftime": ftime, "tmp": temp}
        if daily_max is not None and ftime.hour == 0:
            row["txn" if model == "NBS" else "n_x"] = daily_max.get(ftime.normalize())
        rows.append(row)
    return rows


def nbs_archive(forecast_by_run):
    """NBS runs at 01/07/13/19Z, each forecasting a constant temperature and daily maximum."""
    rows = []
    for runtime, (temp, high) in forecast_by_run.items():
        runtime = pd.Timestamp(runtime)
        maxima = {(runtime + pd.Timedelta(hours=h)).normalize(): high for h in range(0, 80, 12)}
        rows += mos_rows("NBS", runtime, [temp] * 23, maxima)
    raw = pd.DataFrame(rows)
    raw["xnd"] = 2.0
    return raw


def build(raw, obs_hourly, observed=None):
    observed = observed if observed is not None else pd.DataFrame({"date": pd.to_datetime(["2025-11-01"]), "high_f": [50.0]})
    pairs = build_forecast_pairs(ds.mos_daily_high_forecasts(raw), observed)
    nbs = raw[raw["model"] == "NBS"]
    return attach_covariates(pairs, obs_hourly, primary_temps(nbs))


def test_covariates_compare_the_run_with_earlier_runs_and_the_thermometer():
    obs = hourly_obs()                                                   # daily maximum 48 at 18:51Z
    raw = nbs_archive({"2025-12-02 19:00": (40, 45), "2025-12-03 07:00": (42, 46), "2025-12-03 19:00": (40, 50)})
    pairs = build(raw, obs)
    run = pairs[(pairs["runtime_utc"] == "2025-12-03 19:00") & (pairs["target_date"] == "2025-12-04")].iloc[0]
    assert run["forecast_f"] == 50
    assert run["trend_f"] == 50 - 46                                     # against the run 12 hours earlier
    # the 07Z run said 42 at 12, 15 and 18Z; the thermometer read about 40.0, 43.7 and 47.9
    expected = np.mean(HourlyObs(obs).temp_at(pd.to_datetime(["2025-12-03 12:00", "2025-12-03 15:00", "2025-12-03 18:00"])) - 42)
    assert run["nowcast_error_f"] == pytest.approx(expected)
    # issued at 2 PM local: today's high so far (48) against yesterday's 19Z forecast for today (45)
    assert run["recent_high_error_f"] == 48 - 45
    assert run["warming_f"] == 50 - 48
    assert np.isnan(run["obs_max_so_far_f"])                             # the target day has not begun
    same_day = pairs[(pairs["runtime_utc"] == "2025-12-03 19:00") & (pairs["target_date"] == "2025-12-03")].iloc[0]
    assert same_day["obs_max_so_far_f"] == pytest.approx(48, abs=0.1)


def test_a_morning_run_uses_yesterdays_high_not_todays_partial_one():
    obs = hourly_obs()
    raw = nbs_archive({"2025-12-02 07:00": (40, 44), "2025-12-03 07:00": (40, 50)})
    pairs = build(raw, obs)
    run = pairs[(pairs["runtime_utc"] == "2025-12-03 07:00") & (pairs["target_date"] == "2025-12-03")].iloc[0]
    assert run["recent_high_error_f"] == 48 - 44                         # 2 Dec high against the 2 Dec 07Z forecast for 2 Dec


def test_readings_after_the_run_became_usable_do_not_change_its_covariates():
    obs = hourly_obs()
    raw = nbs_archive({"2025-12-02 19:00": (40, 45), "2025-12-03 07:00": (42, 46), "2025-12-03 19:00": (40, 50)})
    before = build(raw, obs)
    cutoff = pd.Timestamp("2025-12-03 19:00") + OBS_CUTOFF_AFTER_RUN
    later = obs.copy()
    later.loc[later["valid_utc"] > cutoff, "temp_f"] += 25
    after = build(raw, later)
    mask = (before["model"] == "NBS") & (before["runtime_utc"] <= "2025-12-03 19:00")
    pd.testing.assert_frame_equal(before.loc[mask, COVARIATE_COLUMNS], after.loc[mask, COVARIATE_COLUMNS])
    # ... while a reading between the nominal run time and the cut-off does count
    inside = obs.copy()
    inside.loc[(inside["valid_utc"] > "2025-12-03 19:00") & (inside["valid_utc"] <= cutoff), "temp_f"] = 60
    run = build(raw, inside)
    run = run[(run["runtime_utc"] == "2025-12-03 19:00") & (run["target_date"] == "2025-12-04")].iloc[0]
    assert run["recent_high_error_f"] == 60 - 45


def test_lamp_counts_as_a_daily_high_only_when_run_plus_thermometer_cover_the_day():
    obs = hourly_obs()
    nbs = nbs_archive({"2025-12-03 19:00": (40, 50), "2025-12-04 13:00": (40, 50)})
    full = mos_rows("LAV", "2025-12-03 18:00", [44] * 37 + [53], step_hours=1, first_hours=1)   # reaches 08Z on 5 Dec
    late = mos_rows("LAV", "2025-12-04 12:00", [46] * 38, step_hours=1, first_hours=1)          # issued 7 AM on the day
    raw = pd.concat([nbs, pd.DataFrame(full + late)], ignore_index=True)
    pairs = build(raw, obs)
    evening = pairs[(pairs["runtime_utc"] == "2025-12-03 19:00") & (pairs["target_date"] == "2025-12-04")].iloc[0]
    assert evening["opinion_lav_f"] == 44 - 50                           # the 53 is valid after the climate day
    morning = pairs[(pairs["runtime_utc"] == "2025-12-04 13:00") & (pairs["target_date"] == "2025-12-04")].iloc[0]
    assert morning["opinion_lav_f"] == 46 - 50                           # 16 forecast hours + 7 observed (max 40) hours
    without_thermometer = attach_second_opinion(pairs.drop(columns="opinion_lav_f"), secondary="LAV", min_age_hours=1,
                                                column="opinion_lav_f")
    row = without_thermometer[(without_thermometer["runtime_utc"] == "2025-12-04 13:00")
                              & (without_thermometer["target_date"] == "2025-12-04")].iloc[0]
    assert row["opinion_lav_f"] == 44 - 50                               # 16 hours alone do not cover the day: older run
    assert pairs.loc[pairs["model"] == "LAV", COVARIATE_COLUMNS].isna().all().all()


def test_error_model_shares_weight_between_covariates_and_ignores_missing_ones():
    rng = np.random.default_rng(5)
    n = 3000
    forecast = rng.integers(30, 60, n).astype(float)
    table = pd.DataFrame({"opinion_lav_f": rng.normal(0, 2, n), "nowcast_error_f": rng.normal(0, 3, n)})
    observed = np.round(forecast + 1.0 + 0.3 * table["opinion_lav_f"] + 0.2 * table["nowcast_error_f"] + 2 * rng.standard_normal(n))
    model = ForecastErrorModel("normal", use_spread=False, covariates=("opinion_lav_f", "nowcast_error_f"))
    model.fit(forecast, observed, covariates=table)
    assert model.coefs["opinion_lav_f"] == pytest.approx(0.3, abs=0.05)
    assert model.coefs["nowcast_error_f"] == pytest.approx(0.2, abs=0.05)
    assert model.bias == pytest.approx(1.0, abs=0.12)
    base = model.predict(45).mean
    assert model.predict(45, covariates={"opinion_lav_f": 2.0, "nowcast_error_f": np.nan}).mean - base == pytest.approx(
        2 * model.coefs["opinion_lav_f"], abs=1e-6)
    assert model.predict_row(pd.Series({"forecast_f": 45.0, "opinion_lav_f": None})).mean == pytest.approx(base)
    with pytest.raises(KeyError):
        model.fit(forecast, observed, covariates=table[["opinion_lav_f"]])


def test_ridge_shrinks_coefficients_and_a_constant_covariate_gets_zero():
    rng = np.random.default_rng(6)
    n = 200
    forecast = rng.integers(30, 60, n).astype(float)
    table = pd.DataFrame({"a": rng.normal(0, 2, n), "flat": np.zeros(n)})
    observed = np.round(forecast + 0.5 * table["a"] + 2 * rng.standard_normal(n))
    loose = ForecastErrorModel("normal", use_spread=False, covariates=("a", "flat"), ridge=0.0).fit(forecast, observed, covariates=table)
    tight = ForecastErrorModel("normal", use_spread=False, covariates=("a", "flat"), ridge=5.0).fit(forecast, observed, covariates=table)
    assert loose.coefs["flat"] == 0 and tight.coefs["flat"] == 0
    assert 0 < tight.coefs["a"] < loose.coefs["a"]


def test_observed_floor_removes_outcomes_below_the_high_so_far():
    rng = np.random.default_rng(7)
    forecast = rng.integers(30, 60, 400).astype(float)
    observed = np.round(forecast + 2 * rng.standard_normal(400))
    model = ForecastErrorModel("normal", use_spread=False, use_observed_floor=True).fit(forecast, observed)
    free = model.predict_row({"forecast_f": 45.0, "obs_max_so_far_f": np.nan})
    floored = model.predict_row({"forecast_f": 45.0, "obs_max_so_far_f": 47.0})
    assert free.temps.min() < 40 and floored.temps.min() == 47
    assert floored.probs.sum() == pytest.approx(1.0) and floored.mean > free.mean
    with pytest.raises(ValueError, match="No probability mass"):
        model.predict_row({"forecast_f": 45.0, "obs_max_so_far_f": 200.0})
    plain = ForecastErrorModel("normal", use_spread=False).fit(forecast, observed)
    assert plain.predict_row({"forecast_f": 45.0, "obs_max_so_far_f": 47.0}).temps.min() < 40


def test_a_freshly_fetched_run_gets_the_same_covariates_as_an_archived_one():
    from src.predict import latest_forecast_rows
    obs = hourly_obs()
    observed = pd.DataFrame({"date": pd.to_datetime(["2025-11-01"]), "high_f": [50.0]})
    runs = {"2025-12-02 19:00": (40, 45), "2025-12-03 07:00": (42, 46), "2025-12-03 19:00": (40, 50)}
    lamp = pd.DataFrame(mos_rows("LAV", "2025-12-03 18:00", [44] * 38, step_hours=1, first_hours=1))
    archive = pd.concat([nbs_archive(runs), lamp], ignore_index=True)
    complete = build(archive, obs, observed)
    older = pd.concat([nbs_archive({k: v for k, v in runs.items() if k != "2025-12-03 19:00"}), lamp], ignore_index=True)
    history = build(older, obs, observed)
    live = nbs_archive({"2025-12-03 19:00": runs["2025-12-03 19:00"]})
    merged = latest_forecast_rows(history, [live], observed, obs, primary_temps(older[older["model"] == "NBS"]))
    key = ["model", "runtime_utc", "target_date"]
    pd.testing.assert_frame_equal(merged.sort_values(key).reset_index(drop=True)[key + COVARIATE_COLUMNS],
                                  complete.sort_values(key).reset_index(drop=True)[key + COVARIATE_COLUMNS])
    row = merged[(merged["runtime_utc"] == "2025-12-03 19:00") & (merged["target_date"] == "2025-12-04")].iloc[0]
    assert row["opinion_lav_f"] == 44 - 50 and row["trend_f"] == 4 and np.isfinite(row["nowcast_error_f"])
