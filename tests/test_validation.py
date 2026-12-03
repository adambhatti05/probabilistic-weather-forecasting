import numpy as np
import pandas as pd
import pytest

from src import evaluation as ev
from src.build_dataset import attach_covariates, attach_second_opinion, build_forecast_pairs, settlement_check
from src.climatology import climatology_distribution, climatology_sample
from src.predict import kalshi_event_ticker, predict_target
from src.probability_model import HighDistribution, default_bins
from src.validate_model import FITTED_SPECS, rolling_validation, summarise


def test_scores_reward_sharp_correct_forecasts():
    sharp, vague = HighDistribution.from_normal(50, 1), HighDistribution.from_normal(50, 6)
    assert ev.ranked_probability_score(sharp, 50) < ev.ranked_probability_score(vague, 50)
    assert ev.log_score_pmf(sharp, 50) < ev.log_score_pmf(vague, 50)
    assert ev.log_score_pmf(sharp, 62) > ev.log_score_pmf(vague, 62)  # overconfidence is punished
    point = HighDistribution(np.array([50]), np.array([1.0]))
    assert ev.ranked_probability_score(point, 53) == pytest.approx(3)  # reduces to absolute error
    assert ev.interval_coverage(vague, 50) and not ev.interval_coverage(sharp, 60)


def test_bin_outcomes_marks_exactly_one_bin():
    bins = default_bins(50)
    for observed in (30, 46, 51, 54, 80):
        assert ev.bin_outcomes(bins, observed).sum() == 1


def _observed(start="2015-01-01", end="2025-12-31", seed=0):
    dates = pd.date_range(start, end, freq="D")
    seasonal = 62 - 23 * np.cos(2 * np.pi * (dates.dayofyear - 20) / 365.25)
    noise = np.random.default_rng(seed).normal(0, 7, len(dates))
    return pd.DataFrame({"date": dates, "high_f": np.round(seasonal + noise)})


def test_climatology_uses_only_past_days_near_the_same_day_of_year():
    observed = _observed()
    sample = climatology_sample(observed, "2025-01-03", window_days=5, years=5)
    assert 52 <= len(sample) <= 58  # about 11 days in each of 5 winters, none from the target day onwards
    future = observed[observed["date"] >= "2025-01-03"].assign(high_f=999.0)
    poisoned = pd.concat([observed[observed["date"] < "2025-01-03"], future])
    assert climatology_sample(poisoned, "2025-01-03", window_days=5, years=5).max() < 999
    dist = climatology_distribution(observed, "2025-01-03")
    assert 30 < dist.mean < 48 and dist.probs.sum() == pytest.approx(1)


def _daily(observed, model, lead, noise_sd, seed, run_hour=0):
    rng = np.random.default_rng(seed)
    days = observed[observed["date"] >= "2022-01-01"]
    forecast = np.round(days["high_f"] - 1 + rng.normal(0, noise_sd, len(days)))  # forecasts run 1 F too cold
    runtime = days["date"] + pd.Timedelta(days=1) - pd.Timedelta(hours=lead) + pd.Timedelta(hours=run_hour)
    return pd.DataFrame({"model": model, "runtime_utc": runtime.to_numpy(), "target_date": days["date"].to_numpy(),
                         "lead_hours": lead - run_hour, "fcst_max_f": forecast.to_numpy(),
                         "fcst_hourly_max_f": forecast.to_numpy() - 2, "fcst_spread_f": 2.0, "n_hours": 8})


@pytest.fixture(scope="module")
def pairs_and_observed():
    observed = _observed()
    daily = pd.concat([_daily(observed, "NBS", 24, 2.0, 1), _daily(observed, "GFS", 30, 3.0, 2)])
    return attach_covariates(build_forecast_pairs(daily, observed)), observed


def test_pairs_combine_forecasts_and_attach_only_published_second_opinions(pairs_and_observed):
    pairs, _ = pairs_and_observed
    nbs = pairs[pairs["model"] == "NBS"]
    assert (nbs["forecast_f"] == nbs["fcst_max_f"]).all()          # max(daytime max, hourly max)
    assert nbs["second_opinion_f"].notna().all()                    # GFS run 6 h older was already public
    assert pairs.loc[pairs["model"] == "GFS", "second_opinion_f"].isna().all()
    too_fresh = attach_second_opinion(pairs.drop(columns="second_opinion_f"), min_age_hours=7)
    assert too_fresh.loc[too_fresh["model"] == "NBS", "second_opinion_f"].isna().all()


def test_rolling_validation_beats_baselines_on_synthetic_data(pairs_and_observed):
    pairs, observed = pairs_and_observed
    specs = {"empirical_gfs": {"family": "empirical", "use_second_opinion": True}}
    scores = rolling_validation(pairs, observed, "2025-12-01", leads=(24,), months=(12,), specs=specs)
    assert scores["target_date"].nunique() == 31
    assert (scores["n_train"] > 200).all()
    table = summarise(scores).droplevel(0)
    assert table.loc["empirical_gfs", "rps"] < table.loc["naive_sd3", "rps"] < table.loc["climatology", "rps"]
    assert table.loc["empirical_gfs", "bin_brier"] < table.loc["climatology", "bin_brier"]


def test_predict_target_uses_latest_run_and_removes_bias(pairs_and_observed):
    pairs, _ = pairs_and_observed
    live = pairs[pairs["target_date"] <= "2025-12-20"].copy()
    live.loc[live["target_date"] >= "2025-12-18", "observed_f"] = np.nan  # not verified yet
    when = pd.Timestamp("2025-12-20 02:00Z")
    result = predict_target(live.drop(columns="opinion_lav_f"), "2025-12-20", decision_utc=when)
    run = result["run"]
    assert result["train_last_day"] < pd.Timestamp("2025-12-19")
    assert result["distribution"].mean > run["forecast_f"]           # the 1 F cold bias is corrected
    conditioned = predict_target(live, "2025-12-20", observed_max_so_far=run["forecast_f"] + 3, decision_utc=when)
    assert conditioned["distribution"].temps.min() == run["forecast_f"] + 3
    with pytest.raises(ValueError):
        predict_target(live, "2026-06-01", decision_utc=when)
    with pytest.raises(ValueError, match="src.build_dataset"):     # a pairs table from before the covariates existed
        predict_target(live.drop(columns="opinion_lav_f"), "2025-12-20", FITTED_SPECS["lamp_obs"], decision_utc=when)


def test_settlement_check_and_event_ticker():
    markets = pd.DataFrame({"event_ticker": ["E1", "E1"], "target_date": pd.to_datetime(["2026-11-30"] * 2),
                            "ticker": ["a", "b"], "result": ["yes", "no"], "expiration_value": [58.0, 58.0]})
    observed = pd.DataFrame({"date": pd.to_datetime(["2026-11-30"]), "high_f": [58.0]})
    assert settlement_check(markets, observed)["diff_f"].iloc[0] == 0
    assert kalshi_event_ticker("KXHIGHNY", "2026-12-02") == "KXHIGHNY-26DEC02"
