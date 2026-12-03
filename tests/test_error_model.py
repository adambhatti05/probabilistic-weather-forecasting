import numpy as np
import pandas as pd
import pytest

from src.error_model import FAMILIES, ForecastErrorModel, fit_for_target, select_training


def synthetic(n=3000, bias=1.0, base_sigma=2.0, spread_effect=0.3, second_weight=0.0, seed=0):
    rng = np.random.default_rng(seed)
    forecast = rng.integers(30, 60, n).astype(float)
    spread = rng.integers(1, 5, n).astype(float)
    second = rng.normal(0, 2, n).round()
    sigma = base_sigma * np.exp(spread_effect * (spread - 2))
    observed = np.round(forecast + bias + second_weight * second + sigma * rng.standard_normal(n))
    return forecast, observed, spread, second


def test_normal_fit_recovers_bias_and_spread_dependent_sigma():
    forecast, observed, spread, _ = synthetic()
    model = ForecastErrorModel("normal").fit(forecast, observed, spread)
    assert model.bias == pytest.approx(1.0, abs=0.12)
    assert float(model.sigma(2.0)) == pytest.approx(2.0, abs=0.12)
    assert model.spread_coef == pytest.approx(0.3, abs=0.05)
    assert float(model.sigma(4.0)) > float(model.sigma(1.0))


def test_second_opinion_weight_is_recovered_and_shifts_the_mean():
    forecast, observed, spread, second = synthetic(second_weight=0.4, seed=1)
    model = ForecastErrorModel("normal", use_second_opinion=True).fit(forecast, observed, spread, second_opinion_f=second)
    assert model.second_opinion_coef == pytest.approx(0.4, abs=0.05)
    assert model.predict(45, 2, 3).mean - model.predict(45, 2, 0).mean == pytest.approx(3 * model.second_opinion_coef, abs=1e-6)
    assert model.predict(45, 2, np.nan).mean == pytest.approx(model.predict(45, 2, 0).mean)


@pytest.mark.parametrize("family", FAMILIES)
def test_every_family_gives_a_proper_distribution(family):
    forecast, observed, spread, _ = synthetic(n=400, seed=2)
    dist = ForecastErrorModel(family).fit(forecast, observed, spread).predict(45, 2)
    assert dist.probs.sum() == pytest.approx(1.0)
    assert dist.mean == pytest.approx(46.0, abs=0.5)
    assert dist.std == pytest.approx(2.0, abs=0.4)


def test_empirical_family_reproduces_skew_that_normal_cannot():
    rng = np.random.default_rng(3)
    forecast = np.full(4000, 40.0)
    observed = np.round(forecast + rng.exponential(2.0, 4000))  # errors are never negative
    empirical = ForecastErrorModel("empirical", use_spread=False).fit(forecast, observed).predict(40)
    normal = ForecastErrorModel("normal", use_spread=False).fit(forecast, observed).predict(40)
    assert empirical.prob_between(high_f=38) < 0.02 < normal.prob_between(high_f=38)
    assert empirical.std == pytest.approx(np.std(observed - forecast), rel=0.1)  # smoothing must not inflate the spread


def test_missing_spread_falls_back_to_training_median():
    forecast, observed, spread, _ = synthetic(n=400, seed=4)
    model = ForecastErrorModel("normal").fit(forecast, observed, spread)
    assert model.predict(45, np.nan).std == pytest.approx(model.predict(45, model.default_spread).std)
    assert model.predict(45, None).std == pytest.approx(model.predict(45, model.default_spread).std)


def test_fit_rejects_tiny_samples_and_unknown_family():
    with pytest.raises(ValueError):
        ForecastErrorModel("normal").fit(np.arange(5.0), np.arange(5.0))
    with pytest.raises(ValueError):
        ForecastErrorModel("cauchy")
    with pytest.raises(RuntimeError):
        ForecastErrorModel("normal").predict(45)


def _pairs():
    dates = pd.date_range("2022-01-01", "2025-12-31", freq="D")
    rng = np.random.default_rng(5)
    frames = []
    for lead in (23, 24, 36):
        forecast = rng.integers(20, 90, len(dates)).astype(float)
        frames.append(pd.DataFrame({"target_date": dates, "lead_hours": lead, "forecast_f": forecast,
                                    "observed_f": forecast + rng.integers(-3, 4, len(dates)), "spread_f": 2.0}))
    return pd.concat(frames, ignore_index=True)


def test_select_training_never_looks_ahead_and_stays_in_season():
    pairs = _pairs()
    train = select_training(pairs, as_of="2025-12-10", target_date="2025-12-11", lead_hours=24)
    assert train["target_date"].max() == pd.Timestamp("2025-12-09")  # strictly before the issue date
    assert set(train["lead_hours"]) == {23, 24}                      # one-hour tolerance, 36h excluded
    assert set(train["target_date"].dt.month) <= {10, 11, 12, 1}     # within 45 days of Dec 11
    assert train["target_date"].min() >= pd.Timestamp("2020-12-10")


def test_select_training_wraps_around_new_year():
    train = select_training(_pairs(), as_of="2025-01-05", target_date="2025-01-05", lead_hours=24, season_window_days=20)
    assert {12, 1} <= set(train["target_date"].dt.month) <= {12, 1}


def test_fit_for_target_runs_on_selected_history():
    model = fit_for_target(_pairs(), "2025-12-10", "2025-12-11", 24, family="normal", recency_half_life_days=365)
    assert model.n_train > 200 and abs(model.bias) < 0.5


def test_training_excludes_unpublished_reports_and_delayed_corrections():
    pairs = pd.DataFrame({"target_date": pd.to_datetime(["2026-12-02", "2026-12-01", "2026-11-30", "2026-11-29"]),
                          "forecast_f": 42., "observed_f": 43., "lead_hours": 30,
                          "verification_utc": pd.to_datetime(["2026-12-03 07:15", None, "2026-12-04 12:00", None])})
    train = select_training(pairs, "2026-12-03", known_at_utc=pd.Timestamp("2026-12-03 07:00"))
    assert set(train.target_date.dt.day) == {1, 29}
