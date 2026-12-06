"""The default betting model is lamp_obs, an override is honoured, and nothing falls back silently."""
import importlib
from pathlib import Path

import pandas as pd
import pytest

from src import config, daily_bet as db, predict


@pytest.fixture
def reloaded_config(monkeypatch):
    """Reload ``src.config`` without a private ``.env``; restore it afterwards."""
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)

    def reload(value=None):
        if value is None:
            monkeypatch.delenv("BET_MODEL", raising=False)
        else:
            monkeypatch.setenv("BET_MODEL", value)
        return importlib.reload(config).BET_MODEL

    yield reload
    monkeypatch.undo()
    importlib.reload(config)


def test_lamp_obs_is_the_default_and_the_environment_overrides_it(reloaded_config):
    assert reloaded_config() == config.DEFAULT_BET_MODEL == "lamp_obs"
    assert reloaded_config("empirical_gfs") == "empirical_gfs"
    assert reloaded_config(" lamp_obs ") == "lamp_obs"
    example = (Path(__file__).resolve().parents[1] / ".env.example").read_text(encoding="utf-8")
    assert "\nBET_MODEL=lamp_obs\n" in example


def test_both_models_stay_available_and_a_wrong_name_is_an_error(monkeypatch):
    assert set(db.BET_MODELS) == {"lamp_obs", "empirical_gfs"} and config.DEFAULT_BET_MODEL in db.BET_MODELS
    for name in ("", "typo", "LAMP_OBS"):
        monkeypatch.setattr(db, "BET_MODEL", name)
        with pytest.raises(ValueError, match="BET_MODEL must be one of"):
            db.bet_model()


def _runs(*hours):
    stamps = [pd.Timestamp("2026-12-08") + pd.Timedelta(hours=h) for h in hours]
    return pd.DataFrame({"model": "NBS", "runtime_utc": stamps, "target_date": pd.Timestamp("2026-12-09"), "forecast_f": 44.0})


def test_live_lamp_obs_refuses_a_history_older_than_the_run_it_uses():
    now = pd.Timestamp("2026-12-08 21:00Z")
    live = _runs(6, 12, 18)  # the stored runs plus the 18Z run from the live request
    db.check_expanded_history(_runs(6, 12, 18), live, now)  # built after the 18Z run: fine
    with pytest.raises(ValueError, match="lamp_obs inputs are stale.*12-08 18Z.*build_dataset --expanded"):
        db.check_expanded_history(_runs(6, 12), live, now)
    # No run is old enough to use yet: predict_target reports that, this check stays silent.
    db.check_expanded_history(_runs(6), _runs(20), now)


def test_live_lamp_obs_stops_when_the_readings_cannot_be_refreshed(monkeypatch):
    def offline(*args, **kwargs):
        raise OSError("network down")

    monkeypatch.setattr(predict.ds, "fetch_iem_asos", offline)
    stored = pd.DataFrame({"valid_utc": pd.to_datetime(["2026-12-08 20:51"]), "temp_f": [40.0]})
    assert predict.refresh_hourly_obs(stored).equals(stored)  # research scripts keep going on stored readings
    with pytest.raises(RuntimeError, match="could not be refreshed"):
        predict.refresh_hourly_obs(stored, required=True)
    monkeypatch.setattr(db, "fetch_live_runs", lambda: [])
    monkeypatch.setattr(db, "load_observed", lambda: pd.DataFrame())
    pairs = _runs(6, 12, 18).assign(**{name: 0.0 for name in db.FITTED_SPECS["lamp_obs"]["covariates"]})
    with pytest.raises(RuntimeError, match="could not be refreshed"):
        db.live_bet_forecast_rows(pairs, "lamp_obs")


def test_a_proposal_cannot_be_written_without_its_model_name():
    with pytest.raises(KeyError, match="model_name"):
        db.rationale({"bet": {"win_prob": 0.6, "side": "YES"}, "run": {}, "distribution": None}, None)
