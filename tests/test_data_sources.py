import numpy as np
import pandas as pd
import pytest

from src import data_sources as ds


class FakeResponse:
    def __init__(self, status_code=200, payload=None, text="", headers=None):
        self.status_code, self._payload, self.text, self.headers = status_code, payload, text, headers or {}

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise ds.requests.HTTPError(str(self.status_code))


class FakeSession:
    def __init__(self, responses):
        self.responses, self.calls, self.headers = list(responses), 0, {}

    def get(self, url, params=None, timeout=None):
        self.calls += 1
        return self.responses.pop(0)


def test_get_with_retry_backs_off_on_rate_limit():
    session = FakeSession([FakeResponse(429), FakeResponse(503), FakeResponse(200, {"ok": True})])
    waits = []
    response = ds.get_with_retry("https://example.test", session=session, sleep=waits.append)
    assert response.json() == {"ok": True}
    assert session.calls == 3 and waits == [4.0, 8.0]


def test_get_with_retry_gives_up():
    session = FakeSession([FakeResponse(429)] * 3)
    with pytest.raises(RuntimeError):
        ds.get_with_retry("https://example.test", session=session, max_tries=3, sleep=lambda s: None)


def test_parse_iem_cli_skips_missing_and_keeps_integers():
    payload = {"results": [
        {"station": "KNYC", "valid": "2025-12-01", "high": 44, "low": 31, "high_time": "217 PM", "product": "p1"},
        {"station": "KNYC", "valid": "2025-12-02", "high": "M", "low": "M", "high_time": "M", "product": "p2"},
    ]}
    frame = ds.parse_iem_cli(payload)
    assert len(frame) == 1
    assert frame.iloc[0]["date"] == pd.Timestamp("2025-12-01") and frame.iloc[0]["high_f"] == 44


def _mos_rows(model, runtime, rows, max_col):
    frame = pd.DataFrame(rows, columns=["ftime", "tmp", max_col, "xnd"])
    frame["ftime"] = pd.to_datetime(frame["ftime"])
    frame.insert(0, "runtime", pd.Timestamp(runtime))
    frame.insert(0, "model", model)
    return frame


def test_mos_daily_high_assigns_daytime_max_to_the_local_day():
    raw = _mos_rows("NBS", "2025-12-09 00:00", [
        ("2025-12-09 06:00", 40, None, None),   # 1 AM EST on the 9th
        ("2025-12-09 12:00", 33, 32, 1),        # 12Z value is the overnight MIN -> ignored
        ("2025-12-09 18:00", 41, None, None),
        ("2025-12-10 00:00", 39, 43, 2),        # 00Z value is the 9th's daytime MAX
        ("2025-12-10 03:00", 37, None, None),   # 10 PM EST, still the 9th
        ("2025-12-10 06:00", 36, None, None),   # 1 AM EST on the 10th
    ], "txn")
    daily = ds.mos_daily_high_forecasts(raw).set_index("target_date")
    day = daily.loc[pd.Timestamp("2025-12-09")]
    assert day["fcst_max_f"] == 43 and day["fcst_spread_f"] == 2
    assert day["fcst_hourly_max_f"] == 41 and day["n_hours"] == 5
    assert day["lead_hours"] == 24
    assert np.isnan(daily.loc[pd.Timestamp("2025-12-10"), "fcst_max_f"])


def test_mos_daily_high_reads_gfs_max_column_and_drops_duplicates():
    raw = _mos_rows("GFS", "2025-12-09 00:00", [("2025-12-10 00:00", 39, 44, None)], "n_x")
    daily = ds.mos_daily_high_forecasts(pd.concat([raw, raw]))
    assert len(daily) == 1 and daily.iloc[0]["fcst_max_f"] == 44 and daily.iloc[0]["n_hours"] == 1


def test_kalshi_bin_bounds_follow_contract_wording():
    assert ds.kalshi_bin_bounds("greater", 55, None) == (56, np.inf)   # "greater than 55" = 56 or above
    assert ds.kalshi_bin_bounds("less", None, 48) == (-np.inf, 47)     # "less than 48" = 47 or below
    assert ds.kalshi_bin_bounds("between", 54, 55) == (54, 55)
    with pytest.raises(ValueError):
        ds.kalshi_bin_bounds("functional", 1, 2)


def _market(ticker, strike_type, floor, cap, result="", value=""):
    return {"event_ticker": "KXHIGHNY-26NOV30", "ticker": ticker, "strike_type": strike_type, "floor_strike": floor,
            "cap_strike": cap, "yes_sub_title": ticker, "status": "finalized", "result": result,
            "expiration_value": value, "yes_bid_dollars": "0.10", "yes_ask_dollars": "0.12",
            "last_price_dollars": "0.11", "volume_fp": "5.00"}


def test_parse_kalshi_markets_and_settlements():
    markets = ds.parse_kalshi_markets([
        _market("T64", "greater", 64, None, "no", "58.00"),
        _market("B57.5", "between", 57, 58, "yes", "58.00"),
        _market("T57", "less", None, 57, "no", "58.00"),
    ])
    assert markets["target_date"].iloc[0] == pd.Timestamp("2026-11-30")
    assert list(markets["ticker"]) == ["T57", "B57.5", "T64"]  # sorted by lower bound
    assert markets["yes_ask"].iloc[0] == pytest.approx(0.12)
    settled = ds.kalshi_settlements(markets)
    assert settled.iloc[0]["settled_high_f"] == 58 and settled.iloc[0]["winning_ticker"] == "B57.5"


def test_compare_observation_sources_rounds_ghcn():
    cli = pd.DataFrame({"date": pd.to_datetime(["2025-01-01", "2025-01-02"]), "high_f": [51.0, 40.0]})
    ghcn = pd.DataFrame({"date": pd.to_datetime(["2025-01-01", "2025-01-02"]), "tmax_f": [51.08, 41.0]})
    assert list(ds.compare_observation_sources(cli, ghcn)["diff_f"]) == [0.0, -1.0]


def test_append_forecast_snapshot_accumulates(tmp_path):
    forecast = pd.DataFrame({"date": pd.to_datetime(["2025-12-02"]), "forecast_high_f": [45.0]})
    path = tmp_path / "log.csv"
    ds.append_forecast_snapshot(forecast, path, "nws", pd.Timestamp("2025-12-01T15:00Z"))
    log = ds.append_forecast_snapshot(forecast, path, "nws", pd.Timestamp("2025-12-01T21:00Z"))
    assert len(log) == 2 and log["retrieved_at_utc"].nunique() == 2
