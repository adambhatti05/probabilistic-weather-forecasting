import numpy as np
import pandas as pd
import pytest

from src import data_sources as ds
from src import kalshi_history as kh


def _markets(result=("no", "yes", "no")):
    return pd.DataFrame({
        "event_ticker": "KXHIGHNY-25DEC10", "target_date": pd.Timestamp("2025-12-10"),
        "ticker": ["T40", "B40.5", "T41"], "low_f": [-np.inf, 40.0, 42.0], "high_f": [39.0, 41.0, np.inf],
        "label": ["39 or below", "40 to 41", "42 or above"], "result": list(result),
        "open_time": "2025-12-09T15:00:00Z", "close_time": "2025-12-11T04:59:00Z",
    })


def test_parse_candles_reads_live_and_archived_field_names():
    live = {"end_period_ts": 1795104000, "yes_bid": {"close_dollars": "0.3400"}, "yes_ask": {"close_dollars": "0.3500"},
            "price": {"close_dollars": "0.3400"}, "volume_fp": "219.63", "open_interest_fp": "195.84"}
    archived = {"end_period_ts": 1765296000, "yes_bid": {"close": "0.0300"}, "yes_ask": {"close": "0.0400"},
                "price": {"close": None}, "volume": "0.00", "open_interest": "0.00"}
    frame = ds.parse_kalshi_candles("X", [live, archived])
    assert list(frame["yes_bid"]) == [0.34, 0.03] and list(frame["yes_ask"]) == [0.35, 0.04]
    assert frame["end_utc"].iloc[1] == pd.Timestamp("2025-12-09 16:00:00")
    assert np.isnan(frame["last_price"].iloc[1]) and frame["volume"].iloc[0] == pytest.approx(219.63)
    assert ds.parse_kalshi_candles("X", []).empty


def test_decision_times_are_relative_to_the_target_day():
    assert kh.decision_time_utc("2025-12-10", "D-1 16:00") == pd.Timestamp("2025-12-09 21:00")  # 16:00 EST = 21:00 UTC
    assert kh.decision_time_utc("2025-12-10", "D 10:00") == pd.Timestamp("2025-12-10 15:00")
    hours = list(kh.DECISION_TIMES.values())
    assert hours == sorted(hours)


def test_quote_snapshot_never_uses_a_later_candle():
    candles = pd.DataFrame({
        "ticker": "B40.5",
        "end_utc": pd.to_datetime(["2025-12-09 16:00", "2025-12-09 19:00", "2025-12-09 22:00"]),
        "yes_bid": [0.30, 0.40, 0.90], "yes_ask": [0.34, 0.44, 0.94], "last_price": np.nan, "volume": [1.0, 2.0, 4.0],
        "open_interest": 0.0,
    })
    quotes = kh.quotes_at_decision_times(_markets(), candles).set_index("decision")
    # 16:00 EST = 21:00 UTC: the 19:00 UTC candle is the newest one that had closed; the 22:00 one is the future.
    assert quotes.loc["D-1 16:00", "yes_ask"] == pytest.approx(0.44)
    assert quotes.loc["D-1 16:00", "quote_age_hours"] == pytest.approx(2)
    assert quotes.loc["D-1 16:00", "volume_so_far"] == pytest.approx(3)
    assert quotes.loc["D-1 11:00", "yes_bid"] == pytest.approx(0.30)
    assert quotes.loc["D-1 22:00", "yes_bid"] == pytest.approx(0.90)
    assert set(quotes["ticker"]) == {"B40.5"}  # markets without candles produce no snapshot


def test_no_snapshot_before_the_first_candle():
    candles = pd.DataFrame({"ticker": ["B40.5"], "end_utc": pd.to_datetime(["2025-12-10 12:00"]), "yes_bid": [0.3],
                            "yes_ask": [0.4], "last_price": [np.nan], "volume": [0.0], "open_interest": [0.0]})
    quotes = kh.quotes_at_decision_times(_markets(), candles)
    assert list(quotes["decision"]) == ["D 10:00"]


def test_complete_events_need_a_partition_and_one_winner():
    good = _markets()
    two_winners = _markets(("yes", "yes", "no")).assign(event_ticker="E2")
    gap = _markets().assign(event_ticker="E3")
    gap.loc[2, "low_f"] = 43.0
    unsettled = _markets(("", "", "")).assign(event_ticker="E4")
    kept = kh.complete_events(pd.concat([good, two_winners, gap, unsettled], ignore_index=True))
    assert set(kept["event_ticker"]) == {"KXHIGHNY-25DEC10"}
