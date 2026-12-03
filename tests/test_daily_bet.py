import numpy as np
import pandas as pd
import pytest

from src import daily_bet as db
from src.betting import Strategy
from src.build_dataset import COVARIATE_COLUMNS

PROPOSAL = {
    "mode": "official", "status": "proposed", "proposed_at_utc": "2026-12-08T21:00:00Z", "email_sent_at_et": "",
    "event_ticker": "KXHIGHNY-26DEC09", "target_date": "2026-12-09", "market_ticker": "KXHIGHNY-26DEC09-B40.5",
    "contract_url": "https://kalshi.com/markets/kxhighny/highest-temperature-in-nyc/kxhighny-26dec09",
    "question": "Will the maximum temperature be 40-41° on Dec 9, 2026? Rule: ...", "side": "NO", "entry_price": 0.60,
    "stake": 90.0, "win_prob": 0.70, "model_prob_yes": 0.25, "market_prob_yes": 0.40, "edge": 0.10,
    "expected_profit": 15.0, "payout_if_win": 150.0, "forced": False, "nbm_run_utc": "2026-12-08T18:00Z",
    "lead_hours": 30, "nbm_forecast_f": 44.0, "model_mean_f": 44.9, "model_sd_f": 2.1, "rationale": "because", "strategy": "test",
}


def test_contract_url_is_the_canonical_event_page():
    assert db.contract_url("KXHIGHNY", "KXHIGHNY-26DEC09") == PROPOSAL["contract_url"]


def test_calendar_helpers():
    assert db.default_target(pd.Timestamp("2026-12-08 16:00", tz="America/New_York")) == pd.Timestamp("2026-12-09")
    assert db.default_target(pd.Timestamp("2026-12-08 08:00", tz="America/New_York")) == pd.Timestamp("2026-12-08")
    assert db.events_left(pd.Timestamp("2026-12-20"), "2026-12-20") == 1
    assert db.events_left(pd.Timestamp("2026-12-07"), "2026-12-20") == 14
    assert db.events_left(pd.Timestamp("2026-12-22"), "2026-12-20") == 0
    now = pd.Timestamp("2026-12-03 16:00", tz="America/New_York")
    assert any("opens" in p for p in db.window_problems(pd.Timestamp("2026-12-04"), now))
    inside = pd.Timestamp("2026-12-10 16:00", tz="America/New_York")
    assert db.window_problems(pd.Timestamp("2026-12-11"), inside) == []
    assert any("settles after" in p for p in db.window_problems(pd.Timestamp("2026-12-21"), pd.Timestamp("2026-12-20 16:00", tz="America/New_York")))


def test_email_draft_contains_every_item_the_course_asks_for():
    text = db.email_draft(PROPOSAL, 2, 5, rehearsal=False)
    for needle in ("screenshot", PROPOSAL["contract_url"], PROPOSAL["question"], "Side: NO", "$0.60", "$90", "70%", "bet 2 of 5"):
        assert needle in text
    assert "REHEARSAL" not in text
    assert "REHEARSAL - DO NOT SEND" in db.email_draft(PROPOSAL, 1, 5, rehearsal=True)


def test_record_enforces_one_bet_per_event_five_bets_and_the_cap(tmp_path):
    strategy = Strategy()
    log = db.load_bet_log(tmp_path / "bet_log.csv")
    assert log.empty and list(log.columns) == db.BET_LOG_COLUMNS
    log = db.record_bet(log, PROPOSAL, strategy, sent_at="2026-12-08 16:05", price=0.62)
    row = log.iloc[0]
    assert row["bet_no"] == 1 and row["status"] == "placed" and row["entry_price"] == 0.62
    assert row["expected_profit"] == pytest.approx(90 * 0.70 / 0.62 - 90, abs=0.01)   # recomputed at the real price
    with pytest.raises(ValueError, match="one bet per event"):
        db.record_bet(log, PROPOSAL, strategy)
    with pytest.raises(ValueError, match="at most"):
        db.record_bet(log, {**PROPOSAL, "event_ticker": "X"}, strategy, stake=250)
    for i in range(4):
        log = db.record_bet(log, {**PROPOSAL, "event_ticker": f"E{i}"}, strategy)
    assert list(log["bet_no"]) == [1, 2, 3, 4, 5]
    with pytest.raises(ValueError, match="already in the log"):
        db.record_bet(log, {**PROPOSAL, "event_ticker": "E9"}, strategy)
    db.save_bet_log(log, tmp_path / "bet_log.csv")
    assert len(db.load_bet_log(tmp_path / "bet_log.csv")) == 5


def test_settle_fills_profit_and_brier_for_both_sides():
    strategy = Strategy()
    log = db.record_bet(db.load_bet_log("does-not-exist.csv"), PROPOSAL, strategy)
    log = db.record_bet(log, {**PROPOSAL, "event_ticker": "E2", "market_ticker": "M2", "side": "YES", "entry_price": 0.25,
                              "stake": 50.0, "win_prob": 0.4}, strategy)
    log = db.record_bet(log, {**PROPOSAL, "event_ticker": "E3", "market_ticker": "M3"}, strategy)
    markets = pd.DataFrame({"ticker": [PROPOSAL["market_ticker"], "M2", "M3"], "result": ["no", "no", ""],
                            "expiration_value": [44.0, 50.0, np.nan]})
    settled = db.settle_log(log, markets)
    no_bet, yes_bet, open_bet = settled.iloc[0], settled.iloc[1], settled.iloc[2]
    assert bool(no_bet["won"]) and no_bet["profit"] == pytest.approx(90 / 0.60 - 90) and no_bet["brier_term"] == pytest.approx(0.09)
    assert not bool(yes_bet["won"]) and yes_bet["profit"] == pytest.approx(-50) and yes_bet["brier_term"] == pytest.approx(0.16)
    assert pd.isna(open_bet["profit"])
    assert "Bets placed: 3 of 5; settled: 2" in db.log_summary(settled, strategy)


def test_analyse_event_end_to_end_offline():
    rng = np.random.default_rng(3)
    days = pd.date_range("2022-11-01", "2026-12-08", freq="D")
    observed = np.round(45 + rng.normal(0, 6, len(days)))
    forecast = np.round(observed - 1 + rng.normal(0, 2, len(days)))
    pairs = pd.DataFrame({"model": "NBS", "runtime_utc": days - pd.Timedelta(hours=6), "target_date": days, "lead_hours": 30,
                          "forecast_f": forecast, "fcst_max_f": forecast, "fcst_hourly_max_f": forecast - 2, "spread_f": 2.0,
                          "n_hours": 8, "observed_f": observed, "second_opinion_f": 0.0})
    pairs = pairs.assign(**{column: np.nan for column in COVARIATE_COLUMNS if column not in pairs})
    target = pd.Timestamp("2026-12-09")
    pairs = pd.concat([pairs, pd.DataFrame([{**pairs.iloc[-1].to_dict(), "runtime_utc": pd.Timestamp("2026-12-08 18:00"),
                                             "target_date": target, "forecast_f": 44.0, "fcst_max_f": 44.0, "observed_f": np.nan}])],
                      ignore_index=True)
    lows, highs = [-np.inf, 42.0, 44.0, 46.0, 48.0, 50.0], [41.0, 43.0, 45.0, 47.0, 49.0, np.inf]
    markets = pd.DataFrame({"event_ticker": "KXHIGHNY-26DEC09", "ticker": [f"M{i}" for i in range(6)], "low_f": lows, "high_f": highs,
                            "label": [f"bin {i}" for i in range(6)], "status": "active",
                            "yes_bid": [0.04, 0.10, 0.18, 0.38, 0.18, 0.04], "yes_ask": [0.06, 0.12, 0.20, 0.40, 0.20, 0.06],
                            "yes_ask_size": 100.0, "title": "Will the maximum temperature be X?", "rules_primary": "If ..."})
    strategy = Strategy(market_weight=0.0, min_edge=0.05)
    analysis = db.analyse_event(pairs, markets, target, strategy)
    assert analysis["table"]["model_prob"].sum() == pytest.approx(1)
    assert analysis["bet"] is not None and not analysis["forced"]
    record = db.proposal_record(analysis, strategy, "test", markets, "rehearsal")
    assert record["side"] in ("YES", "NO") and 0 < record["stake"] <= 200 and 0 < record["entry_price"] < 1
    assert record["expected_profit"] == pytest.approx(record["stake"] * record["win_prob"] / record["entry_price"] - record["stake"], abs=0.05)
    # The model saw a forecast of 44 that runs 1 F cold: it should like the 44-45 bin more than the market's favourite 46-47.
    table = analysis["table"].set_index("ticker")
    assert table.loc["M2", "model_prob"] > table.loc["M3", "model_prob"]
    assert db.analyse_event(pairs, markets, target, Strategy(market_weight=1.0))["bet"] is None
