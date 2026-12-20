import json

import numpy as np
import pandas as pd
import pytest

from src import daily_bet as db
from src.betting import Strategy
from src.build_dataset import COVARIATE_COLUMNS

PROPOSAL = {
    "quote_source": "live snapshot", "decision_utc": "2026-12-08T21:00:00Z", "quote_at_utc": "2026-12-08T21:00:00Z",
    "close_time": "2026-12-10T04:59:00Z", "settlement_utc": "2026-12-10T15:00:00Z",
    "mode": "official", "status": "proposed", "proposed_at_utc": "2026-12-08T21:00:00Z", "email_sent_at_et": "",
    "event_ticker": "KXHIGHNY-26DEC09", "target_date": "2026-12-09", "market_ticker": "KXHIGHNY-26DEC09-B40.5",
    "contract_url": "https://kalshi.com/markets/kxhighny/highest-temperature-in-nyc/kxhighny-26dec09",
    "question": "Will the maximum temperature be 40-41° on Dec 9, 2026? Rule: ...", "side": "NO", "entry_price": 0.60,
    "stake": 90.0, "win_prob": 0.70, "model_prob_yes": 0.25, "market_prob_yes": 0.40, "edge": 0.10,
    "expected_profit": 15.0, "payout_if_win": 150.0, "forced": False, "nbm_run_utc": "2026-12-08T18:00Z",
    "lead_hours": 30, "nbm_forecast_f": 44.0, "model_mean_f": 44.9, "model_sd_f": 2.1, "rationale": "because", "strategy": "test",
}


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    monkeypatch.setattr(db, "utc_now", lambda: pd.Timestamp("2026-12-09 01:00Z"))
    monkeypatch.setattr(db, "BET_MODEL", "empirical_gfs")  # a private .env must not change the tests


def test_contract_url_is_the_canonical_event_page():
    assert db.contract_url("KXHIGHNY", "KXHIGHNY-26DEC09") == PROPOSAL["contract_url"]


def test_calendar_helpers():
    assert db.default_target(pd.Timestamp("2026-12-08 16:00", tz="America/New_York")) == pd.Timestamp("2026-12-09")
    assert db.default_target(pd.Timestamp("2026-12-08 08:00", tz="America/New_York")) == pd.Timestamp("2026-12-08")
    assert db.events_left(pd.Timestamp("2026-12-20"), "2026-12-20") == 1
    assert db.events_left(pd.Timestamp("2026-12-07"), "2026-12-20") == 14
    assert db.events_left(pd.Timestamp("2026-12-22"), "2026-12-20") == 0
    now = pd.Timestamp("2026-12-03 16:00", tz="America/New_York")
    assert db.window_problems(pd.Timestamp("2026-12-04"), now) == []
    inside = pd.Timestamp("2026-12-10 16:00", tz="America/New_York")
    assert db.window_problems(pd.Timestamp("2026-12-11"), inside) == []
    assert any("settles after" in p for p in db.window_problems(pd.Timestamp("2026-12-21"), pd.Timestamp("2026-12-20 16:00", tz="America/New_York"), pd.Timestamp("2026-12-22 05:00Z")))


def test_email_draft_contains_every_item_the_course_asks_for():
    text = db.email_draft(PROPOSAL, 2, 5, rehearsal=False)
    for needle in ("screenshot", PROPOSAL["contract_url"], PROPOSAL["question"], "Side: NO", "$0.60", "$90", "70.00%", "bet 2 of 5"):
        assert needle in text
    assert "REHEARSAL" not in text
    assert "REHEARSAL - DO NOT SEND" in db.email_draft(PROPOSAL, 1, 5, rehearsal=True)


def test_record_enforces_one_bet_per_event_five_bets_and_the_cap(tmp_path):
    strategy = Strategy()
    log = db.load_bet_log(tmp_path / "bet_log.csv")
    assert log.empty and list(log.columns) == db.BET_LOG_COLUMNS
    sent = "2026-12-08 16:05:00"
    log = db.record_bet(log, PROPOSAL, strategy, sent_at=sent, price=0.60)
    row = log.iloc[0]
    assert row["bet_no"] == 1 and row["status"] == "placed"
    assert row["expected_profit"] == pytest.approx(90 * 0.70 / 0.60 - 90, abs=0.01)
    with pytest.raises(ValueError, match="one bet per event"):
        db.record_bet(log, PROPOSAL, strategy, sent_at=sent)
    for i in range(10, 14):
        event = f"KXHIGHNY-26DEC{i}"
        prop = {**PROPOSAL, "event_ticker": event, "market_ticker": event + "-B40.5", "target_date": f"2026-12-{i}"}
        with pytest.raises(ValueError, match="at most"):
            db.record_bet(log, {**prop, "stake": 250}, strategy, sent_at=sent)
        log = db.record_bet(log, prop, strategy, sent_at=sent)
    assert list(log["bet_no"]) == [1, 2, 3, 4, 5]
    with pytest.raises(ValueError, match="already in the log"):
        db.record_bet(log, PROPOSAL, strategy, sent_at=sent)
    db.save_bet_log(log, tmp_path / "bet_log.csv")
    assert len(db.load_bet_log(tmp_path / "bet_log.csv")) == 5


def test_settle_fills_profit_and_brier_for_both_sides():
    log = pd.DataFrame([{**PROPOSAL, "status": "placed", "market_ticker": name, "side": side, "stake": stake,
                         "entry_price": price, "win_prob": q, "result": None}
                        for name, side, stake, price, q in [(PROPOSAL["market_ticker"], "NO", 90, .6, .7),
                                                             ("M2", "YES", 50, .25, .4), ("M3", "NO", 90, .6, .7)]],
                       columns=db.BET_LOG_COLUMNS)
    markets = pd.DataFrame({"ticker": [PROPOSAL["market_ticker"], "M2", "M3"], "result": ["no", "no", ""],
                            "expiration_value": [44.0, 50.0, np.nan]})
    settled = db.settle_log(log, markets)
    no_bet, yes_bet, open_bet = settled.iloc[0], settled.iloc[1], settled.iloc[2]
    assert bool(no_bet["won"]) and no_bet["profit"] == pytest.approx(90 / 0.60 - 90) and no_bet["brier_term"] == pytest.approx(0.09)
    assert not bool(yes_bet["won"]) and yes_bet["profit"] == pytest.approx(-50) and yes_bet["brier_term"] == pytest.approx(0.16)
    assert pd.isna(open_bet["profit"])
    assert "Bets placed: 3 of 5; settled: 2" in db.log_summary(settled, Strategy())


@pytest.fixture
def weather_and_markets():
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
    markets["ticker"] = markets["event_ticker"] + "-" + markets["ticker"]
    markets["open_time"] = "2026-12-08T15:00:00Z"
    markets["close_time"] = PROPOSAL["close_time"]
    markets["expected_expiration_time"] = PROPOSAL["settlement_utc"]
    markets["quote_at_utc"] = PROPOSAL["quote_at_utc"]
    return pairs, markets, target


def test_analyse_event_end_to_end_offline(weather_and_markets):
    pairs, markets, target = weather_and_markets
    when = pd.Timestamp(PROPOSAL["decision_utc"])
    strategy = Strategy(market_weight=0.0, min_edge=0.05)
    analysis = db.analyse_event(pairs, markets, target, strategy, decision_utc=when)
    assert analysis["table"]["model_prob"].sum() == pytest.approx(1)
    assert analysis["bet"] is not None and not analysis["forced"]
    record = db.proposal_record(analysis, strategy, "test", markets, "rehearsal")
    assert record["side"] in ("YES", "NO") and 0 < record["stake"] <= 200 and 0 < record["entry_price"] < 1
    assert record["expected_profit"] == pytest.approx(record["stake"] * record["win_prob"] / record["entry_price"] - record["stake"], abs=0.05)
    # The model saw a forecast of 44 that runs 1 F cold: it should like the 44-45 bin more than the market's favourite 46-47.
    table = analysis["table"].set_index("ticker")
    assert table.loc["KXHIGHNY-26DEC09-M2", "model_prob"] > table.loc["KXHIGHNY-26DEC09-M3", "model_prob"]
    assert db.analyse_event(pairs, markets, target, Strategy(market_weight=1.0), decision_utc=when)["bet"] is None


@pytest.mark.parametrize("sent,update,error", [
    (None, {}, "sent-at"),
    ("2026-12-08", {}, "clock time"),
    ("2026-12-08 15:59:59", {}, "before the proposal"),
    ("2026-12-09 16:00:00", {}, "in the future"),
    ("2026-12-08 16:05:01", {}, "Stale quote"),
    ("2026-12-08 16:00:00", {"close_time": "2026-12-08T21:00:00Z"}, "trading ended"),
    ("2026-12-08 16:00:00", {"settlement_utc": "2026-12-22T04:59:01Z"}, "settles after"),
    ("2026-12-08 16:00:00", {"settlement_utc": None}, "scheduled|settlement"),
])
def test_invalid_submissions(tmp_path, sent, update, error):
    with pytest.raises(ValueError, match=error):
        db.record_bet(db.load_bet_log(tmp_path / "log.csv"), {**PROPOSAL, **update}, Strategy(), sent_at=sent)


def test_confirmed_course_cutoffs_and_private_settings():
    def problems(when, end):
        return db.window_problems(pd.Timestamp("2026-12-21"), pd.Timestamp(when, tz="America/New_York"), pd.Timestamp(end))
    assert problems("2026-12-02 00:00", "2026-12-22 04:59Z") == []
    assert any("opens" in p for p in problems("2026-12-01 23:59:59", "2026-12-22 04:59Z"))
    assert any("settles after" in p for p in problems("2026-12-02 14:00", "2026-12-22 04:59:01Z"))
    assert not any("email cutoff" in p for p in problems("2026-12-22 08:30", "2026-12-22 04:59Z"))
    assert any("email cutoff" in p for p in problems("2026-12-22 08:30:01", "2026-12-22 04:59Z"))
    for settings in (dict(bankroll=2000), dict(max_stake=201), dict(total_bets=6)):
        with pytest.raises(ValueError, match="Course rules"):
            db.check_strategy(Strategy(**settings))


@pytest.mark.parametrize("col,value", [("quote_at_utc", "2026-12-08 20:54Z"), ("quote_at_utc", "2026-12-08 21:01Z"),
                                       ("yes_bid", .8), ("yes_ask", np.nan), ("yes_bid", -.01), ("no_ask", .5),
                                       ("ticker", "WRONG"), ("rules_primary", ""), ("status", "finalized")])
def test_invalid_market_books_cannot_generate_drafts(weather_and_markets, col, value):
    _, markets, target = weather_and_markets
    markets.loc[0, col] = value
    with pytest.raises(ValueError):
        db.validate_markets(markets, target, pd.Timestamp(PROPOSAL["decision_utc"]))


def test_rehearsal_through_cli_uses_only_fixture_http_and_private_temp_files(weather_and_markets, monkeypatch, tmp_path):
    """Synthetic transport exercise. All contracts, readings and prices in this test are fixture values."""
    import requests
    pairs, markets, target = weather_and_markets
    monkeypatch.chdir(tmp_path)
    processed = tmp_path / "data/processed"
    processed.mkdir(parents=True)
    pairs[pairs.target_date < target].to_csv(processed / "forecast_pairs.csv", index=False)
    pairs.rename(columns={"target_date": "date", "observed_f": "high_f"})[["date", "high_f"]].to_csv(
        processed / "observed_highs.csv", index=False)
    monkeypatch.setattr(db, "BETS_DIR", str(tmp_path / "bets"))
    decision = pd.Timestamp("2026-12-08 21:00Z")
    monkeypatch.setattr(db, "utc_now", lambda: decision)
    visited = []
    api_markets = []
    for m in markets.itertuples():
        kind = "less" if np.isneginf(m.low_f) else "greater" if np.isposinf(m.high_f) else "between"
        api_markets.append(dict(event_ticker=m.event_ticker, ticker=m.ticker, title="Synthetic fixture question",
                                rules_primary="Synthetic fixture rules.", status="active", yes_sub_title=m.label,
                                open_time=m.open_time, close_time=m.close_time, expected_expiration_time=m.expected_expiration_time,
                                strike_type=kind, floor_strike=m.low_f - (kind == "greater"), cap_strike=m.high_f + (kind == "less"),
                                yes_bid_dollars=str(m.yes_bid), yes_ask_dollars=str(m.yes_ask), yes_ask_size_fp="500"))
    def fixture_get(session, url, params, timeout):
        visited.append(url)
        if url.endswith("/mos.json"):
            model = params["model"]
            runtime = "18:00" if model == "NBS" else "12:00"
            data = {"data": [dict(model=model, runtime=f"2026-12-08T{runtime}:00Z",
                                  ftime="2026-12-10T00:00:00Z", tmp=44, txn=44, xnd=2)]}
        else:
            assert url.endswith("/markets") and params["event_ticker"] == "KXHIGHNY-26DEC09"
            data = {"markets": api_markets}
        response = requests.Response()
        response.status_code = 200
        response.headers["Date"] = "Tue, 08 Dec 2026 21:00:00 GMT"
        response._content = json.dumps(data).encode()
        return response
    monkeypatch.setattr(requests.Session, "get", fixture_get)
    (tmp_path / "strategy.local.json").write_text(json.dumps({"market_weight": 0.25}))
    db.main(["--rehearsal", "--date", "2026-12-09"])
    assert len(visited) == 3
    folder = tmp_path / "bets/rehearsal"
    proposal = json.loads((folder / "last_proposal.json").read_text())
    draft = next(folder.glob("email_*.txt")).read_text()
    assert proposal["quote_source"] == "live snapshot"
    assert f'{proposal["win_prob"]:.2%}' in draft and "[REHEARSAL - DO NOT SEND]" in draft
    assert not (folder / "bet_log.csv").exists()
    db.main(["--rehearsal", "--record", "--sent-at", decision.isoformat()])
    api_markets[0].update(result="yes", expiration_value="41")
    for market in api_markets[1:]:
        market.update(result="no", expiration_value="41")
    for market in api_markets:
        market.update(status="finalized", settlement_ts="2026-12-10T15:00:00Z")
    db.main(["--rehearsal", "--settle"])
    row = db.load_bet_log(folder / "bet_log.csv").iloc[0]
    assert row["win_prob"] == proposal["win_prob"]
    assert row["brier_term"] == pytest.approx((proposal["win_prob"] - float(row["won"])) ** 2)
    assert not (tmp_path / "bets/bet_log.csv").exists()


def test_archived_replay_draft_and_manual_log(weather_and_markets, monkeypatch, tmp_path):
    pairs, markets, target = weather_and_markets
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(db, "BETS_DIR", str(tmp_path / "bets"))
    processed = tmp_path / "data/processed"
    processed.mkdir(parents=True)
    pairs.to_csv(processed / "forecast_pairs.csv", index=False)
    markets.assign(result=["no", "no", "yes", "no", "no", "no"], expiration_value=44, status="finalized").to_csv(
        processed / "kalshi_markets_history.csv", index=False)
    markets[["event_ticker", "ticker", "label", "low_f", "high_f", "yes_bid", "yes_ask"]].assign(
        decision="D-1 16:00", target_date=target, decision_utc="2026-12-08 21:00:00",
        quote_utc="2026-12-08 20:00:00").to_csv(processed / "kalshi_quotes.csv", index=False)
    (tmp_path / "strategy.local.json").write_text(json.dumps({"market_weight": .25}))
    db.main(["--rehearsal", "--replay", "--date", str(target.date())])
    folder = tmp_path / "bets/rehearsal"
    proposal = json.loads((folder / "last_proposal.json").read_text())
    assert proposal["quote_source"] == "archived candle" and proposal["win_prob"] > 0
    db.main(["--rehearsal", "--record", "--sent-at", proposal["decision_utc"]])
    db.main(["--rehearsal", "--settle"])
    row = db.load_bet_log(folder / "bet_log.csv").iloc[0]
    assert bool(row["won"]) and row["result"] == "yes"
    assert not (tmp_path / "bets/bet_log.csv").exists()


def test_bet_model_setting_selects_the_expanded_model(weather_and_markets, monkeypatch, tmp_path):
    pairs, markets, target = weather_and_markets
    when = pd.Timestamp(PROPOSAL["decision_utc"])
    strategy = Strategy(market_weight=0.0, min_edge=0.05)
    with pytest.raises(ValueError, match="BET_MODEL must be one of"):
        db.analyse_event(pairs, markets, target, strategy, decision_utc=when, model_name="student_t")
    # Synthetic covariates: LAMP agrees with NBM, the other signals are noise around zero.
    rng = np.random.default_rng(7)
    expanded = pairs.assign(**{column: rng.normal(0, 1, len(pairs)).round(1) for column in COVARIATE_COLUMNS})
    basic = db.analyse_event(expanded, markets, target, strategy, decision_utc=when)
    analysis = db.analyse_event(expanded, markets, target, strategy, decision_utc=when, model_name="lamp_obs")
    assert analysis["table"]["model_prob"].sum() == pytest.approx(1)
    assert basic["model_name"] == "empirical_gfs" and "LAMP" not in db.rationale(basic, strategy)
    record = db.proposal_record(analysis, strategy, "test", markets, "rehearsal")
    assert record["model"] == "lamp_obs" and "LAMP" in record["rationale"]
    # The setting reaches the command line routine and the bet log.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(db, "BETS_DIR", str(tmp_path / "bets"))
    monkeypatch.setattr(db, "BET_MODEL", "lamp_obs")
    processed = tmp_path / "data/processed"
    processed.mkdir(parents=True)
    expanded.to_csv(processed / "forecast_pairs.csv", index=False)
    markets.to_csv(processed / "kalshi_markets_history.csv", index=False)
    markets[["event_ticker", "ticker", "label", "low_f", "high_f", "yes_bid", "yes_ask"]].assign(
        decision="D-1 16:00", target_date=target, decision_utc="2026-12-08 21:00:00",
        quote_utc="2026-12-08 20:00:00").to_csv(processed / "kalshi_quotes.csv", index=False)
    (tmp_path / "strategy.local.json").write_text(json.dumps({"market_weight": .25}))
    db.main(["--rehearsal", "--replay", "--date", str(target.date())])
    proposal = json.loads((tmp_path / "bets/rehearsal/last_proposal.json").read_text())
    assert proposal["model"] == "lamp_obs"
    db.main(["--rehearsal", "--record", "--sent-at", proposal["decision_utc"]])
    assert db.load_bet_log(tmp_path / "bets/rehearsal/bet_log.csv").iloc[0]["model"] == "lamp_obs"
    monkeypatch.setattr(db, "BET_MODEL", "typo")
    with pytest.raises(ValueError, match="BET_MODEL must be one of"):
        db.main(["--rehearsal", "--replay", "--date", str(target.date())])


def test_observed_floor_survives_market_blend(weather_and_markets):
    pairs, markets, target = weather_and_markets
    result = db.analyse_event(pairs, markets, target, Strategy(), observed_max_so_far=46,
                              decision_utc=pd.Timestamp(PROPOSAL["decision_utc"]))
    table = result["table"]
    assert table.loc[table.high_f < 46, ["model_prob", "blend_prob"]].eq(0).all().all()
    assert table["blend_prob"].sum() == pytest.approx(1)


def test_forced_selection_cannot_use_an_untradeable_book(weather_and_markets):
    pairs, markets, target = weather_and_markets
    result = db.analyse_event(pairs, markets, target, Strategy(max_spread=.001), must_bet=True,
                              decision_utc=pd.Timestamp(PROPOSAL["decision_utc"]))
    assert result["bet"] is None


def test_entry_must_match_draft(tmp_path):
    for change in (dict(price=.61), dict(stake=91)):
        with pytest.raises(ValueError, match="match the sent draft"):
            db.record_bet(db.load_bet_log(tmp_path / "log.csv"), PROPOSAL, Strategy(),
                          sent_at="2026-12-08 16:00:01", **change)


def test_live_and_historical_decision_choose_identical_weather_and_reject_stale_candles(weather_and_markets):
    from src.market_backtest import build_comparison, complete_quote_groups
    pairs, markets, target = weather_and_markets
    when = pd.Timestamp(PROPOSAL["decision_utc"])
    future = pairs.iloc[[-1]].assign(runtime_utc=when.tz_localize(None) - pd.Timedelta(minutes=20), forecast_f=100)
    pairs = pd.concat([pairs, future], ignore_index=True)
    quotes = markets.assign(target_date=target, decision="D-1 16:00", decision_utc=when.tz_localize(None),
                            quote_utc=when.tz_localize(None), result=["no", "no", "yes", "no", "no", "no"])
    observed = pairs.rename(columns={"target_date": "date", "observed_f": "high_f"})[["date", "high_f"]].dropna()
    historical = build_comparison(pairs, observed, quotes)
    live = db.analyse_event(pairs, markets, target, Strategy(), decision_utc=when)
    np.testing.assert_allclose(historical["model"], live["table"]["model_prob"])
    assert historical["run_utc"].eq(live["run"]["runtime_utc"]).all()
    quotes.loc[0, "quote_utc"] -= pd.Timedelta(hours=1, seconds=1)
    assert not list(complete_quote_groups(quotes))


def test_late_settlement_retains_the_record_and_flags_course_totals(tmp_path):
    log = db.record_bet(db.load_bet_log(tmp_path / "log.csv"), PROPOSAL, Strategy(), sent_at="2026-12-08 16:01")
    markets = pd.DataFrame([{"ticker": PROPOSAL["market_ticker"], "result": "no", "expiration_value": 42,
                             "status": "finalized", "settlement_ts": "2026-12-22T05:00:00Z"}])
    settled = db.settle_log(log, markets)
    assert settled.iloc[0]["settlement_eligibility"] == "late" and len(settled) == 1
    assert "Excluded from course totals" in db.log_summary(settled, Strategy())


def test_closeout_disallows_new_official_proposals(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(db, "BETS_DIR", str(tmp_path / "bets"))
    monkeypatch.setattr(db, "run_workflow", lambda *args: pytest.fail("New official workflow started after closeout"))
    db.main(["--date", "2026-12-20"])
    assert "No new official proposals" in capsys.readouterr().out
    assert not (tmp_path / "bets").exists()
