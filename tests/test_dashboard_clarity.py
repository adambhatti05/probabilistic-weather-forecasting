"""Offline tests of what the dashboard shows and when it refuses to recommend.

Every book, clock, forecast and HTTP answer here is synthetic. Nothing in
this file talks to Kalshi or to a weather service.
"""
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import betting, dashboard_data as data, daily_bet as db
from src.betting import Strategy
from test_daily_bet import weather_and_markets  # noqa: F401  (fixture)
from test_dashboard import snapshot  # noqa: F401  (fixture: live snapshot at 2026-12-08 21:00Z)

APP = str(Path(__file__).resolve().parents[1] / "dashboard.py")
STRATEGY = Strategy(market_weight=0.25)  # at 0.5 the synthetic book leaves no side with a 5-point edge
CLOCK = pd.Timestamp("2026-12-08 21:00Z")


def blended(snapshot, strategy=STRATEGY):
    return data.load_snapshot(snapshot.target, "Live market", strategy)


# --------------------------------------------------------------------------- #
# Probabilities
# --------------------------------------------------------------------------- #
def test_yes_probabilities_sum_to_one_and_no_is_the_complement(snapshot):
    table = data.probability_comparison(blended(snapshot).analysis)
    assert len(table) == 6
    for source in ("model", "market", "blend"):
        assert table[f"{source}_yes"].sum() == pytest.approx(1, abs=1e-12)
        np.testing.assert_allclose(table[f"{source}_yes"] + table[f"{source}_no"], 1, atol=1e-12)
        assert table[f"{source}_yes"].between(0, 1).all() and table[f"{source}_no"].between(0, 1).all()
    assert table["model_minus_market"].sum() == pytest.approx(0, abs=1e-12)


def test_three_probability_sources_follow_their_formulas(snapshot):
    view = blended(snapshot, Strategy(market_weight=0.3))
    table = data.probability_comparison(view.analysis)
    mid = (view.markets.yes_bid + view.markets.yes_ask) / 2
    np.testing.assert_allclose(table.market_yes, mid / mid.sum())
    np.testing.assert_allclose(table.blend_yes, 0.7 * table.model_yes + 0.3 * table.market_yes)
    # The model column is the forecast alone: the same numbers whatever the market weight.
    np.testing.assert_allclose(table.model_yes, data.probability_comparison(snapshot.analysis).model_yes)
    # The market-implied probability is not the price of either side.
    assert not np.allclose(table.market_yes, table.yes_ask) and not np.allclose(table.market_no, table.no_ask)


def test_invalid_distribution_is_refused(snapshot):
    analysis = dict(snapshot.analysis, table=snapshot.analysis["table"].assign(blend_prob=0.2))
    with pytest.raises(ValueError, match="blend probabilities"):
        data.probability_comparison(analysis)


# --------------------------------------------------------------------------- #
# Prices
# --------------------------------------------------------------------------- #
def test_executable_prices_are_asks_never_midpoints(snapshot):
    view = blended(snapshot)
    table = data.probability_comparison(view.analysis)
    book = view.markets.sort_values("low_f")
    np.testing.assert_allclose(table.yes_ask, book.yes_ask)
    np.testing.assert_allclose(table.no_ask, 1 - book.yes_bid)
    np.testing.assert_allclose(table.no_bid, 1 - book.yes_ask)
    np.testing.assert_allclose(table.spread, book.yes_ask - book.yes_bid)
    mid = (book.yes_bid + book.yes_ask).to_numpy() / 2
    assert (table.yes_ask > mid).all() and (table.no_ask > 1 - mid).all()
    # Buying both sides of one bracket costs one dollar plus the spread.
    np.testing.assert_allclose(table.yes_ask + table.no_ask, 1 + table.spread)
    candidates = view.analysis["candidates"].set_index(["ticker", "side"]).price
    for row in table.itertuples():
        assert candidates[(row.ticker, "YES")] == pytest.approx(row.yes_ask)
        assert candidates[(row.ticker, "NO")] == pytest.approx(row.no_ask)


@pytest.mark.parametrize("column,value,message", [
    ("no_ask", 0.50, "Inconsistent YES and NO"),   # NO ask must equal 1 - YES bid
    ("no_bid", 0.50, "Inconsistent YES and NO"),   # NO bid must equal 1 - YES ask
    ("yes_bid", 0.99, "Invalid book"),             # bid above ask
])
def test_inconsistent_bid_ask_blocks_the_recommendation(snapshot, monkeypatch, column, value, message):
    book = snapshot.raw_markets.copy()
    if column.startswith("no"):  # Kalshi's own NO quotes, when present, must mirror the YES book
        book["no_ask"], book["no_bid"] = 1 - book.yes_bid, 1 - book.yes_ask
    book.loc[0, column] = value
    monkeypatch.setattr(data.ds, "fetch_kalshi_markets", lambda *a, **kw: book)
    view = blended(snapshot)
    status = data.trade_status(view, STRATEGY, "test", data.official_log(Path("unused")))
    assert view.analysis is None and status["state"] == "blocked"
    assert any(message in reason for reason in status["reasons"])
    assert data.recommendation(view, STRATEGY) is None


# --------------------------------------------------------------------------- #
# Recommendation card: arithmetic and link
# --------------------------------------------------------------------------- #
def test_recommendation_card_matches_the_chosen_candidate(snapshot, tmp_path):
    view = blended(snapshot, Strategy(market_weight=0.25))
    strategy = Strategy(market_weight=0.25)
    card, bet = data.recommendation(view, strategy), view.analysis["bet"]
    assert data.trade_status(view, strategy, "test", data.official_log(tmp_path))["state"] == "actionable"
    assert (card["ticker"], card["side"], card["stake"]) == (bet.ticker, bet.side, bet.stake)
    row = data.probability_comparison(view.analysis).set_index("ticker").loc[card["ticker"]]
    win = row.blend_yes if card["side"] == "YES" else row.blend_no
    price = row.yes_ask if card["side"] == "YES" else row.no_ask
    assert card["win_prob"] == pytest.approx(win) and card["price"] == card["executable_price"] == pytest.approx(price)
    assert card["blend_yes"] + card["blend_no"] == pytest.approx(1)
    assert card["edge"] == pytest.approx(win - price)
    assert card["expected_return"] == pytest.approx(win / price - 1)
    kelly = (win - price) / (1 - price)
    assert card["kelly_full"] == pytest.approx(kelly)
    assert card["stake"] == np.floor(min(strategy.kelly_fraction * kelly * 1000, 200) + 1e-9)
    assert card["expected_profit"] == pytest.approx(card["stake"] * (win / price - 1))
    assert card["payout_if_win"] == pytest.approx(card["stake"] / price)
    # It is the best qualifying candidate, not merely a qualifying one.
    passing = view.analysis["candidates"].query("passes")
    assert bet.expected_log_growth == passing.expected_log_growth.max()
    for text in (f"{win:.1%}", f"${price:.2f}", f"{100 * card['edge']:+.1f}"):
        assert text in card["why"]
    assert ("outside" if card["side"] == "NO" else "inside") in card["wins_when"]


def test_links_point_at_the_event_of_the_recommended_contract(snapshot):
    view = blended(snapshot)
    card = data.recommendation(view, STRATEGY)
    expected = "https://kalshi.com/markets/kxhighny/highest-temperature-in-nyc/kxhighny-26dec09"
    assert card["url"] == expected == data.event_url("KXHIGHNY-26DEC09")
    assert card["ticker"].startswith(card["event_ticker"] + "-") and card["event_ticker"].lower() in card["url"]
    assert card["target_date"] == pd.Timestamp("2026-12-09") == db.ds.parse_kalshi_event_date(card["event_ticker"])
    table = data.probability_comparison(view.analysis)
    assert table.event_url.eq(expected).all()
    # A market ticker in the address is not a Kalshi page (it lands on another day), so it must never be used.
    assert not table.event_url.str.contains("-m[0-9]", case=False).any()
    assert data.event_url("KXHIGHNY-26DEC10").endswith("/kxhighny-26dec10")


# --------------------------------------------------------------------------- #
# Live-market safeguards
# --------------------------------------------------------------------------- #
def test_all_safety_checks_pass_on_a_valid_live_snapshot(snapshot, tmp_path):
    view = blended(snapshot)
    status = data.trade_status(view, STRATEGY, "test", data.official_log(tmp_path))
    assert status["state"] == "actionable" and status["reasons"] == []
    names = [check["check"] for check in status["checks"]]
    for needle in ("Six contracts", "active", "trading hours", "fresh", "Forecast is for the target", "same event",
                   "executable price", "Course rules"):
        assert any(needle in name for name in names), needle
    assert all(check["ok"] for check in status["checks"])


@pytest.mark.parametrize("change,needle", [
    ({"status": "initialized"}, "Market is active"),
    ({"status": "closed"}, "Market is active"),
    ({"status": "finalized"}, "Market is active"),
    ({"open_time": "2026-12-08T21:30:00Z"}, "not open yet"),      # event exists, trading has not started
    ({"close_time": "2026-12-08T20:59:00Z"}, "closed"),
    ({"quote_at_utc": "2026-12-08T20:54:00Z"}, "Quote is fresh"),  # six minutes old
    ({"quote_at_utc": "2026-12-08T21:02:00Z"}, "Quote is fresh"),  # from the future
    ({"event_ticker": "KXHIGHNY-26DEC10"}, "Six contracts of the right event"),
])
def test_closed_unopened_stale_or_wrong_event_is_never_actionable(snapshot, monkeypatch, tmp_path, change, needle):
    book = snapshot.raw_markets.assign(**change)
    monkeypatch.setattr(data.ds, "fetch_kalshi_markets", lambda *a, **kw: book)
    view = blended(snapshot)
    status = data.trade_status(view, STRATEGY, "test", data.official_log(tmp_path))
    assert status["state"] == "blocked" and view.analysis is None
    assert any(needle in reason for reason in status["reasons"]), status["reasons"]
    assert data.recommendation(view, STRATEGY) is None
    with pytest.raises(ValueError):
        data.save_draft(view, STRATEGY, "test", tmp_path)
    assert not (tmp_path / "last_proposal.json").exists()


def test_snapshot_goes_stale_after_five_minutes(snapshot, monkeypatch, tmp_path):
    view, log = blended(snapshot), data.official_log(tmp_path)
    assert data.trade_status(view, STRATEGY, "test", log, now=CLOCK + pd.Timedelta(minutes=4))["state"] == "actionable"
    late = CLOCK + pd.Timedelta(minutes=6)
    monkeypatch.setattr(db, "utc_now", lambda: late)
    status = data.trade_status(view, STRATEGY, "test", log)
    assert status["state"] == "blocked" and "Quote is fresh" in status["reasons"][0]


def test_fewer_than_six_contracts_or_missing_book_is_blocked(snapshot, monkeypatch, tmp_path):
    book = snapshot.raw_markets.iloc[:5]
    monkeypatch.setattr(data.ds, "fetch_kalshi_markets", lambda *a, **kw: book)
    status = data.trade_status(blended(snapshot), STRATEGY, "test", data.official_log(tmp_path))
    assert status["state"] == "blocked" and any("5 contracts" in reason for reason in status["reasons"])
    monkeypatch.setattr(data.ds, "fetch_kalshi_markets", lambda *a, **kw: book.iloc[:0])
    status = data.trade_status(blended(snapshot), STRATEGY, "test", data.official_log(tmp_path))
    assert status["state"] == "blocked" and any("No contracts returned" in reason for reason in status["reasons"])


def test_unavailable_forecast_is_no_bet_with_the_reason(snapshot, monkeypatch, tmp_path):
    def outage(*args):
        raise OSError("IEM is down")
    monkeypatch.setattr(db, "basic_forecast_rows", outage)
    view = blended(snapshot)
    status = data.trade_status(view, STRATEGY, "test", data.official_log(tmp_path))
    assert view.forecast is None and not view.markets.empty and status["state"] == "blocked"
    assert any("Forecast is for the target date: IEM is down" in reason for reason in status["reasons"])
    assert data.recommendation(view, STRATEGY) is None


def test_forecast_for_another_day_is_no_bet(snapshot, monkeypatch, tmp_path):
    # Guidance that does not reach the target day: the newest run is for the day before.
    monkeypatch.setattr(data, "load_pairs", lambda: snapshot.pairs[snapshot.pairs.target_date < snapshot.target])
    view = blended(snapshot)
    status = data.trade_status(view, STRATEGY, "test", data.official_log(tmp_path))
    assert status["state"] == "blocked" and any("No NBS forecast covers 2026-12-09" in reason for reason in status["reasons"])


def test_mismatched_model_and_market_event_is_caught(snapshot, tmp_path):
    view = blended(snapshot)
    view.analysis["target_date"] = pd.Timestamp("2026-12-10")
    status = data.trade_status(view, STRATEGY, "test", data.official_log(tmp_path))
    assert status["state"] == "blocked" and any("same event" in reason for reason in status["reasons"])


def test_recommendation_price_must_be_the_book_price(snapshot, tmp_path):
    view = blended(snapshot)
    bet = view.analysis["bet"]
    view.markets.loc[view.markets.ticker.eq(bet.ticker), ["yes_bid", "yes_ask"]] += 0.01  # the book moved under the analysis
    status = data.trade_status(view, STRATEGY, "test", data.official_log(tmp_path))
    assert status["state"] == "blocked" and any("executable price" in reason for reason in status["reasons"])


def test_no_edge_is_reported_as_no_bet_with_reasons(snapshot, tmp_path):
    view = blended(snapshot, Strategy(market_weight=1.0))
    status = data.trade_status(view, Strategy(market_weight=1.0), "test", data.official_log(tmp_path))
    assert status["state"] == "no_edge" and len(status["reasons"]) == 3 and all("edge" in r for r in status["reasons"])
    assert all(check["ok"] for check in status["checks"])
    assert data.recommendation(view, STRATEGY) is None


def test_filter_failures_name_every_broken_rule(snapshot):
    strategy = Strategy(market_weight=0.5, min_win_prob=0.5, max_spread=0.01)
    candidates = betting.candidate_bets(blended(snapshot, strategy).analysis["table"], strategy)
    for _, row in candidates.iterrows():
        assert bool(row["passes"]) == (data.filter_failures(row, strategy) == [])
    worst = "; ".join(data.filter_failures(candidates[candidates.side.eq("YES")].iloc[0], strategy))
    assert "spread" in worst and "win probability" in worst


def test_replay_and_empty_states_are_never_actionable(snapshot, tmp_path):
    log = data.official_log(tmp_path)
    assert data.trade_status(None, STRATEGY, "test", log)["state"] == "empty"
    snapshot.mode = "Historical replay"
    assert data.trade_status(snapshot, STRATEGY, "test", log)["state"] == "replay"


# --------------------------------------------------------------------------- #
# The book is read again before an official draft
# --------------------------------------------------------------------------- #
def test_draft_uses_the_requoted_price(snapshot, monkeypatch, tmp_path):
    strategy = Strategy(market_weight=0)
    old = snapshot.analysis["bet"]
    calls, moved = [], snapshot.raw_markets.copy()
    cheaper = moved.ticker.eq(old.ticker)
    # The chosen side got one cent cheaper since the snapshot (two minutes ago).
    moved.loc[cheaper, ["yes_bid", "yes_ask"]] += 0.01 if old.side == "NO" else -0.01
    moved["quote_at_utc"] = "2026-12-08T21:02:00Z"
    monkeypatch.setattr(db, "utc_now", lambda: CLOCK + pd.Timedelta(minutes=2))
    monkeypatch.setattr(data.ds, "fetch_kalshi_markets", lambda *a, **kw: calls.append(kw) or moved.copy())
    draft = data.save_draft(snapshot, strategy, "test", tmp_path)
    proposal = json.loads((tmp_path / "last_proposal.json").read_text())
    assert calls == [{"event_ticker": "KXHIGHNY-26DEC09"}]
    assert (proposal["market_ticker"], proposal["side"]) == (old.ticker, old.side)
    assert proposal["entry_price"] == pytest.approx(float(old.price) - 0.01) and f"${proposal['entry_price']:.4f}" in draft
    assert proposal["quote_at_utc"].startswith("2026-12-08T21:02:00")
    # The snapshot on screen now holds the numbers that went into the draft.
    assert float(snapshot.analysis["bet"].price) == proposal["entry_price"] and snapshot.decision == CLOCK + pd.Timedelta(minutes=2)


@pytest.mark.parametrize("change,message", [
    ("flip", "recommendation changed"),
    ("no_edge", "no longer passes"),
    ("closed", "not active"),
    ("stale", "Stale"),
])
def test_draft_is_refused_when_the_requoted_book_disagrees(snapshot, monkeypatch, tmp_path, change, message):
    strategy = Strategy(market_weight=0)
    old = snapshot.analysis["bet"]
    book = snapshot.raw_markets.copy()
    chosen = book.ticker.eq(old.ticker)
    if change == "flip":       # the chosen side became expensive: another candidate is now best
        book.loc[chosen, ["yes_bid", "yes_ask"]] += -0.12 if old.side == "NO" else 0.12
    elif change == "no_edge":  # every price sits on our probability: nothing has an edge
        fair = snapshot.analysis["table"].sort_values("low_f").model_prob.round(2).clip(0.02, 0.98).to_numpy()
        book = book.sort_values("low_f").assign(yes_bid=fair - 0.01, yes_ask=fair + 0.01)
    elif change == "closed":
        book["status"] = "closed"
    else:
        book["quote_at_utc"] = "2026-12-08T20:50:00Z"
    monkeypatch.setattr(data.ds, "fetch_kalshi_markets", lambda *a, **kw: book.copy())
    with pytest.raises(ValueError, match=message):
        data.save_draft(snapshot, strategy, "test", tmp_path)
    assert not (tmp_path / "last_proposal.json").exists() and not list(tmp_path.glob("email_*"))
    assert snapshot.analysis["bet"].ticker == old.ticker and snapshot.decision == CLOCK  # the screen is unchanged


# --------------------------------------------------------------------------- #
# Which event to load
# --------------------------------------------------------------------------- #
def two_events(snapshot):
    tomorrow = snapshot.raw_markets.assign(target_date=pd.Timestamp("2026-12-09"))
    today = tomorrow.assign(event_ticker="KXHIGHNY-26DEC08", target_date=pd.Timestamp("2026-12-08"),
                            open_time="2026-12-07T15:00:00Z", close_time="2026-12-09T04:59:00Z")
    today["ticker"] = today.ticker.str.replace("26DEC09", "26DEC08")
    unopened = tomorrow.assign(event_ticker="KXHIGHNY-26DEC10", target_date=pd.Timestamp("2026-12-10"),
                               open_time="2026-12-09T15:00:00Z", close_time="2026-12-11T04:59:00Z", status="initialized")
    return pd.concat([unopened, tomorrow, today], ignore_index=True)


def test_only_open_events_are_offered_and_the_command_line_default_comes_first(snapshot, monkeypatch):
    book = two_events(snapshot)
    events = data.tradable_events(book, CLOCK)
    assert events.event_ticker.tolist() == ["KXHIGHNY-26DEC08", "KXHIGHNY-26DEC09"]  # 12-10 has not opened
    # An event that exists but opens later is not tradable merely because its page is up.
    assert data.tradable_events(book.assign(status="active"), CLOCK).event_ticker.tolist() == ["KXHIGHNY-26DEC08", "KXHIGHNY-26DEC09"]
    monkeypatch.setattr(data.ds, "fetch_kalshi_markets", lambda *a, **kw: book)
    # 16:00 Eastern: tomorrow's market is open, so it leads (same choice as `python -m src.daily_bet`); today's follows.
    assert data.live_targets(CLOCK) == [pd.Timestamp("2026-12-09"), pd.Timestamp("2026-12-08")]
    # 08:00 Eastern on 12-09: the 12-10 market is not open yet, so 12-09 (now the same-day event) is the only choice.
    morning = pd.Timestamp("2026-12-09 13:00Z")
    assert data.live_targets(morning) == [pd.Timestamp("2026-12-09")]
    # After the last close nothing is open: fall back to the command-line default instead of inventing a market.
    assert data.tradable_events(book, pd.Timestamp("2026-12-12 00:00Z")).empty

    def outage(*args, **kwargs):
        raise OSError("Kalshi is down")
    monkeypatch.setattr(data.ds, "fetch_kalshi_markets", outage)
    assert data.live_targets(CLOCK) == [pd.Timestamp("2026-12-09")]


# --------------------------------------------------------------------------- #
# Course rules stay intact
# --------------------------------------------------------------------------- #
def test_official_workflow_cannot_record_a_rehearsal_or_replay_proposal(snapshot, tmp_path):
    strategy = Strategy(market_weight=0)
    record = data.checked_proposal(snapshot, strategy, "test", data.official_log(tmp_path))
    sent = record["proposed_at_utc"]
    for wrong in ({"mode": "rehearsal"}, {"quote_source": "archived candle"}):
        with pytest.raises(ValueError, match="different workflow"):
            db.record_bet(data.official_log(tmp_path), {**record, **wrong}, strategy, sent_at=sent)
        # A rehearsal proposal left in the official folder is not offered for recording either.
        (tmp_path / "last_proposal.json").write_text(json.dumps({**record, **wrong}))
        assert data.pending_draft(tmp_path, data.official_log(tmp_path)) is None
    # A rehearsal row that reached the official log stops the dashboard instead of being counted.
    rehearsal = db.record_bet(db.load_bet_log(tmp_path / "none.csv"), {**record, "mode": "rehearsal"}, strategy, sent_at=sent, mode="rehearsal")
    db.save_bet_log(rehearsal, tmp_path / "bet_log.csv")
    with pytest.raises(ValueError, match="unexpected records"):
        data.official_log(tmp_path)
    # The two workflows write to different folders.
    assert db.bets_dir(True) == db.bets_dir(False) / "rehearsal"


def test_course_limits_are_unchanged():
    from src import config
    assert (config.COURSE_BANKROLL, config.COURSE_MAX_STAKE, config.COURSE_BETS) == (1000, 200, 5)
    for broken in (dict(bankroll=2000.0), dict(max_stake=250.0), dict(total_bets=6)):
        with pytest.raises(ValueError):
            db.check_strategy(Strategy(**broken))


def test_pacing_flags_the_day_a_bet_becomes_unavoidable(tmp_path):
    log = data.official_log(tmp_path)
    assert data.pacing(log, "2026-12-10", STRATEGY) == {"placed": 0, "events_left": 11, "must_bet": False}
    assert data.pacing(log, "2026-12-16", STRATEGY) == {"placed": 0, "events_left": 5, "must_bet": True}


# --------------------------------------------------------------------------- #
# The rendered page
# --------------------------------------------------------------------------- #
def run_app(snapshot, tmp_path, monkeypatch, weight=STRATEGY.market_weight):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(data, "load_snapshot", lambda *args: snapshot)
    (tmp_path / "strategy.local.json").write_text(json.dumps({"market_weight": weight}))
    app = AppTest.from_file(APP, default_timeout=30).run()
    app.radio[0].set_value("Daily Overview").run()
    if snapshot.mode == "Historical replay":
        app.selectbox[0].set_value("Historical replay").run()
    app.button[0].click().run()
    return app


def page_text(app):
    return "\n".join(str(e.value) for e in [*app.markdown, *app.caption, *app.info, *app.warning, *app.error])


def test_historical_page_shows_selection_with_ticker_and_explanations(snapshot, tmp_path, monkeypatch):
    view = replace(blended(snapshot), mode="Historical replay")
    app = run_app(view, tmp_path, monkeypatch)
    card = data.recommendation(view, STRATEGY)
    app.radio[0].set_value("Betting Recommendations").run()
    assert not app.exception and not app.error
    text = page_text(app)
    for needle in (f"BUY {card['side']} · {card['label']}", f"`{card['ticker']}`", "December 09, 2026", card["why"],
                   "not a guarantee"):
        assert needle in text, needle
    assert "Historical replay · research only" in text
    assert not any("Live-market safety checks" in block.label for block in app.expander)
    assert not any(b.label == "Generate manual email draft" for b in app.button)
    shown = {m.label: m.value for m in app.metric}
    assert shown["Model YES"] == f"{card['model_yes']:.1%}" and shown["Market YES"] == f"{card['market_yes']:.1%}"
    assert shown["Blended YES"] == f"{card['blend_yes']:.1%}" and shown["Blended NO"] == f"{card['blend_no']:.1%}"
    assert shown[f"Executable {card['side']} price"] == f"${card['price']:.2f}"
    assert shown["Suggested stake"] == f"${card['stake']:,.0f}"
    links = [b for b in app.get("link_button")]
    assert len(links) == 1 and links[0].proto.url == card["url"]

    app.radio[0].set_value("Kalshi Market Comparison").run()
    assert not app.exception and not app.error
    probs, prices = app.dataframe[0].value, app.dataframe[1].value
    assert list(probs.columns[:7]) == ["Temperature", "Model YES", "Market YES", "Blended YES", "Model NO", "Market NO", "Blended NO"]
    for source in ("Model", "Market", "Blended"):
        assert probs[f"{source} YES"].sum() == pytest.approx(100)
        np.testing.assert_allclose(probs[f"{source} YES"] + probs[f"{source} NO"], 100)
    np.testing.assert_allclose(prices["Buy YES ($)"], view.markets.sort_values("low_f").yes_ask)
    np.testing.assert_allclose(prices["Buy NO ($)"], 1 - view.markets.sort_values("low_f").yes_bid)
    assert probs["Kalshi"].eq(card["url"]).all() and prices["Kalshi"].eq(card["url"]).all()


def test_live_page_is_a_demonstration_without_drafts_after_project_closeout(snapshot, tmp_path, monkeypatch):
    view = blended(snapshot)
    app = run_app(view, tmp_path, monkeypatch)
    card = data.recommendation(view, STRATEGY)
    app.radio[0].set_value("Betting Recommendations").run()
    assert not app.exception and not app.error
    text = page_text(app)
    assert "Live demonstration" in text and f"BUY {card['side']} · {card['label']}" in text
    # The same seven market and forecast checks; the course-rule check is not consulted.
    assert any("7 of 7 passed" in block.label for block in app.expander)
    assert {m.label: m.value for m in app.metric}["Suggested stake"] == f"${card['stake']:,.0f}"
    assert not app.text_area and not [b for b in app.button if b.label == "Generate manual email draft"]


def test_live_demonstration_still_says_no_bet_when_the_market_is_closed(snapshot, tmp_path, monkeypatch):
    book = snapshot.raw_markets.assign(status="closed")
    monkeypatch.setattr(data.ds, "fetch_kalshi_markets", lambda *a, **kw: book)
    app = run_app(blended(snapshot), tmp_path, monkeypatch)
    app.radio[0].set_value("Betting Recommendations").run()
    assert not app.exception
    assert "NO BET — Market unavailable, closed, stale, or forecast unavailable." in app.error[0].value
    assert "Kalshi status: closed" in app.error[0].value
    assert not [m for m in app.metric if m.label == "Suggested stake"] and not app.get("link_button")
    assert not [b for b in app.button if b.label == "Generate manual email draft"]


def test_automatic_target_and_manual_date_are_both_available(snapshot, tmp_path, monkeypatch):
    loaded = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(data.ds, "fetch_kalshi_markets", lambda *a, **kw: two_events(snapshot))
    monkeypatch.setattr(data, "load_snapshot", lambda day, *args: loaded.append(pd.Timestamp(day)) or snapshot)
    app = AppTest.from_file(APP, default_timeout=30).run()
    app.radio[0].set_value("Daily Overview").run()
    assert app.toggle[0].value and not app.date_input          # automatic by default, no date to guess
    app.button[0].click().run()
    assert loaded == [pd.Timestamp("2026-12-09")] and not app.exception
    app.toggle[0].set_value(False).run()                        # research: any date, chosen by hand
    app.date_input[0].set_value(pd.Timestamp("2026-12-08").date()).run()
    app.button[0].click().run()
    assert loaded[-1] == pd.Timestamp("2026-12-08")
    app.selectbox[0].set_value("Historical replay").run()       # replay keeps its date picker and has no automatic mode
    assert app.date_input and not app.toggle


# --------------------------------------------------------------------------- #
# After the betting phase: live demonstration and the presentation page
# --------------------------------------------------------------------------- #
def test_demo_shows_the_pick_after_the_window_and_can_never_be_drafted(snapshot, monkeypatch, tmp_path):
    """Class is on December 22, after the last eligible event: the rule is shown, the course workflow stays shut."""
    view = blended(snapshot)
    assert view.analysis["bet"] is not None
    log = data.official_log(tmp_path)
    monkeypatch.setattr(db, "window_problems", lambda *args: ["the final email cutoff is 2026-12-22 08:30 ET"])
    official = data.trade_status(view, STRATEGY, "test", log)
    assert official["state"] == "blocked" and "final email cutoff" in official["reasons"][0]
    demo = data.trade_status(view, STRATEGY, "test", None, demo=True)
    assert demo["state"] == "demo" and all(c["ok"] for c in demo["checks"])
    assert "Course rules allow this bet" not in [c["check"] for c in demo["checks"]]
    with pytest.raises(ValueError, match="final email cutoff"):
        data.save_draft(view, STRATEGY, "test", tmp_path)
    assert not (tmp_path / "last_proposal.json").exists() and not (tmp_path / "bet_log.csv").exists()


def test_demo_still_refuses_a_closed_market_and_reports_no_edge(snapshot, monkeypatch):
    book = snapshot.raw_markets.assign(status="closed")
    monkeypatch.setattr(data.ds, "fetch_kalshi_markets", lambda *a, **kw: book)
    assert data.trade_status(blended(snapshot), STRATEGY, "test", None, demo=True)["state"] == "blocked"


def test_presentation_bet_results_follow_the_course_formulas():
    from src import presentation as deck, position_tracker as pt
    rows = [
        {"target_date": "2026-12-09", "side": "NO", "contract": "52° to 53°", "contract_ticker": "A", "avg_entry_price": .5375,
         "scaled_actual_stake": 100., "bankroll_scale": 100, "blended_no_probability": .677, "status": "settled",
         "actual_payout": 1.86, "realized_pnl": .86},
        {"target_date": "2026-12-07", "side": "NO", "contract": "66° to 67°", "contract_ticker": "B", "avg_entry_price": .5674,
         "scaled_actual_stake": 35., "bankroll_scale": 100, "blended_no_probability": .613, "status": "settled",
         "actual_payout": 0., "realized_pnl": -.35},
        {"target_date": "2026-12-06", "side": "NO", "contract": "53° or below", "contract_ticker": "C", "avg_entry_price": .4373,
         "scaled_actual_stake": 10., "bankroll_scale": 100, "status": "settled", "actual_payout": 0., "realized_pnl": -.10},
        {"target_date": "2026-12-19", "side": "NO", "contract": "40° to 41°", "contract_ticker": "D", "avg_entry_price": .3455,
         "scaled_actual_stake": 65., "bankroll_scale": 100, "blended_no_probability": .506, "status": "open"},
    ]
    results = deck.bet_results(pd.DataFrame(rows).reindex(columns=pt.POSITION_COLUMNS))
    assert list(results.target_date) == ["2026-12-06", "2026-12-07", "2026-12-09", "2026-12-19"]
    won = results.set_index("target_date").loc["2026-12-09"]
    assert won.expected_pnl == pytest.approx(100*(.677/.5375 - 1)) and won.realized_pnl == pytest.approx(86)
    assert won.brier_term == pytest.approx((.677 - 1)**2) and won.official_high == 51
    unscored, pending = results.iloc[0], results.iloc[3]
    assert pd.isna(unscored.win_prob) and pd.isna(unscored.expected_pnl) and pd.isna(unscored.brier_term)
    assert pd.isna(pending.realized_pnl) and pd.isna(pending.brier_term) and pending.expected_pnl == pytest.approx(65*(.506/.3455 - 1))
    total = deck.bet_summary(results)
    assert (total["settled"], total["open"], total["wins"], total["losses"], total["scored"]) == (3, 1, 1, 2, 2)
    assert total["stake"] == 145 and total["realized"] == pytest.approx(41) and total["bankroll"] == pytest.approx(1041)
    assert total["brier"] == pytest.approx(((.677 - 1)**2 + .613**2)/2) and total["hit_rate_scored"] == .5


def test_presentation_page_reports_the_repository_ledger(tmp_path, monkeypatch):
    from src import presentation as deck, position_tracker as pt
    monkeypatch.chdir(tmp_path)
    app = AppTest.from_file(APP, default_timeout=30).run()
    app.radio[0].set_value("Final Presentation").run()
    assert not app.exception and not app.error
    assert [tab.label for tab in app.tabs] == ["1 · The question", "2 · Data and model", "3 · Back-test", "4 · Our ten bets", "5 · With more time"]
    results = deck.bet_results(pt.load_positions(Path(APP).parent / "bets" / "kalshi_positions.csv"))
    total = deck.bet_summary(results)
    assert len(results) == 10 and results.side.eq("NO").all()
    shown = {m.label: m.value for m in app.metric}
    assert shown["Settled bets won"] == f"{total['wins']} of {total['settled']}"
    assert shown["Brier score"] == f"{total['brier']:.4f}"
    ledger = next(frame.value for frame in app.dataframe if "Win prob. q (%)" in frame.value)
    assert len(ledger) == 10 and ledger["Stake s ($)"].sum() == pytest.approx(results.stake.sum())
