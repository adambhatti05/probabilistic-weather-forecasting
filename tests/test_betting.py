import json

import numpy as np
import pandas as pd
import pytest

from src import betting
from src.betting import Strategy


def _table(model, bid, ask):
    n = len(model)
    return pd.DataFrame({"ticker": [f"M{i}" for i in range(n)], "label": [f"bin {i}" for i in range(n)],
                         "model_prob": model, "yes_bid": bid, "yes_ask": ask})


def test_expected_profit_is_the_course_formula():
    # s * q / p - s with s = 100, q = 0.6, p = 0.5
    assert betting.expected_profit(100, 0.6, 0.5) == pytest.approx(20)
    assert betting.expected_profit(100, 0.5, 0.5) == pytest.approx(0)
    assert betting.realised_profit(100, 0.25, True) == pytest.approx(300)
    assert betting.realised_profit(100, 0.25, False) == pytest.approx(-100)


def test_kelly_fraction_maximises_log_growth():
    q, p = 0.6, 0.5
    kelly = float(betting.kelly_fraction_of_bankroll(q, p))
    assert kelly == pytest.approx(0.2)
    stakes = np.linspace(0, 990, 991)
    best = stakes[np.argmax(betting.expected_log_growth(stakes, q, p, 1000))]
    assert best == pytest.approx(kelly * 1000, abs=1)
    assert betting.kelly_fraction_of_bankroll(0.4, 0.5) == 0  # no edge, no bet
    assert betting.kelly_fraction_of_bankroll(0.9, 1.0) == 0  # nothing to win at a price of 1


def test_stake_is_fractional_kelly_capped_at_the_event_limit():
    strategy = Strategy(kelly_fraction=0.5)
    assert betting.stake_size(0.6, 0.5, strategy) == 100            # 0.5 * 20% * 1000
    assert betting.stake_size(0.99, 0.2, strategy) == strategy.max_stake
    assert betting.stake_size(0.613, 0.5, strategy) == 113          # whole dollars, rounded down


def test_kalshi_fee_rounds_up_to_the_cent():
    assert betting.kalshi_fee(0.5, 100) == pytest.approx(1.75)       # 0.07 * 100 * 0.25
    assert betting.kalshi_fee(0.5, 1) == pytest.approx(0.02)         # 1.75 cents -> 2 cents
    assert betting.effective_price(0.5, 0.07) == pytest.approx(0.5175)
    assert betting.effective_price(0.5) == pytest.approx(0.5)


def test_market_probabilities_remove_the_overround():
    probs = betting.market_implied_probabilities([0.10, 0.50, 0.30], [0.14, 0.56, 0.40])
    assert probs.sum() == pytest.approx(1)
    assert probs[1] == pytest.approx(0.53 / 1.0)
    with pytest.raises(ValueError):
        betting.market_implied_probabilities([0, 0], [0, 0])


def test_blend_moves_from_model_to_market():
    assert betting.blend_probabilities(0.2, 0.6, 0.0) == pytest.approx(0.2)
    assert betting.blend_probabilities(0.2, 0.6, 1.0) == pytest.approx(0.6)
    assert betting.blend_probabilities(0.2, 0.6, 0.25) == pytest.approx(0.3)


def test_candidates_pay_the_ask_on_both_sides():
    table = _table([0.5, 0.3, 0.2], [0.28, 0.38, 0.28], [0.32, 0.42, 0.32])
    cands = betting.candidate_bets(table, Strategy(market_weight=0.0, min_edge=0.05))
    yes = cands[(cands["ticker"] == "M0") & (cands["side"] == "YES")].iloc[0]
    no = cands[(cands["ticker"] == "M1") & (cands["side"] == "NO")].iloc[0]
    assert yes["price"] == pytest.approx(0.32) and yes["win_prob"] == pytest.approx(0.5)
    assert yes["edge"] == pytest.approx(0.18) and bool(yes["passes"])
    assert no["price"] == pytest.approx(1 - 0.38) and no["win_prob"] == pytest.approx(0.7)
    assert len(cands) == 6
    # YES and NO of the same bin can never both have positive edge: the spread is in the way.
    for ticker, group in cands.groupby("ticker"):
        assert (group["edge"] > 0).sum() <= 1


def test_market_weight_shrinks_the_edge_and_full_deference_never_bets():
    table = _table([0.5, 0.3, 0.2], [0.28, 0.38, 0.28], [0.32, 0.42, 0.32])
    bold = betting.candidate_bets(table, Strategy(market_weight=0.0))
    shy = betting.candidate_bets(table, Strategy(market_weight=0.5))
    assert shy["edge"].max() < bold["edge"].max()
    assert betting.choose_bet(betting.candidate_bets(table, Strategy(market_weight=1.0)), Strategy(market_weight=1.0)) is None


def test_min_win_prob_keeps_only_likely_sides():
    table = _table([0.5, 0.3, 0.2], [0.28, 0.38, 0.28], [0.32, 0.42, 0.32])
    strategy = Strategy(market_weight=0.0, min_edge=0.05, min_win_prob=0.65)
    cands = betting.candidate_bets(table, strategy)
    assert (cands.loc[cands["passes"], "win_prob"] >= 0.65).all() and cands["passes"].any()
    bet = betting.choose_bet(cands, strategy)
    assert bet["side"] == "NO" and bet["win_prob"] >= 0.65


def test_filters_reject_wide_spreads_and_extreme_prices():
    table = _table([0.60, 0.38, 0.02], [0.10, 0.30, 0.00], [0.60, 0.34, 0.02])
    cands = betting.candidate_bets(table, Strategy(market_weight=0.0, max_spread=0.10))
    wide = cands[cands["ticker"] == "M0"]
    assert not wide["tradeable"].any()                    # 50-cent spread
    assert not cands[cands["ticker"] == "M2"]["tradeable"].any()  # no bid, 2-cent ask
    assert cands[(cands["ticker"] == "M1") & (cands["side"] == "YES")]["tradeable"].all()


def test_choose_bet_passes_without_edge_and_is_forced_by_the_calendar():
    table = _table([0.31, 0.39, 0.30], [0.28, 0.38, 0.28], [0.32, 0.42, 0.32])
    strategy = Strategy(market_weight=0.0, min_edge=0.05, min_stake=20)
    cands = betting.candidate_bets(table, strategy)
    assert betting.choose_bet(cands, strategy) is None
    forced = betting.choose_bet(cands, strategy, must_bet=True)
    assert forced is not None and forced["stake"] == 20 and not forced["passes"]
    # Without a real edge the forced bet takes the likeliest side among the near-best edges.
    tradeable = cands[cands["tradeable"]]
    near_best = tradeable[tradeable["edge"] >= tradeable["edge"].max() - strategy.forced_edge_tolerance]
    assert forced["win_prob"] == near_best["win_prob"].max() and forced["side"] == "NO"
    strict = Strategy(market_weight=0.0, min_edge=0.05, forced_edge_tolerance=0.0)
    assert betting.choose_bet(cands, strict, must_bet=True)["edge"] == tradeable["edge"].max()


def test_must_bet_only_when_events_run_out():
    strategy = Strategy()
    assert not betting.must_bet_today(0, 14, strategy)
    assert not betting.must_bet_today(3, 3, strategy)
    assert betting.must_bet_today(3, 2, strategy)
    assert betting.must_bet_today(0, 5, strategy)
    assert not betting.must_bet_today(5, 1, strategy)


def test_strategy_file_round_trip_and_typos_are_errors(tmp_path, monkeypatch):
    monkeypatch.delenv(betting.STRATEGY_FILE_ENV, raising=False)
    monkeypatch.chdir(tmp_path)
    assert betting.load_strategy()[0] == Strategy()        # nothing on disk: example defaults
    path = tmp_path / "s.json"
    betting.save_strategy(Strategy(min_edge=0.08, kelly_fraction=0.5), path)
    loaded, source = betting.load_strategy(path)
    assert loaded.min_edge == 0.08 and loaded.kelly_fraction == 0.5 and source == str(path)
    path.write_text(json.dumps({"min_egde": 0.1}))
    with pytest.raises(ValueError):
        betting.load_strategy(path)
    with pytest.raises(FileNotFoundError):
        betting.load_strategy(tmp_path / "missing.json")
    with pytest.raises(ValueError):
        Strategy(max_stake=5000)
