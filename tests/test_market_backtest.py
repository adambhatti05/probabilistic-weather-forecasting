import numpy as np
import pandas as pd
import pytest

from src import market_backtest as mb
from src.betting import Strategy


def test_newest_public_run_respects_the_publication_delay():
    runs = pd.DataFrame({"runtime_utc": pd.to_datetime(["2025-12-09 12:00", "2025-12-09 18:00", "2025-12-10 00:00"]),
                         "forecast_f": [40.0, 41.0, 42.0]})
    decision = pd.Timestamp("2025-12-09 21:00")
    assert mb.newest_public_run(runs, decision, delay_hours=2)["forecast_f"] == 41   # 18Z run is 3 h old
    assert mb.newest_public_run(runs, decision, delay_hours=4)["forecast_f"] == 40   # too fresh under a 4 h delay
    assert mb.newest_public_run(runs, pd.Timestamp("2025-12-09 13:00"), delay_hours=2) is None


def _comparison(n_days=90, seed=0, decision="D-1 16:00"):
    """Synthetic history: 3 bins per day; the model is right, the market is noisy."""
    rng = np.random.default_rng(seed)
    rows = []
    for i, day in enumerate(pd.date_range("2025-11-01", periods=n_days, freq="D")):
        truth = rng.dirichlet([4, 4, 4])
        winner = rng.choice(3, p=truth)
        market = np.clip(truth + rng.normal(0, 0.12, 3), 0.03, 0.9)
        market = market / market.sum()
        for b in range(3):
            rows.append({"decision": decision, "target_date": day, "event_ticker": f"E{i}", "ticker": f"E{i}-B{b}",
                         "label": f"bin {b}", "low_f": [-np.inf, 40.0, 42.0][b], "high_f": [39.0, 41.0, np.inf][b],
                         "model": truth[b], "market": market[b], "naive_sd3": 1 / 3, "climatology": 1 / 3,
                         "yes_bid": round(market[b] - 0.01, 2), "yes_ask": round(market[b] + 0.01, 2),
                         "outcome": float(b == winner), "lead_hours": 30})
    return pd.DataFrame(rows)


def test_blend_weight_uses_only_earlier_events():
    base = mb.add_walk_forward_blend(_comparison(), min_history=20)
    assert (base["blend_market_weight"].iloc[:20 * 3] == 0.5).all()        # not enough history yet: default
    assert base["blend_market_weight"].iloc[-1] < 0.5                      # learns that the model is better
    assert np.allclose(base["blend"], (1 - base["blend_market_weight"]) * base["model"] + base["blend_market_weight"] * base["market"])
    # Rewriting the last 30 days (outcomes included) must not change any earlier weight.
    changed = _comparison()
    late = changed["target_date"] >= changed["target_date"].max() - pd.Timedelta(days=29)
    changed.loc[late, "model"] = 1 / 3
    changed.loc[late, "outcome"] = np.tile([1.0, 0.0, 0.0], int(late.sum() / 3))
    again = mb.add_walk_forward_blend(changed, min_history=20)
    early = ~late.to_numpy()
    assert np.array_equal(base.loc[early, "blend_market_weight"].to_numpy(), again.loc[early, "blend_market_weight"].to_numpy())


def test_best_blend_weight_finds_the_better_source():
    good, bad = np.full(200, 0.6), np.full(200, 0.2)
    assert mb.best_blend_weight(good, bad) == 0.0
    assert mb.best_blend_weight(bad, good) == 1.0


def test_event_scores_match_hand_computation():
    one_day = _comparison(1)
    one_day[["model", "market", "outcome"]] = [[0.5, 0.2, 0.0], [0.3, 0.5, 1.0], [0.2, 0.3, 0.0]]
    scores = mb.event_scores(one_day, sources=("model", "market")).iloc[0]
    assert scores["brier_model"] == pytest.approx((0.25 + 0.49 + 0.04) / 3)
    assert scores["brier_market"] == pytest.approx((0.04 + 0.25 + 0.09) / 3)
    assert scores["log_model"] == pytest.approx(-np.log(0.3))


def test_simulated_bets_settle_correctly_and_a_good_model_makes_money():
    comparison = mb.add_walk_forward_blend(_comparison(300))
    strategy = Strategy(market_weight=0.0, min_edge=0.05, kelly_fraction=0.25)
    bets = mb.simulate_daily_bets(comparison, strategy)
    assert len(bets) > 100
    outcome = comparison.set_index("ticker")["outcome"]
    yes_won = outcome.loc[bets["ticker"]].to_numpy() == 1
    assert (bets["won"].to_numpy() == np.where(bets["side"] == "YES", yes_won, ~yes_won)).all()
    won, lost = bets[bets["won"]], bets[~bets["won"]]
    assert np.allclose(won["profit"], won["stake"] / won["price"] - won["stake"])
    assert np.allclose(lost["profit"], -lost["stake"])
    assert (bets["stake"] <= strategy.max_stake).all() and (bets["edge"] >= strategy.min_edge - 1e-9).all()
    summary = mb.summarise_bets(bets, 300)
    assert summary["profit"] > 0 and summary["roi"] > 0
    # Deferring completely to the market means never betting.
    assert mb.simulate_daily_bets(comparison, Strategy(market_weight=1.0)).empty


def test_the_fee_only_makes_things_worse():
    comparison = mb.add_walk_forward_blend(_comparison(200))
    free = mb.simulate_daily_bets(comparison, Strategy(market_weight=0.0))
    paid = mb.simulate_daily_bets(comparison, Strategy(market_weight=0.0, fee_rate=0.07))
    assert len(paid) <= len(free)
    assert (paid["price_with_fee"] > paid["price"]).all()


def test_game_replay_places_five_bets_and_forces_when_days_run_out():
    comparison = mb.add_walk_forward_blend(_comparison(60))
    picky = Strategy(market_weight=0.0, min_edge=0.60)   # nothing ever passes: every bet must be forced
    games = mb.simulate_games(comparison, picky, window_days=14)
    assert len(games) == 60 - 14 + 1
    assert (games["bets"] == 5).all() and (games["forced_bets"] == 5).all()
    assert (games["staked"] >= 5 * picky.min_stake).all() and (games["staked"] <= 5 * picky.max_stake).all()
    normal = mb.simulate_games(comparison, Strategy(market_weight=0.0), window_days=14)
    assert (normal["bets"] == 5).all() and (normal["staked"] <= 1000).all()
    assert normal["brier"].between(0, 1).all()


def test_bootstrap_interval_contains_the_mean():
    mean, low, high = mb.bootstrap_mean_ci(np.arange(100.0))
    assert low < mean < high and mean == pytest.approx(49.5)
    assert all(np.isnan(v) for v in mb.bootstrap_mean_ci([]))
