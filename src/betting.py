"""From probabilities to a bet: edge, expected profit, Kelly sizing, selection.

Course rules this module encodes
--------------------------------
* A bet of ``s`` dollars at price ``p`` pays ``s / p`` if it wins, 0 otherwise,
  so with win probability ``q`` the expected profit is ``s * q / p - s``.
* Virtual bankroll 1,000 dollars, at most 200 dollars on one event, exactly
  five bets, cash may stay unused.

Everything tunable sits in ``Strategy``. The defaults committed here are
neutral illustration values. The numbers the team actually trades with are
read from a local, git-ignored ``strategy.local.json`` (see
``strategy.example.json``) so they never reach the public repository.

Prices
------
A YES contract is bought at the ask. A NO contract costs ``1 - yes_bid``.
Both are the price a buyer really pays, so the bid/ask spread is always
charged. ``fee_rate`` adds Kalshi's taker fee (0.07 * p * (1 - p) dollars per
contract for this series) on top; the course game has no fee, so the default
is 0 and the fee is used as a stress test in the back-test.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd

KALSHI_TAKER_FEE_RATE = 0.07
STRATEGY_FILE_ENV = "STRATEGY_FILE"
DEFAULT_STRATEGY_FILE = "strategy.local.json"


@dataclass(frozen=True)
class Strategy:
    """Every knob of the betting rule in one place."""

    bankroll: float = 1000.0        # course rule
    max_stake: float = 200.0        # course rule: 20% of the bankroll per event
    total_bets: int = 5             # course rule
    min_stake: float = 20.0         # used when a bet is forced by the calendar
    forced_edge_tolerance: float = 0.02  # a forced bet may give up this much edge for a likelier side
    kelly_fraction: float = 0.25    # share of the full-Kelly stake actually bet
    min_edge: float = 0.05          # required (our probability - price paid)
    market_weight: float = 0.5      # 0 = trust the model, 1 = trust the market
    min_win_prob: float = 0.0       # only take sides at least this likely to win (helps the Brier score)
    min_price: float = 0.05         # skip lottery tickets ...
    max_price: float = 0.95         # ... and pennies in front of a steamroller
    max_spread: float = 0.10        # skip markets nobody is quoting properly
    fee_rate: float = 0.0           # 0 = course rules, 0.07 = real Kalshi taker fee
    decision: str = "D-1 16:00"     # when the bet is placed (see kalshi_history.DECISION_TIMES)

    def __post_init__(self):
        if not 0 < self.max_stake <= self.bankroll:
            raise ValueError("max_stake must be positive and at most the bankroll")
        if not 0 <= self.kelly_fraction <= 1:
            raise ValueError("kelly_fraction must be in [0, 1]")
        if not 0 <= self.market_weight <= 1:
            raise ValueError("market_weight must be in [0, 1]")
        if not 0 <= self.min_win_prob < 1:
            raise ValueError("min_win_prob must be in [0, 1)")
        if not 0 <= self.min_price < self.max_price <= 1:
            raise ValueError("need 0 <= min_price < max_price <= 1")
        if not 0 <= self.min_stake <= self.max_stake:
            raise ValueError("min_stake must be between 0 and max_stake")


def load_strategy(path=None) -> tuple[Strategy, str]:
    """Strategy from ``path``, ``$STRATEGY_FILE`` or ``strategy.local.json``.

    Returns the strategy and a short description of where it came from, so
    every report can say which parameters produced it. Unknown keys are an
    error: a typo must not silently fall back to a default.
    """
    candidate = path or os.getenv(STRATEGY_FILE_ENV) or DEFAULT_STRATEGY_FILE
    file = Path(candidate)
    if not file.exists():
        if path or os.getenv(STRATEGY_FILE_ENV):
            raise FileNotFoundError(f"Strategy file not found: {file}")
        return Strategy(), "built-in example defaults"
    values = json.loads(file.read_text(encoding="utf-8"))
    values = {k: v for k, v in values.items() if not k.startswith("_")}
    unknown = set(values) - {f.name for f in fields(Strategy)}
    if unknown:
        raise ValueError(f"Unknown strategy keys in {file}: {sorted(unknown)}")
    return Strategy(**values), str(file)


def save_strategy(strategy: Strategy, path) -> None:
    Path(path).write_text(json.dumps(asdict(strategy), indent=2) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# Single-bet arithmetic
# --------------------------------------------------------------------------- #
def kalshi_fee(price: float, contracts: float, rate: float = KALSHI_TAKER_FEE_RATE) -> float:
    """Kalshi taker fee for one order, rounded up to the next cent."""
    return math.ceil(rate * contracts * price * (1 - price) * 100 - 1e-9) / 100


def effective_price(price, fee_rate: float = 0.0):
    """Cost of one contract including the per-contract fee."""
    price = np.asarray(price, dtype=float)
    return price + fee_rate * price * (1 - price)


def expected_profit(stake, win_prob, price):
    """Course formula: ``s * q / p - s``."""
    return np.asarray(stake, dtype=float) * (np.asarray(win_prob, dtype=float) / np.asarray(price, dtype=float) - 1.0)


def realised_profit(stake, price, won):
    """Profit of a settled bet: ``s / p - s`` if it won, ``-s`` if it lost."""
    stake, price = np.asarray(stake, dtype=float), np.asarray(price, dtype=float)
    return np.where(np.asarray(won, dtype=bool), stake / price - stake, -stake)


def kelly_fraction_of_bankroll(win_prob, price):
    """Full-Kelly share of the bankroll for a binary contract bought at ``price``.

    Maximises expected log wealth: ``f* = (q - p) / (1 - p)``; 0 without edge.
    """
    win_prob, price = np.asarray(win_prob, dtype=float), np.asarray(price, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        fraction = (win_prob - price) / (1 - price)
    return np.where((price > 0) & (price < 1), np.clip(fraction, 0.0, 1.0), 0.0)


def stake_size(win_prob, price, strategy: Strategy):
    """Fractional Kelly on the full bankroll, capped at the per-event limit.

    Rounded down to whole dollars; that is how the stake goes into the email.
    """
    raw = strategy.kelly_fraction * kelly_fraction_of_bankroll(win_prob, price) * strategy.bankroll
    return np.floor(np.minimum(raw, strategy.max_stake) + 1e-9)


def expected_log_growth(stake, win_prob, price, bankroll: float):
    """Expected log growth of the bankroll from one bet (what Kelly maximises)."""
    f = np.asarray(stake, dtype=float) / bankroll
    q, p = np.asarray(win_prob, dtype=float), np.asarray(price, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return q * np.log1p(f * (1 / p - 1)) + (1 - q) * np.log1p(-f)


# --------------------------------------------------------------------------- #
# Probabilities: model, market and the blend of the two
# --------------------------------------------------------------------------- #
def market_implied_probabilities(yes_bid, yes_ask) -> np.ndarray:
    """Bid/ask midpoints of one event's bins, rescaled to sum to 1."""
    bid, ask = np.asarray(yes_bid, dtype=float), np.asarray(yes_ask, dtype=float)
    if (bid.shape != ask.shape or bid.ndim != 1 or not np.isfinite(bid).all()
            or not np.isfinite(ask).all() or ((bid < 0) | (ask > 1) | (bid > ask) | (ask == 0) | (bid == 1) | ((bid == 0) & (ask == 1))).any()):
        raise ValueError("Invalid book: require finite 0 <= YES bid <= YES ask <= 1")
    mid = (bid + ask) / 2
    total = mid.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Need finite, positive quotes for every bin")
    return mid / total


def blend_probabilities(model_prob, market_prob, market_weight: float) -> np.ndarray:
    """Linear pool. ``market_weight`` is how much we defer to the market."""
    model_prob, market_prob = np.asarray(model_prob, dtype=float), np.asarray(market_prob, dtype=float)
    return (1 - market_weight) * model_prob + market_weight * market_prob


# --------------------------------------------------------------------------- #
# Candidate bets for one event
# --------------------------------------------------------------------------- #
CANDIDATE_COLUMNS = [
    "ticker", "label", "side", "price", "price_with_fee", "win_prob", "model_prob_yes", "market_prob_yes",
    "edge", "expected_return", "kelly_full", "stake", "expected_profit", "expected_log_growth",
    "spread", "tradeable", "passes",
]


def candidate_bets(table: pd.DataFrame, strategy: Strategy) -> pd.DataFrame:
    """Both sides of every bin of one event, priced and sized.

    ``table`` needs one row per bin with ``model_prob``, ``yes_bid``,
    ``yes_ask`` plus ``ticker`` and ``label``. Output columns:

    win_prob         blended probability that this side wins (what goes in the email)
    price            what a buyer pays per 1 dollar of payout (ask side)
    edge             win_prob - price_with_fee
    expected_return  expected profit per dollar staked, ``q / p - 1``
    stake            fractional-Kelly stake in dollars, capped
    tradeable        quote is two-sided, tight enough and inside the price band
    passes           tradeable, edge >= min_edge, win_prob >= min_win_prob and
                     stake >= min_stake
    """
    bins = table.reset_index(drop=True)
    market = market_implied_probabilities(bins["yes_bid"], bins["yes_ask"])
    model = bins["model_prob"].to_numpy(float)
    if not np.isfinite(model).all() or (model < 0).any() or not np.isclose(model.sum(), 1):
        raise ValueError("Invalid model probabilities")
    blended = blend_probabilities(model, market, strategy.market_weight)
    if "observed_so_far_f" in bins and bins["observed_so_far_f"].notna().any():
        blended = np.where(bins["high_f"] < bins["observed_so_far_f"], 0, blended)
        if blended.sum() <= 0:
            raise ValueError("Market blend conflicts with the observed floor")
        blended /= blended.sum()
    bid, ask = bins["yes_bid"].to_numpy(float), bins["yes_ask"].to_numpy(float)
    spread = ask - bid
    rows = []
    for side, price, win_prob in (("YES", ask, blended), ("NO", 1 - bid, 1 - blended)):
        cost = effective_price(price, strategy.fee_rate)
        stake = stake_size(win_prob, cost, strategy)
        tradeable = ((bid > 0) & (ask < 1) & (spread <= strategy.max_spread + 1e-9)
                     & (price >= strategy.min_price - 1e-9) & (price <= strategy.max_price + 1e-9))
        size_col = "yes_ask_size" if side == "YES" else "yes_bid_size"
        if size_col in bins:
            size = bins[size_col].to_numpy(float)
            tradeable &= np.isnan(size) | (size > 0)
        edge = win_prob - cost
        rows.append(pd.DataFrame({
            "ticker": bins["ticker"] if "ticker" in bins else None, "label": bins["label"], "side": side,
            "price": price, "price_with_fee": cost, "win_prob": win_prob,
            "model_prob_yes": model, "market_prob_yes": market,
            "edge": edge, "expected_return": win_prob / cost - 1, "kelly_full": kelly_fraction_of_bankroll(win_prob, cost),
            "stake": stake, "expected_profit": expected_profit(stake, win_prob, cost),
            "expected_log_growth": expected_log_growth(stake, win_prob, cost, strategy.bankroll),
            "spread": spread, "tradeable": tradeable,
            "passes": (tradeable & (edge >= strategy.min_edge - 1e-9) & (win_prob >= strategy.min_win_prob - 1e-9)
                       & (stake >= max(strategy.min_stake, 1.0))),
        }))
    return pd.concat(rows, ignore_index=True)[CANDIDATE_COLUMNS]


def choose_bet(candidates: pd.DataFrame, strategy: Strategy, must_bet: bool = False) -> pd.Series | None:
    """The single bet to place on this event, or ``None`` for "no bet today".

    Normal days: among candidates that pass every filter, take the one with
    the highest expected log growth at its Kelly stake.

    Forced days (``must_bet``; the calendar is running out and a missing bet
    is scored as a 50% forecast with no stake): nothing has a real edge, so
    the aim is to lose as little as possible on both scores. Among tradeable
    candidates whose edge is within ``forced_edge_tolerance`` of the best
    one, take the side most likely to win (good for the Brier score), staking
    its Kelly amount but at least ``min_stake``. If the book is so thin that
    nothing is tradeable, return no bet.
    """
    passing = candidates[candidates["passes"]]
    if len(passing):
        return passing.sort_values("expected_log_growth", ascending=False).iloc[0]
    if not must_bet:
        return None
    pool = candidates[candidates["tradeable"]]
    if pool.empty:
        return None
    near_best = pool[pool["edge"] >= pool["edge"].max() - strategy.forced_edge_tolerance]
    forced = near_best.sort_values(["win_prob", "edge"], ascending=False).iloc[0].copy()
    forced["stake"] = max(float(forced["stake"]), strategy.min_stake)
    forced["expected_profit"] = float(expected_profit(forced["stake"], forced["win_prob"], forced["price_with_fee"]))
    forced["expected_log_growth"] = float(expected_log_growth(forced["stake"], forced["win_prob"],
                                                              forced["price_with_fee"], strategy.bankroll))
    return forced


def must_bet_today(bets_placed: int, events_left_including_today: int, strategy: Strategy) -> bool:
    """True when skipping today would make five bets impossible."""
    return strategy.total_bets - bets_placed >= events_left_including_today
