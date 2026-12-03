"""Model versus market on past events, and what the betting rule would have earned.

Run with (after ``src.build_dataset`` and ``src.kalshi_history``)::

    python -m src.market_backtest
    python -m src.market_backtest --strategy strategy.local.json

For every settled event and each decision time the script

1. takes the newest NBM run that was already public (``RUN_DELAY_HOURS``
   after its nominal time), fits the error model on days verified before that
   run, and computes the six bin probabilities;
2. reads the Kalshi bid/ask that was on screen at the same moment;
3. scores model, market and a blend of the two on the settled outcome;
4. applies the betting rule in ``src.betting`` and settles each bet.

Nothing in a prediction can see its own outcome: the model is re-fitted for
every day on earlier days only, the blend weight is re-estimated on earlier
events only, and prices are the quote at the decision time, bought at the ask.

Outputs (``data/processed/``)
-----------------------------
market_comparison.csv        one row per (event, decision time, bin)
market_scores.csv            Brier / log score per decision time and source
market_score_differences.csv paired model-minus-market differences with CIs
market_calibration.csv       reliability tables
bet_backtest.csv             every simulated bet
bet_backtest_summary.csv     P&L by period and fee assumption
bet_sensitivity.csv          P&L across rule parameters
game_simulation.csv          five-bets-in-two-weeks replays
market_*.png                 the figures
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from src import betting
from src import evaluation as ev
from src.build_dataset import PRIMARY_MODEL, HourlyObs, load_hourly_obs, load_observed, load_pairs
from src.climatology import climatology_distribution
from src.config import BASELINE_FORECAST_STD_F, PROCESSED_DATA_DIR
from src.error_model import ForecastErrorModel, select_training
from src.kalshi_history import DECISION_TIMES, load_quotes
from src.predict import DEFAULT_SPEC, MIN_TRAIN, RUN_DELAY_HOURS, newest_public_run
from src.probability_model import HighDistribution, bin_probabilities, bins_partition_integers
from src.validate_model import FITTED_SPECS, issue_date

OBS_DELAY_MINUTES = 15  # an hourly report is public within minutes of its time stamp
HOLDOUT_START = "2025-11-01"  # rule parameters may be tuned before this date, never after
BLEND_GRID = np.round(np.linspace(0, 1, 21), 2)
MIN_BLEND_HISTORY = 60     # events needed before the blend weight is estimated
MIN_CALIBRATION_COUNT = 15 # reliability points with fewer cases are noise and are not drawn
TIGHT_SPREAD = 0.10        # an event is "tightly quoted" when no bin's bid/ask spread exceeds this
PROB_FLOOR = 0.005         # log score floor: half a cent, the smallest quote there is
# "model_basic" is the earlier specification (NBM and GFS only, no thermometer
# readings); it is kept in every table to show what the extra data bought.
SOURCES = ("model", "model_basic", "market", "blend", "naive_sd3", "climatology")
BASIC_SPEC = FITTED_SPECS["empirical_gfs"]
COLORS = {"model": "#257de0", "market": "#f47230", "blend": "#00b894", "model_basic": "#8a8f98"}
LABELS = {"model": "model", "market": "market", "blend": "blend", "model_basic": "earlier model (NBM + GFS only)"}


# --------------------------------------------------------------------------- #
# 1. Model probabilities at the decision times
# --------------------------------------------------------------------------- #
def complete_quote_groups(quotes: pd.DataFrame):
    """Yield (event, decision, bins) where every bin has a two-sided number."""
    for (event, decision), group in quotes.groupby(["event_ticker", "decision"], sort=False):
        group = group.sort_values("low_f")
        if (len(group) != 6 or group["ticker"].nunique() != 6 or not bins_partition_integers(group)
                or group["decision_utc"].nunique() != 1 or group["target_date"].nunique() != 1
                or not group["result"].isin(["yes", "no"]).all() or group["result"].eq("yes").sum() != 1):
            continue
        if group[["yes_bid", "yes_ask"]].isna().any().any() or (group["yes_bid"] + group["yes_ask"]).sum() <= 0:
            continue
        try:
            betting.market_implied_probabilities(group["yes_bid"], group["yes_ask"])
        except ValueError:
            continue
        age = group["decision_utc"] - group["quote_utc"]
        if not age.between(pd.Timedelta(0), pd.Timedelta(hours=1)).all():
            continue
        yield event, decision, group


def build_comparison(pairs: pd.DataFrame, observed: pd.DataFrame, quotes: pd.DataFrame, spec: dict | None = None,
                     delay_hours: float = RUN_DELAY_HOURS, season_window_days: int = 45,
                     lookback_years: float = 5.0, min_train: int = MIN_TRAIN,
                     hourly_obs: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per (event, decision time, bin): model, baselines, market, outcome.

    With ``hourly_obs`` and a model that uses the observed floor, a decision
    taken on the event day itself also knows the highest reading up to the
    decision (``observed_so_far_f``): the high cannot end below it, so the
    model's distribution is cut off there.
    """
    spec = DEFAULT_SPEC if spec is None else spec
    nbs = pairs[(pairs["model"] == PRIMARY_MODEL) & pairs["forecast_f"].notna()]
    verified = nbs[nbs["observed_f"].notna()]
    runs_by_target = {day: group for day, group in nbs.groupby("target_date")}
    hourly = HourlyObs(hourly_obs) if hourly_obs is not None and len(hourly_obs) else None
    fits, climatologies, frames = {}, {}, []
    for event, decision, bins in complete_quote_groups(quotes):
        target, decision_utc = bins["target_date"].iloc[0], bins["decision_utc"].iloc[0]
        runs = runs_by_target.get(target)
        run = newest_public_run(runs, decision_utc, delay_hours) if runs is not None else None
        if run is None:
            continue
        key = (run["runtime_utc"], target)
        if key not in fits:
            as_of = issue_date(run["runtime_utc"])
            train = select_training(verified, as_of, target, int(run["lead_hours"]), season_window_days, lookback_years,
                                    known_at_utc=run["runtime_utc"])
            if len(train) < min_train:
                fits[key] = None
            else:
                model = ForecastErrorModel(**spec).fit_frame(train)
                basic = model if spec == BASIC_SPEC else ForecastErrorModel(**BASIC_SPEC).fit_frame(train)
                if as_of not in climatologies:
                    climatologies[as_of] = climatology_distribution(observed, as_of)
                raw = run["fcst_max_f"] if np.isfinite(run["fcst_max_f"]) else run["forecast_f"]
                fits[key] = (model.predict_row(run), basic.predict_row(run),
                             HighDistribution.from_normal(raw, BASELINE_FORECAST_STD_F), climatologies[as_of], len(train))
        if fits[key] is None:
            continue
        dist, basic, naive, climatology, n_train = fits[key]
        seen = np.nan
        if (decision_utc - pd.Timedelta(hours=5)).normalize() == target:
            if hourly is None:
                continue
            seen = float(hourly.max_so_far([target], [decision_utc - pd.Timedelta(minutes=OBS_DELAY_MINUTES)])[0])
            if not np.isfinite(seen):
                continue
            try:
                dist, basic = dist.floored_at(seen), basic.floored_at(seen)
            except ValueError:
                continue  # the live command would refuse this inconsistent forecast
        table = bin_probabilities(dist, bins).rename(columns={"model_prob": "model"})
        table["model_basic"] = bin_probabilities(basic, bins)["model_prob"].to_numpy()
        table["naive_sd3"] = bin_probabilities(naive, bins)["model_prob"].to_numpy()
        table["climatology"] = bin_probabilities(climatology, bins)["model_prob"].to_numpy()
        table["market"] = betting.market_implied_probabilities(table["yes_bid"], table["yes_ask"])
        table["outcome"] = (table["result"] == "yes").astype(float)
        table["event_max_spread"] = float((table["yes_ask"] - table["yes_bid"]).max())
        table["run_utc"], table["lead_hours"] = run["runtime_utc"], int(run["lead_hours"])
        table["forecast_f"], table["model_mean_f"], table["n_train"] = run["forecast_f"], dist.mean, n_train
        table["observed_f"], table["observed_so_far_f"] = run["observed_f"], seen
        frames.append(table)
    if not frames:
        raise ValueError("No event could be compared; run src.build_dataset and src.kalshi_history first")
    out = pd.concat(frames, ignore_index=True)
    return add_walk_forward_blend(out)


def settlement_agreement(comparison: pd.DataFrame) -> pd.DataFrame:
    """How often Kalshi's winning bin is the bin that contains our CLI high.

    The model is trained on NWS CLI highs. If Kalshi settled on something
    else, a well-calibrated model could still lose money, so this is checked
    on every event, per season.
    """
    one = comparison.drop_duplicates(["target_date", "ticker"])
    one = one[one["observed_f"].notna()]
    one = one.assign(cli_bin=((one["low_f"] <= one["observed_f"]) & (one["observed_f"] <= one["high_f"])).astype(float))
    per_event = one.groupby("target_date").apply(lambda g: bool((g["cli_bin"] == g["outcome"]).all()), include_groups=False)
    seasons = season_label(per_event.index.to_series())
    rows = [{"period": "all", "events": len(per_event), "agree": int(per_event.sum()), "share": float(per_event.mean())}]
    for season in sorted(seasons.unique()):
        part = per_event[(seasons == season).to_numpy()]
        rows.append({"period": f"season {season}", "events": len(part), "agree": int(part.sum()), "share": float(part.mean())})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 2. Blending model and market, estimated on earlier events only
# --------------------------------------------------------------------------- #
def winner_probabilities(comparison: pd.DataFrame, column: str) -> pd.Series:
    """Probability each source gave to the bin that happened, per (event, decision)."""
    won = comparison[comparison["outcome"] == 1]
    return won.set_index(["decision", "target_date"])[column]


def best_blend_weight(model_p: np.ndarray, market_p: np.ndarray, grid=BLEND_GRID) -> float:
    """Market weight that minimises the log score of the winning-bin probabilities."""
    losses = [-np.mean(np.log(np.clip((1 - w) * model_p + w * market_p, PROB_FLOOR, 1))) for w in grid]
    return float(grid[int(np.argmin(losses))])


def add_walk_forward_blend(comparison: pd.DataFrame, min_history: int = MIN_BLEND_HISTORY, default_weight: float = 0.5,
                           tight_spread: float = TIGHT_SPREAD) -> pd.DataFrame:
    """Add ``blend`` and ``blend_market_weight`` columns.

    For each target day the weight is fitted on events that settled strictly
    earlier, separately per decision time. Only tightly quoted events are
    used for fitting: with a 50-cent spread the midpoint is not an opinion,
    and learning from it would understate how good a real market is. Until
    ``min_history`` such events exist the weight is ``default_weight``.
    """
    out = comparison.copy()
    out["blend_market_weight"] = default_weight
    spread = out["event_max_spread"] if "event_max_spread" in out else pd.Series(0.0, index=out.index)
    for decision, group in out.groupby("decision"):
        won = group[(group["outcome"] == 1) & (spread.loc[group.index] <= tight_spread + 1e-9)].sort_values("target_date")
        days = won["target_date"].to_numpy()
        model_p, market_p = won["model"].to_numpy(), won["market"].to_numpy()
        weights = {}
        for day in np.sort(group["target_date"].unique()):
            # Events before day - 1 have settled by the time we bet on `day`.
            n_known = int(np.searchsorted(days, day - np.timedelta64(1, "D"), side="left"))
            weights[day] = best_blend_weight(model_p[:n_known], market_p[:n_known]) if n_known >= min_history else default_weight
        out.loc[group.index, "blend_market_weight"] = group["target_date"].map(weights).fillna(default_weight).to_numpy()
    out["blend"] = (1 - out["blend_market_weight"]) * out["model"] + out["blend_market_weight"] * out["market"]
    if "observed_so_far_f" in out:
        out.loc[out["high_f"] < out["observed_so_far_f"], "blend"] = 0
        out["blend"] /= out.groupby(["decision", "target_date"])["blend"].transform("sum")
    return out


# --------------------------------------------------------------------------- #
# 3. Scores
# --------------------------------------------------------------------------- #
def event_scores(comparison: pd.DataFrame, sources=SOURCES) -> pd.DataFrame:
    """Per (decision, event): bin-averaged Brier and log score of each source."""
    rows = []
    for (decision, target), group in comparison.groupby(["decision", "target_date"]):
        row = {"decision": decision, "target_date": target, "lead_hours": group["lead_hours"].iloc[0], "n_bins": len(group),
               "max_spread": group["event_max_spread"].iloc[0] if "event_max_spread" in group else np.nan}
        outcome = group["outcome"].to_numpy()
        for source in (name for name in sources if name in group):
            probs = group[source].to_numpy()
            row[f"brier_{source}"] = float(np.mean((probs - outcome) ** 2))
            row[f"log_{source}"] = float(-np.log(np.clip(probs[outcome == 1].sum(), PROB_FLOOR, 1)))
        rows.append(row)
    return pd.DataFrame(rows)


def score_table(scores: pd.DataFrame, sources=SOURCES) -> pd.DataFrame:
    rows = []
    for decision in DECISION_TIMES:
        group = scores[scores["decision"] == decision]
        for source in sources:
            if len(group) and f"brier_{source}" in group:
                rows.append({"decision": decision, "source": source, "events": len(group),
                             "median_lead_h": float(group["lead_hours"].median()),
                             "brier": group[f"brier_{source}"].mean(), "log_score": group[f"log_{source}"].mean()})
    return pd.DataFrame(rows, columns=["decision", "source", "events", "median_lead_h", "brier", "log_score"])


def bootstrap_mean_ci(values, n_boot: int = 4000, level: float = 0.95, seed: int = 0) -> tuple[float, float, float]:
    """Mean and percentile bootstrap interval, resampling whole days."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, values.size, size=(n_boot, values.size))].mean(axis=1)
    tail = (1 - level) / 2
    return float(values.mean()), float(np.quantile(means, tail)), float(np.quantile(means, 1 - tail))


def score_differences(scores: pd.DataFrame,
                      pairs=(("model", "market"), ("blend", "market"), ("model", "model_basic"))) -> pd.DataFrame:
    """Paired score differences (first minus second; negative = first is better)."""
    rows = []
    pairs = [(first, second) for first, second in pairs if f"brier_{first}" in scores and f"brier_{second}" in scores]
    periods = period_masks(scores["target_date"])
    for decision in DECISION_TIMES:
        for period, mask in periods.items():
            group = scores[(scores["decision"] == decision) & mask]
            if group.empty:
                continue
            for first, second in pairs:
                for metric in ("brier", "log"):
                    mean, low, high = bootstrap_mean_ci(group[f"{metric}_{first}"] - group[f"{metric}_{second}"])
                    rows.append({"decision": decision, "period": period, "comparison": f"{first} - {second}",
                                 "metric": metric, "events": len(group), "difference": mean, "ci_low": low, "ci_high": high,
                                 "first_better_share": float((group[f"{metric}_{first}"] < group[f"{metric}_{second}"]).mean())})
    return pd.DataFrame(rows)


def calibration_tables(comparison: pd.DataFrame, decision: str, sources=("model", "market", "blend"), bins: int = 10) -> pd.DataFrame:
    subset = comparison[comparison["decision"] == decision]
    if subset.empty:
        return pd.DataFrame(columns=["source", "bin", "forecast_count", "mean_probability", "observed_frequency"])
    frames = []
    for source in sources:
        table = ev.calibration_table(np.clip(subset[source].to_numpy(), 0, 1), subset["outcome"].to_numpy(), bins=bins)
        table.insert(0, "source", source)
        frames.append(table)
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------- #
# 4. Betting simulation
# --------------------------------------------------------------------------- #
BET_COLUMNS = ["target_date", "event_ticker", "decision", "ticker", "label", "side", "price", "price_with_fee",
               "win_prob", "model_prob_yes", "market_prob_yes", "edge", "stake", "expected_profit", "won", "profit", "forced"]


def event_tables(comparison: pd.DataFrame, decision: str) -> list[pd.DataFrame]:
    subset = comparison[comparison["decision"] == decision]
    return [group.rename(columns={"model": "model_prob"}) for _, group in subset.sort_values("target_date").groupby("target_date")]


def settle(bet: pd.Series, table: pd.DataFrame, forced: bool = False) -> dict:
    """Attach the outcome and the realised profit to a chosen bet."""
    yes_won = bool(table.loc[table["ticker"] == bet["ticker"], "outcome"].iloc[0] == 1)
    won = yes_won if bet["side"] == "YES" else not yes_won
    row = {column: bet[column] for column in BET_COLUMNS if column in bet.index}
    row.update({"target_date": table["target_date"].iloc[0], "event_ticker": table["event_ticker"].iloc[0],
                "decision": table["decision"].iloc[0], "won": won, "forced": forced,
                "profit": float(betting.realised_profit(bet["stake"], bet["price_with_fee"], won))})
    return row


def simulate_daily_bets(comparison: pd.DataFrame, strategy: betting.Strategy) -> pd.DataFrame:
    """At most one bet per event, every day, with a fixed bankroll (no compounding)."""
    rows = []
    for table in event_tables(comparison, strategy.decision):
        bet = betting.choose_bet(betting.candidate_bets(table, strategy), strategy)
        if bet is not None:
            rows.append(settle(bet, table))
    return pd.DataFrame(rows, columns=BET_COLUMNS)


def summarise_bets(bets: pd.DataFrame, n_events: int) -> dict:
    if bets.empty:
        return {"events": n_events, "bets": 0, "hit_rate": np.nan, "mean_win_prob": np.nan,
                "roi": np.nan, "bet_brier": np.nan, "staked": 0.0, "profit": 0.0}
    roi, low, high = bootstrap_mean_ci(bets["profit"] / bets["stake"])
    return {
        "events": n_events, "bets": len(bets), "bet_share": len(bets) / max(n_events, 1),
        "hit_rate": float(bets["won"].mean()), "mean_win_prob": float(bets["win_prob"].mean()),
        "mean_price": float(bets["price_with_fee"].mean()), "mean_stake": float(bets["stake"].mean()),
        "staked": float(bets["stake"].sum()), "expected_profit": float(bets["expected_profit"].sum()),
        "profit": float(bets["profit"].sum()), "roi": float(bets["profit"].sum() / bets["stake"].sum()),
        "mean_return_per_bet": roi, "return_ci_low": low, "return_ci_high": high,
        "bet_brier": float(np.mean((bets["win_prob"] - bets["won"]) ** 2)),
    }


def season_label(dates: pd.Series) -> pd.Series:
    """Cold season a day belongs to, named by its two years: Jan 2025 -> '2024-25'."""
    start = dates.dt.year - (dates.dt.month < 7).astype(int)
    return start.astype(str) + "-" + ((start + 1) % 100).astype(str).str.zfill(2)


def period_masks(dates: pd.Series, seasons: bool = True) -> dict:
    """Boolean masks: everything, the two sides of the hold-out date, each season."""
    holdout = pd.Timestamp(HOLDOUT_START)
    masks = {"all": dates > pd.Timestamp.min, "before hold-out": dates < holdout, "hold-out": dates >= holdout}
    if seasons:
        labels = season_label(dates)
        for name in sorted(labels.unique()):
            masks[f"season {name}"] = labels == name
    return masks


def bet_summary(comparison: pd.DataFrame, strategy: betting.Strategy) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulated bets under course rules, plus the same rule paying Kalshi's fee."""
    days = comparison.loc[comparison["decision"] == strategy.decision, "target_date"].drop_duplicates()
    rows, kept = [], None
    for name, fee in (("course rules (spread, no fee)", 0.0), ("with Kalshi taker fee", betting.KALSHI_TAKER_FEE_RATE)):
        bets = simulate_daily_bets(comparison, replace(strategy, fee_rate=fee))
        if fee == 0.0:
            kept = bets
        for period, mask in period_masks(days).items():
            in_period = bets[bets["target_date"].isin(days[mask])]
            rows.append({"costs": name, "period": period, **summarise_bets(in_period, int(mask.sum()))})
    return pd.DataFrame(rows), kept


def sensitivity(comparison: pd.DataFrame, strategy: betting.Strategy,
                min_edges=(0.0, 0.03, 0.05, 0.08, 0.10, 0.15), market_weights=(0.0, 0.25, 0.5, 0.75),
                min_win_probs=(0.0, 0.5, 0.75), decisions=tuple(DECISION_TIMES)) -> pd.DataFrame:
    """P&L and bet Brier of the rule across its main parameters, split at the hold-out date.

    Two sweeps: every decision time at the strategy's own settings, and a
    grid over (market weight, minimum edge, minimum win probability) at the
    strategy's decision time. Parameters should be picked from the "before
    hold-out" rows only; the hold-out rows then show whether the choice
    survives on unseen days.
    """
    variants = [replace(strategy, decision=d) for d in decisions if d != strategy.decision]
    variants += [replace(strategy, market_weight=w, min_edge=e, min_win_prob=q)
                 for w in market_weights for e in min_edges for q in min_win_probs]
    rows = []
    for variant in variants:
        days = comparison.loc[comparison["decision"] == variant.decision, "target_date"].drop_duplicates()
        if days.empty:
            continue
        bets = simulate_daily_bets(comparison, variant)
        for period, mask in period_masks(days, seasons=False).items():
            summary = summarise_bets(bets[bets["target_date"].isin(days[mask])], int(mask.sum()))
            rows.append({"decision": variant.decision, "market_weight": variant.market_weight, "min_edge": variant.min_edge,
                         "min_win_prob": variant.min_win_prob, "period": period, **summary})
    return pd.DataFrame(rows)


def simulate_games(comparison: pd.DataFrame, strategy: betting.Strategy, window_days: int = 14) -> pd.DataFrame:
    """Replay the course game on every historical two-week window.

    In each window of ``window_days`` consecutive events the rule places
    ``strategy.total_bets`` bets: it bets when a candidate passes, skips
    otherwise, and is forced to bet once skipping would leave too few events.
    Windows overlap, so the rows are not independent draws; read the spread
    as a description of history, not as a confidence interval.
    """
    tables = event_tables(comparison, strategy.decision)
    dates = [t["target_date"].iloc[0] for t in tables]
    choices = [betting.candidate_bets(t, strategy) for t in tables]
    rows = []
    for start in range(len(tables) - window_days + 1):
        if (dates[start + window_days - 1] - dates[start]).days > window_days + 2:
            continue  # the window would jump across a gap between seasons
        placed = []
        for offset in range(window_days):
            i = start + offset
            if len(placed) >= strategy.total_bets:
                break
            forced = betting.must_bet_today(len(placed), window_days - offset, strategy)
            bet = betting.choose_bet(choices[i], strategy, must_bet=forced)
            if bet is not None:
                placed.append(settle(bet, tables[i], forced=forced and not bool(bet["passes"])))
        bets = pd.DataFrame(placed, columns=BET_COLUMNS)
        missing = strategy.total_bets - len(bets)
        brier = (np.sum((bets["win_prob"] - bets["won"]) ** 2) + 0.25 * missing) / strategy.total_bets
        rows.append({"window_start": dates[start], "window_end": dates[start + window_days - 1], "bets": len(bets),
                     "forced_bets": int(bets["forced"].sum()), "wins": int(bets["won"].sum()),
                     "staked": float(bets["stake"].sum()), "expected_profit": float(bets["expected_profit"].sum()),
                     "profit": float(bets["profit"].sum()), "final_bankroll": strategy.bankroll + float(bets["profit"].sum()),
                     "brier": float(brier)})
    return pd.DataFrame(rows)


def summarise_games(games: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for period, mask in period_masks(games["window_start"], seasons=False).items():
        group = games[mask]
        if group.empty:
            continue
        rows.append({"period": period, "windows": len(group), "mean_final": group["final_bankroll"].mean(),
                     "median_final": group["final_bankroll"].median(), "p10_final": group["final_bankroll"].quantile(0.1),
                     "p90_final": group["final_bankroll"].quantile(0.9), "share_losing": float((group["profit"] < 0).mean()),
                     "mean_expected_profit": group["expected_profit"].mean(), "mean_staked": group["staked"].mean(),
                     "mean_forced_bets": group["forced_bets"].mean(), "mean_brier": group["brier"].mean()})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 5. Figures
# --------------------------------------------------------------------------- #
def _axes(figsize):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=figsize)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(color="0.9", linewidth=0.8)
    ax.set_axisbelow(True)
    return plt, fig, ax


def plot_calibration(calibration: pd.DataFrame, decision: str, path) -> None:
    plt, fig, ax = _axes((5.6, 5.6))
    ax.plot([0, 1], [0, 1], color="0.6", linestyle="--", linewidth=1, label="perfect calibration")
    for source in ("model", "market", "blend"):
        table = calibration[(calibration["source"] == source) & (calibration["forecast_count"] >= MIN_CALIBRATION_COUNT)].dropna()
        ax.plot(table["mean_probability"], table["observed_frequency"], marker="o", markersize=5, linewidth=2,
                color=COLORS[source], label=source)
    ax.set(xlabel="Stated probability of a contract bin", ylabel="Share of bins that happened",
           title=f"Reliability at {decision} EST, tightly quoted events\n(probability ranges with fewer than {MIN_CALIBRATION_COUNT} cases not drawn)",
           xlim=(0, 1), ylim=(0, 1))
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_scores(table: pd.DataFrame, path) -> None:
    plt, fig, ax = _axes((7.2, 4.2))
    decisions = [d for d in DECISION_TIMES if d in set(table["decision"])]
    x = np.arange(len(decisions))
    for source in ("model_basic", "model", "market", "blend"):
        values = table[table["source"] == source].set_index("decision").reindex(decisions)["brier"]
        if values.notna().any():
            ax.plot(x, values, marker="o", markersize=6, linewidth=2, color=COLORS[source], label=LABELS[source],
                    linestyle="--" if source == "model_basic" else "-")
    ax.set_xticks(x, decisions)
    ax.set(xlabel="Decision time (EST; D = target day)", ylabel="Brier score per bin (lower is better)",
           title="Model, market and blend against settled outcomes (tightly quoted events)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_cumulative_profit(bets: pd.DataFrame, path, title: str) -> None:
    plt, fig, ax = _axes((7.2, 4.2))
    if len(bets):
        ordered = bets.sort_values("target_date").reset_index(drop=True)
        steps = np.arange(1, len(ordered) + 1)
        ax.plot(steps, ordered["profit"].cumsum(), color=COLORS["model"], linewidth=2, label="realised")
        ax.plot(steps, ordered["expected_profit"].cumsum(), color="0.45", linewidth=1.5, linestyle="--", label="expected (s·q/p − s)")
        holdout = int((ordered["target_date"] < pd.Timestamp(HOLDOUT_START)).sum())
        if 0 < holdout < len(ordered):
            ax.axvline(holdout + 0.5, color="0.6", linewidth=1)
            ax.annotate("hold-out starts", (holdout + 0.5, ax.get_ylim()[1]), xytext=(4, -12), textcoords="offset points", color="0.35", fontsize=9)
        ax.legend(frameon=False)
    ax.axhline(0, color="0.5", linewidth=1)
    ax.set(xlabel="Bet number (chronological)", ylabel="Cumulative profit, dollars", title=title)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_games(games: pd.DataFrame, path, bankroll: float) -> None:
    plt, fig, ax = _axes((7.2, 4.2))
    if len(games):
        ax.hist(games["final_bankroll"], bins=30, color=COLORS["model"], edgecolor="white", linewidth=1)
        ax.axvline(bankroll, color="0.35", linewidth=1.2, linestyle="--")
        ax.annotate("start", (bankroll, ax.get_ylim()[1]), xytext=(4, -12), textcoords="offset points", color="0.35", fontsize=9)
    ax.set(xlabel="Final bankroll after five bets, dollars", ylabel="Historical two-week windows",
           title="Replaying the five-bet game on past windows")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# --------------------------------------------------------------------------- #
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--experimental", action="store_true", help="compare lamp_obs against the production model")
    parser.add_argument("--strategy", default=None, help="strategy JSON (default: strategy.local.json if present)")
    parser.add_argument("--delay-hours", type=float, default=RUN_DELAY_HOURS)
    parser.add_argument("--skip-sensitivity", action="store_true")
    parser.add_argument("--end", default=None, help="last target day to include, YYYY-MM-DD")
    args = parser.parse_args(argv)

    processed = Path(PROCESSED_DATA_DIR)
    strategy, strategy_source = betting.load_strategy(args.strategy)
    pairs, observed, quotes = load_pairs(), load_observed(), load_quotes()
    if args.end:
        quotes = quotes[quotes["target_date"] <= pd.Timestamp(args.end)]
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)

    print("[1/4] Model probabilities at each decision time ...")
    comparison = build_comparison(pairs, observed, quotes, spec=FITTED_SPECS["lamp_obs"] if args.experimental else DEFAULT_SPEC, delay_hours=args.delay_hours, hourly_obs=load_hourly_obs())
    comparison.to_csv(processed / "market_comparison.csv", index=False)
    agreement = settlement_agreement(comparison)
    agreement.to_csv(processed / "settlement_agreement.csv", index=False)
    scores = event_scores(comparison)
    print(f"      {scores['target_date'].nunique()} events, {scores['target_date'].min():%Y-%m-%d} to {scores['target_date'].max():%Y-%m-%d}; "
          f"hold-out starts {HOLDOUT_START}")

    print("      Kalshi's winning bin contains our NWS CLI high on "
          f"{int(agreement['agree'].iloc[0])} of {int(agreement['events'].iloc[0])} events")

    print("\n[2/4] Scores (Brier per contract bin, log score of the winning bin; lower is better)")
    table = score_table(scores)
    tight = scores[scores["max_spread"] <= TIGHT_SPREAD + 1e-9]
    tight_table = score_table(tight)
    pd.concat([table.assign(quotes="all"), tight_table.assign(quotes="tight")]).to_csv(processed / "market_scores.csv", index=False)
    show = lambda t, value: t.pivot(index="decision", columns="source", values=value).reindex(index=list(DECISION_TIMES), columns=list(SOURCES)).round(4)  # noqa: E731
    print("All events:")
    print(show(table, "brier").assign(events=table.groupby("decision")["events"].first()).to_string())
    print(f"\nEvents where every bin was quoted with a spread of at most {TIGHT_SPREAD:.2f} (a fair test of the market):")
    print(show(tight_table, "brier").assign(events=tight_table.groupby("decision")["events"].first()).to_string())
    print("\nLog score of the winning bin, tightly quoted events:")
    print(show(tight_table, "log_score").to_string())
    differences = pd.concat([score_differences(scores).assign(quotes="all"), score_differences(tight).assign(quotes="tight")], ignore_index=True)
    differences.to_csv(processed / "market_score_differences.csv", index=False)
    print(f"\nPaired differences in Brier at {strategy.decision}, tightly quoted events (negative = first is better), 95% bootstrap interval:")
    view = differences[(differences["metric"] == "brier") & (differences["quotes"] == "tight") & (differences["decision"] == strategy.decision)]
    print(view.drop(columns=["metric", "quotes", "decision"]).round(4).to_string(index=False))
    weights = comparison.groupby("decision")["blend_market_weight"].agg(lambda s: s.iloc[-1]).reindex(list(DECISION_TIMES))
    print("\nMarket weight in the blend, as fitted on all earlier events (latest value):")
    print(weights.round(2).to_string())
    tight_rows = comparison[comparison["event_max_spread"] <= TIGHT_SPREAD + 1e-9]
    calibration = pd.concat([calibration_tables(tight_rows, d).assign(decision=d) for d in DECISION_TIMES])
    calibration.to_csv(processed / "market_calibration.csv", index=False)
    plot_calibration(calibration[calibration["decision"] == strategy.decision], strategy.decision, processed / "market_calibration.png")
    plot_scores(tight_table, processed / "market_brier_by_time.png")

    print(f"\n[3/4] Betting rule on every past event (strategy: {strategy_source}; decision time {strategy.decision})")
    summary, bets = bet_summary(comparison, strategy)
    summary.to_csv(processed / "bet_backtest_summary.csv", index=False)
    bets.to_csv(processed / "bet_backtest.csv", index=False)
    print(summary.round(3).to_string(index=False))
    plot_cumulative_profit(bets, processed / "market_bet_profit.png", f"One bet per event when the rule fires ({strategy.decision} EST, course rules)")
    if not args.skip_sensitivity:
        grid = sensitivity(comparison, strategy)
        grid.to_csv(processed / "bet_sensitivity.csv", index=False)
        at_time = grid[(grid["decision"] == strategy.decision) & (grid["period"] != "all") & (grid["min_win_prob"] == strategy.min_win_prob)]
        view = at_time.pivot_table(index=["min_win_prob", "market_weight", "min_edge"], columns="period", values=["bets", "roi", "bet_brier"])
        print(f"\nSensitivity at {strategy.decision}, min_win_prob {strategy.min_win_prob} (ROI = profit / dollars staked; "
              "bet_brier = Brier of the bets placed; full grid in bet_sensitivity.csv):")
        print(view.round(3).to_string())
        other = grid[(grid["decision"] != strategy.decision) & (grid["period"] == "all")]
        print("\nSame rule at the other decision times (all events):")
        print(other[["decision", "bets", "hit_rate", "mean_win_prob", "roi", "bet_brier"]].round(3).to_string(index=False))

    print(f"\n[4/4] Five bets in a {14}-event window, replayed on history")
    games = simulate_games(comparison, strategy)
    games.to_csv(processed / "game_simulation.csv", index=False)
    if len(games):
        game_table = summarise_games(games)
        game_table.to_csv(processed / "game_simulation_summary.csv", index=False)
        print(game_table.round(3).to_string(index=False))
    plot_games(games, processed / "market_game_bankroll.png", strategy.bankroll)
    print(f"\nSaved tables and figures in {processed}/")


if __name__ == "__main__":
    main()
