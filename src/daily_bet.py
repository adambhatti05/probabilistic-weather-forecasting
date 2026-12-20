"""Daily betting routine: today's best bet (or "no bet"), the email draft, the bet log.

Typical day (afternoon or evening before the target day)::

    python -m src.build_dataset --expanded --skip-ghcn   # refresh observations and forecasts
    python -m src.daily_bet                      # analyse tomorrow's event, write a draft
    # take the screenshot, check the draft, send the email yourself, then:
    python -m src.daily_bet --record --sent-at "2026-12-08 16:05"
    python -m src.daily_bet --settle             # later: fill in outcomes

Rehearsal (no real bet, separate files, works before the betting window)::

    python -m src.daily_bet --rehearsal
    python -m src.daily_bet --rehearsal --settle

What one run does
-----------------
1. pulls NBM, GFS and LAMP guidance, the hourly Central Park readings and
   the six-bin Kalshi book (default model ``lamp_obs``; build the data with
   ``--expanded`` first). A same-day decision also needs an observed
   Central Park temperature floor. ``BET_MODEL=empirical_gfs`` in ``.env``
   selects the NBM and GFS baseline instead. A missing input stops the run
   with an error; the routine never switches model by itself,
2. computes the model's six bin probabilities and blends them with the
   market's (``Strategy.market_weight``),
3. prices both sides of every bin at the ask, sizes them with fractional
   Kelly under the 200-dollar cap and picks the best one, or says "no bet",
4. counts the bets already in the log and the events left in the window; if
   skipping today would make five bets impossible, the bet is forced,
5. writes an email draft and a proposal file under ``bets/``.

This script never sends anything. ``--record`` only copies the last proposal
into ``bets/bet_log.csv`` after a person has sent the email.

Everything under ``bets/`` is git-ignored.
"""
from __future__ import annotations

import argparse
import json
import re
from contextlib import contextmanager
from tempfile import NamedTemporaryFile
from pathlib import Path

import numpy as np
import pandas as pd

from src import betting
from src import data_sources as ds
from src.build_dataset import OPINION_LABELS, PRIMARY_MODEL, HourlyObs, load_hourly_obs, load_observed, load_pairs
from src.config import (ASOS_STATION, BET_EMAIL_TO, BET_MODEL, BETS_DIR, COURSE_BANKROLL, COURSE_BETS,
                        COURSE_MAX_STAKE, COURSE_TIMEZONE, FINAL_SETTLEMENT, FINAL_SUBMISSION,
                        FIRST_SUBMISSION, KALSHI_EVENT_SLUG, KALSHI_SERIES_TICKER, PROCESSED_DATA_DIR, TEAM_NAME)
from src.kalshi_history import load_quotes
from src.predict import (basic_forecast_rows, fetch_live_runs, kalshi_event_ticker, latest_forecast_rows, newest_public_run,
                         predict_target, refresh_hourly_obs)
from src.probability_model import bin_probabilities
from src.validate_model import FITTED_SPECS

BET_MODELS = ("empirical_gfs", "lamp_obs")
REBUILD_COMMAND = "python -m src.build_dataset --expanded --skip-ghcn --skip-kalshi"

BET_LOG_COLUMNS = [
    "bet_no", "mode", "status", "proposed_at_utc", "email_sent_at_et", "event_ticker", "target_date", "market_ticker",
    "decision_utc", "quote_at_utc", "close_time", "settlement_utc", "quote_source", "observed_floor_f",
    "contract_url", "question", "side", "entry_price", "stake", "win_prob", "model_prob_yes", "market_prob_yes",
    "edge", "expected_profit", "payout_if_win", "forced", "nbm_run_utc", "lead_hours", "nbm_forecast_f",
    "model_mean_f", "model_sd_f", "model", "rationale", "strategy", "result", "settled_high_f", "won", "payout", "profit",
    "brier_term", "actual_settlement_utc", "settlement_eligibility", "screenshot_ref",
]
QUOTE_LIFETIME = pd.Timedelta(minutes=5)


# --------------------------------------------------------------------------- #
# Files
# --------------------------------------------------------------------------- #
def bets_dir(rehearsal: bool) -> Path:
    path = Path(BETS_DIR) / "rehearsal" if rehearsal else Path(BETS_DIR)
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_bet_log(path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=BET_LOG_COLUMNS)
    return pd.read_csv(path, dtype={"email_sent_at_et": str, "result": str})


def save_bet_log(log: pd.DataFrame, path) -> None:
    atomic_write(Path(path), log.reindex(columns=BET_LOG_COLUMNS).to_csv(index=False))


def atomic_write(path, content):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        tmp.write(content)
    Path(tmp.name).replace(path)


@contextmanager
def workflow_lock(folder):
    # All writers share a lock. Exiting an interrupted run releases the OS lock.
    import os
    with (folder / ".workflow.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def utc_now():
    return pd.Timestamp.now("UTC")


def timestamp(value, label, naive_zone=None):
    stamp = pd.Timestamp(value) if value is not None else pd.NaT
    if pd.isna(stamp) or (stamp.tzinfo is None and naive_zone is None):
        raise ValueError(f"Need a valid timezone-aware {label}")
    return (stamp.tz_localize(naive_zone) if stamp.tzinfo is None else stamp).tz_convert("UTC")


def contract_url(series_ticker: str, event_ticker: str) -> str:
    """Public page of the event (the shorter form without the slug redirects here)."""
    return f"https://kalshi.com/markets/{series_ticker.lower()}/{KALSHI_EVENT_SLUG}/{event_ticker.lower()}"


# --------------------------------------------------------------------------- #
# Calendar
# --------------------------------------------------------------------------- #
def default_target(now_local: pd.Timestamp) -> pd.Timestamp:
    """Tomorrow's event once its market is open (10:00 local), otherwise today's."""
    today = now_local.tz_localize(None).normalize()
    return today + pd.Timedelta(days=1) if now_local.hour >= 10 else today


def events_left(target, last_target=None):
    # Pacing estimate only. The actual contract settlement schedule decides eligibility.
    last = pd.Timestamp(last_target) if last_target else pd.Timestamp(FINAL_SETTLEMENT).normalize() - pd.Timedelta(days=1)
    return max((last - target.normalize()).days + 1, 1 if last_target is None else 0)


def window_problems(target, now_local, settlement=None):
    when = timestamp(now_local, "submission")
    today = when.tz_convert(COURSE_TIMEZONE).tz_localize(None).normalize()
    problems = []
    if when < timestamp(FIRST_SUBMISSION, "start", COURSE_TIMEZONE):
        problems.append(f"the betting window opens {FIRST_SUBMISSION} ET")
    if when > timestamp(FINAL_SUBMISSION, "cutoff", COURSE_TIMEZONE):
        problems.append(f"the final email cutoff is {FINAL_SUBMISSION} ET")
    if target < today:
        problems.append("the target day is already over")
    deadline = timestamp(FINAL_SETTLEMENT, "settlement deadline", COURSE_TIMEZONE)
    if target > pd.Timestamp(FINAL_SETTLEMENT).normalize() or (settlement is not None and settlement > deadline):
        problems.append(f"the event settles after {FINAL_SETTLEMENT} ET")
    return problems


def check_strategy(strategy):
    if strategy.bankroll != COURSE_BANKROLL or strategy.max_stake > COURSE_MAX_STAKE or strategy.total_bets != COURSE_BETS:
        raise ValueError("Course rules require a $1,000 bankroll, at most $200 per event and exactly five bets")


def validate_markets(markets, target, decision, replay=False):
    event = kalshi_event_ticker(KALSHI_SERIES_TICKER, target)
    if (len(markets) != 6 or markets["ticker"].nunique() != 6 or
            not markets["event_ticker"].eq(event).all() or not markets["ticker"].str.startswith(event + "-", na=False).all()):
        raise ValueError(f"Need exactly six distinct contracts for {event}")
    for col in ("title", "rules_primary", "label"):
        if markets[col].fillna("").str.strip().eq("").any():
            raise ValueError(f"Missing {col} on a contract")
    if not replay and not markets["status"].eq("active").all():
        raise ValueError("The event is not active")
    opened = markets["open_time"].map(lambda x: timestamp(x, "market open"))
    closed = markets["close_time"].map(lambda x: timestamp(x, "market close"))
    if not ((opened <= decision) & (decision < closed)).all():
        raise ValueError("Decision is outside market trading hours")
    stamps = markets["quote_at_utc"].map(lambda x: timestamp(x, "quote time", "UTC" if replay else None))
    age = decision - stamps
    if not age.between(pd.Timedelta(0), pd.Timedelta(hours=1) if replay else QUOTE_LIFETIME).all():
        raise ValueError("Stale or future market snapshot")
    for no_side, yes_side in (("no_bid", "yes_ask"), ("no_ask", "yes_bid")):
        if no_side in markets and ((markets[no_side] + markets[yes_side] - 1).abs() > 0.00005).any():
            raise ValueError("Inconsistent YES and NO quotes")
    betting.market_implied_probabilities(markets["yes_bid"], markets["yes_ask"])


def settlement_time(market):
    value = market.get("expected_expiration_time")
    if pd.isna(value) or not value:
        value = market.get("expiration_time")
    timer = float(market.get("settlement_timer_seconds", 0))
    if not np.isfinite(timer) or timer < 0:
        raise ValueError("Invalid settlement timer")
    return timestamp(value, "scheduled settlement") + pd.Timedelta(seconds=timer)


# --------------------------------------------------------------------------- #
# Analysis of one event
# --------------------------------------------------------------------------- #
def bet_model(name: str | None = None) -> str:
    """The configured model name, refused unless it is one the routine supports."""
    name = BET_MODEL if name is None else name
    if name not in BET_MODELS:
        raise ValueError(f"BET_MODEL must be one of {', '.join(BET_MODELS)}, not {name!r}")
    return name


def live_bet_forecast_rows(pairs: pd.DataFrame, model_name: str) -> pd.DataFrame:
    """Refresh the weather inputs used by both betting interfaces."""
    if bet_model(model_name) == "lamp_obs":
        if not set(FITTED_SPECS["lamp_obs"]["covariates"]).issubset(pairs.columns):
            raise ValueError(f"lamp_obs needs the expanded history (LAMP and hourly readings); run `{REBUILD_COMMAND}`. "
                             "The routine does not switch to empirical_gfs by itself")
        rows = latest_forecast_rows(pairs, fetch_live_runs(), load_observed(), refresh_hourly_obs(required=True))
        check_expanded_history(pairs, rows, utc_now())
        return rows
    return basic_forecast_rows(pairs, load_observed())


def check_expanded_history(stored: pd.DataFrame, rows: pd.DataFrame, now) -> None:
    """Refuse a live ``lamp_obs`` decision on a stale local history.

    The live request only returns the newest run of each guidance model. The
    LAMP run, the previous NBM run and the readings that describe the NBM run
    a decision uses all come from ``data/processed``. When that folder is
    older than the run, those inputs would silently count as "no information"
    and the forecast would be close to ``empirical_gfs`` under the
    ``lamp_obs`` name. So the stored history must already hold that run.
    """
    primary = lambda frame: frame.loc[(frame["model"] == PRIMARY_MODEL) & frame["forecast_f"].notna(), ["runtime_utc"]]  # noqa: E731
    run = newest_public_run(primary(rows).drop_duplicates(), now)
    if run is not None and not primary(stored)["runtime_utc"].eq(run["runtime_utc"]).any():
        raise ValueError(f"lamp_obs inputs are stale: data/processed was built before the NBM run of {run['runtime_utc']:%Y-%m-%d %H}Z "
                         f"that this decision uses, so its LAMP and thermometer inputs are missing. Run `{REBUILD_COMMAND}` and try again")


def analyse_event(pairs: pd.DataFrame, markets: pd.DataFrame, target: pd.Timestamp, strategy: betting.Strategy,
                  must_bet: bool = False, observed_max_so_far: float | None = None, *, decision_utc,
                  model_name: str | None = None) -> dict:
    """Probabilities, candidate bets and the chosen bet for one event.

    Pure function of its inputs (no network, no clock), so it is testable
    and the same code path serves live runs and rehearsals.
    """
    model_name = bet_model(model_name)
    result = predict_target(pairs, target, FITTED_SPECS[model_name], observed_max_so_far=observed_max_so_far,
                            decision_utc=decision_utc)
    table = bin_probabilities(result["distribution"], markets)
    table["observed_so_far_f"] = observed_max_so_far if observed_max_so_far is not None else np.nan
    candidates = betting.candidate_bets(table, strategy)
    table["market_prob"] = betting.market_implied_probabilities(table["yes_bid"], table["yes_ask"])
    table["blend_prob"] = candidates.loc[candidates["side"] == "YES", "win_prob"].to_numpy()
    bet = betting.choose_bet(candidates, strategy, must_bet=must_bet)
    forced = bet is not None and not bool(bet["passes"])
    return {**result, "model_name": model_name, "decision_utc": decision_utc, "floor": observed_max_so_far, "table": table, "candidates": candidates, "bet": bet, "forced": forced}


def rationale(analysis: dict, strategy: betting.Strategy) -> str:
    bet, run, dist = analysis["bet"], analysis["run"], analysis["distribution"]
    win_prob = round(float(bet["win_prob"]), 4)
    yes_prob = win_prob if bet["side"] == "YES" else 1 - win_prob
    expanded = analysis["model_name"] == "lamp_obs"
    opinions = OPINION_LABELS.items() if expanded else [("second_opinion_f", "GFS")]
    others = ", ".join(f"{label} {run['forecast_f'] + run[column]:.0f}F" for column, label in opinions
                       if pd.notna(run.get(column)))
    inputs = "GFS and LAMP disagreement and the latest Central Park readings" if expanded else "GFS disagreement"
    text = (f"NBM {run['runtime_utc']:%m-%d %H}Z forecasts {run['forecast_f']:.0f}F{f' ({others})' if others else ''}; after "
            f"correcting for past NBM errors and {inputs}, the model "
            f"puts the high at {dist.mean:.1f}F (sd {dist.std:.1f}F). For '{bet['label']}' the model says "
            f"{bet['model_prob_yes']:.0%}, the market mid says {bet['market_prob_yes']:.0%}; our blended probability for YES is "
            f"{yes_prob:.2%} (market weight {strategy.market_weight:.2f}). Buying {bet['side']} at {bet['price']:.2f} "
            f"gives a {win_prob:.2%} chance to win, edge {bet['edge']:+.1%}. Stake = {strategy.kelly_fraction:.2f} x Kelly "
            f"({bet['kelly_full']:.1%} of bankroll), capped at ${strategy.max_stake:.0f}.")
    if analysis["forced"]:
        text += " Forced bet: the remaining events equal the remaining bets, so the minimum stake goes on the best available edge."
    return text


def proposal_record(analysis: dict, strategy: betting.Strategy, strategy_source: str, markets: pd.DataFrame, mode: str) -> dict:
    bet, run, dist = analysis["bet"], analysis["run"], analysis["distribution"]
    market = markets[markets["ticker"] == bet["ticker"]].iloc[0]
    event = market["event_ticker"]
    stake = float(bet["stake"])
    decision = analysis["decision_utc"]
    settlement = market["settlement_utc"] if "settlement_utc" in market else settlement_time(market).isoformat()
    return {
        "decision_utc": decision.isoformat(), "quote_at_utc": timestamp(market["quote_at_utc"], "quote", "UTC").isoformat(),
        "close_time": market["close_time"], "settlement_utc": settlement,
        "quote_source": analysis.get("quote_source", "live snapshot"), "observed_floor_f": analysis["floor"],
        "mode": mode, "status": "proposed",
        "proposed_at_utc": (decision if analysis.get("quote_source") == "archived candle" else utc_now()).isoformat(), "email_sent_at_et": "",
        "event_ticker": event, "target_date": f"{analysis['target_date']:%Y-%m-%d}", "market_ticker": bet["ticker"],
        "contract_url": contract_url(KALSHI_SERIES_TICKER, event),
        "question": f"{market['title']} YES outcome: {market['label']}. Rule: {market['rules_primary']}",
        "side": bet["side"], "entry_price": round(float(bet["price"]), 4), "stake": stake,
        "win_prob": round(float(bet["win_prob"]), 4), "model_prob_yes": round(float(bet["model_prob_yes"]), 4),
        "market_prob_yes": round(float(bet["market_prob_yes"]), 4), "edge": round(float(bet["edge"]), 4),
        "expected_profit": round(float(betting.expected_profit(stake, round(float(bet["win_prob"]), 4), bet["price"])), 2),
        "payout_if_win": round(stake / float(bet["price"]), 2), "forced": bool(analysis["forced"]),
        "nbm_run_utc": f"{run['runtime_utc']:%Y-%m-%dT%H:%MZ}", "lead_hours": int(run["lead_hours"]),
        "nbm_forecast_f": float(run["forecast_f"]), "model_mean_f": round(dist.mean, 2), "model_sd_f": round(dist.std, 2),
        "model": bet_model(analysis["model_name"]),
        "rationale": rationale(analysis, strategy), "strategy": strategy_source,
    }


def email_draft(record: dict, bet_no: int, total_bets: int, rehearsal: bool) -> str:
    """Plain-text email with every item the course asks for. A person sends it."""
    side_question = record["question"]
    lines = [
        f"To: {BET_EMAIL_TO or '<Alessandra - fill in the address>'}",
        f"Subject: {'[REHEARSAL - DO NOT SEND] ' if rehearsal else ''}{TEAM_NAME or 'Team'} - bet {bet_no} of {total_bets}: "
        f"NYC high temperature, {record['target_date']}",
        "",
        "Hi Alessandra,",
        "",
        f"This is our bet {bet_no} of {total_bets}.",
        "",
        f"1. Market price screenshot: attached (taken when this email was sent).",
        f"2. Contract link: {record['contract_url']}",
        f"   Market ticker: {record['market_ticker']}",
        f"   Resolution question: {side_question}",
        f"   Quote time (UTC): {record['quote_at_utc']}",
        f"   Scheduled settlement (UTC): {record['settlement_utc'] or 'unavailable in archive'}",
        f"3. Side: {record['side']}",
        f"4. Entry price: ${record['entry_price']:.4f} per $1 of payout ({record['side']} ask at the time of this email)",
        f"5. Amount: ${record['stake']:.2f}",
        f"6. Our probability that this bet wins: {record['win_prob']:.2%}",
        "",
        f"Expected profit = s*q/p - s = {record['stake']:.2f}*{record['win_prob']:.4f}/{record['entry_price']:.4f} - {record['stake']:.2f} "
        f"= ${record['expected_profit']:.2f}. If it wins the bet pays ${record['payout_if_win']:.2f}.",
        "",
        f"Rationale: {record['rationale']}",
        "",
        "Thanks,",
        TEAM_NAME or "<team name>",
        "",
        "-" * 72,
        "BEFORE SENDING (delete everything from the dashed line down):",
        f"[ ] Open the contract link, confirm it shows {record['market_ticker']} and that the question above matches the page.",
        f"[ ] Check the {record['side']} price on screen. The draft assumes ${record['entry_price']:.4f}. If it changed,",
        "    rerun `python -m src.daily_bet`: the bet may no longer pass.",
        "Start a fresh draft if the snapshot is over five minutes old.",
        "[ ] Take the screenshot (price, contract name and the clock visible) and attach it.",
        "[ ] Send. The send time is the official entry time; no changes afterwards.",
        "[ ] Run `python -m src.daily_bet --record --sent-at \"YYYY-MM-DD HH:MM:SS\"`.",
        "",

    ]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Record and settle
# --------------------------------------------------------------------------- #
def record_bet(log: pd.DataFrame, proposal: dict, strategy: betting.Strategy, sent_at: str | None = None,
               price: float | None = None, stake: float | None = None, mode: str = "official") -> pd.DataFrame:
    """Append a proposal to the log as a placed bet, enforcing the course rules."""
    check_strategy(strategy)
    placed = log[log["status"] == "placed"]
    if proposal.get("mode") != mode or (mode == "official" and proposal.get("quote_source") != "live snapshot"):
        raise ValueError("Proposal belongs to a different workflow; regenerate it")
    if len(placed) >= COURSE_BETS:
        raise ValueError("All five bets are already in the log")
    if proposal["event_ticker"] in set(placed["event_ticker"]):
        raise ValueError("There is already a bet on this event: one bet per event")
    row = dict(proposal)
    if not 0 < row["entry_price"] < 1 or not 0 < row["stake"] <= min(strategy.max_stake, COURSE_MAX_STAKE):
        raise ValueError("Need a valid entry price and a positive stake of at most $200")
    if (price is not None and price != row["entry_price"]) or (stake is not None and stake != row["stake"]):
        raise ValueError("Entry price and stake must match the sent draft; refresh changed quotes before sending")
    if placed["stake"].astype(float).sum() + row["stake"] > COURSE_BANKROLL:
        raise ValueError("Course bankroll exceeded")
    if row["side"] not in ("YES", "NO") or not 0 <= row["win_prob"] <= 1:
        raise ValueError("Invalid side or probability")
    if isinstance(sent_at, str) and not re.match(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}", sent_at):
        raise ValueError("--sent-at requires the actual date and clock time")
    sent = timestamp(sent_at, "actual --sent-at timestamp", COURSE_TIMEZONE)
    target = pd.Timestamp(row["target_date"])
    event = kalshi_event_ticker(KALSHI_SERIES_TICKER, target)
    if row["event_ticker"] != event or not row["market_ticker"].startswith(event + "-"):
        raise ValueError("Target date and contract do not match")
    decision = timestamp(row["decision_utc"], "decision")
    proposed = timestamp(row["proposed_at_utc"], "proposal")
    quoted = timestamp(row["quote_at_utc"], "quote")
    close = timestamp(row["close_time"], "close")
    archived = mode == "rehearsal" and row["quote_source"] == "archived candle"
    end = None if archived and not row.get("settlement_utc") else timestamp(row["settlement_utc"], "settlement")
    if not quoted <= decision <= proposed <= sent <= utc_now() or sent >= close or (end is not None and sent >= end):
        raise ValueError("Submission time is before the proposal, in the future, or after trading ended")
    max_age = pd.Timedelta(hours=1) if row["quote_source"] == "archived candle" else QUOTE_LIFETIME
    if decision - quoted > max_age or sent - (decision if row["quote_source"] == "archived candle" else quoted) > QUOTE_LIFETIME:
        raise ValueError("Stale quote at submission; refresh before sending")
    if mode == "official":
        problems = window_problems(target, sent, end)
        if problems:
            raise ValueError("; ".join(problems))
    row["edge"] = round(row["win_prob"] - row["entry_price"], 4)
    row["expected_profit"] = round(float(betting.expected_profit(row["stake"], row["win_prob"], row["entry_price"])), 2)
    row["payout_if_win"] = round(row["stake"] / row["entry_price"], 2)
    row.update({"status": "placed", "mode": mode, "bet_no": len(placed) + 1,
                "email_sent_at_et": sent.tz_convert(COURSE_TIMEZONE).isoformat()})
    return pd.concat([log, pd.DataFrame([row])], ignore_index=True).reindex(columns=BET_LOG_COLUMNS)


def settle_log(log: pd.DataFrame, markets: pd.DataFrame) -> pd.DataFrame:
    """Fill result, payout, profit and the Brier term for bets whose market has settled."""
    out = log.copy()
    results = markets.set_index("ticker")
    for i, row in out.iterrows():
        if row["status"] != "placed" or row["market_ticker"] not in results.index:
            continue
        market = results.loc[row["market_ticker"]]
        if market["result"] not in ("yes", "no"):
            continue
        # A non-final determination can be disputed. Keep it out of the log.
        if "status" in market and market["status"] not in ("settled", "finalized"):
            continue
        actual = pd.to_datetime(market.get("settlement_ts"), utc=True, errors="coerce")
        eligibility = "time unverified"
        if pd.notna(actual):
            out.loc[i, "actual_settlement_utc"] = actual.isoformat()
            eligibility = "within deadline" if actual <= timestamp(FINAL_SETTLEMENT, "deadline", COURSE_TIMEZONE) else "late"
        out.loc[i, "settlement_eligibility"] = eligibility
        won = (market["result"] == "yes") == (row["side"] == "YES")
        payout = row["stake"] / row["entry_price"] if won else 0.0
        out.loc[i, ["result", "settled_high_f", "won", "payout", "profit", "brier_term"]] = [
            market["result"], market["expiration_value"], won, round(payout, 2), round(payout - row["stake"], 2),
            (row["win_prob"] - float(won)) ** 2]
    return out


def log_summary(log: pd.DataFrame, strategy: betting.Strategy) -> str:
    placed = log[log["status"] == "placed"]
    settled = placed[placed["result"].isin(["yes", "no"])]
    staked_open = placed.loc[~placed.index.isin(settled.index), "stake"].sum()
    lines = [f"Bets placed: {len(placed)} of {strategy.total_bets}; settled: {len(settled)}; dollars at risk now: {staked_open:.0f}"]
    if "settlement_eligibility" in settled:
        official = settled["mode"].eq("official")
        awaiting = official & ~settled["settlement_eligibility"].eq("within deadline")
        if awaiting.any():
            lines.append(f"Excluded from course totals pending deadline review: {int(awaiting.sum())} (late or unverified settlement time)")
            settled = settled[~awaiting]
    if len(settled):
        missing = strategy.total_bets - len(placed)
        lines.append(f"Realised profit: {settled['profit'].astype(float).sum():+.2f} (expected {settled['expected_profit'].astype(float).sum():+.2f}); "
                     f"Brier on settled bets: {settled['brier_term'].astype(float).mean():.3f}"
                     + (f"; {missing} bets still to place" if missing else ""))
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--date", help="target day YYYY-MM-DD (default: tomorrow once its market is open)")
    parser.add_argument("--replay", action="store_true", help="use cached forecasts and hourly quotes for --rehearsal --date")
    parser.add_argument("--rehearsal", action="store_true", help="practice run: separate files, betting window not enforced")
    parser.add_argument("--strategy", default=None, help="strategy JSON (default: strategy.local.json if present)")
    parser.add_argument("--observed-max-so-far", type=float, default=None, help="same-day bets: highest temperature already recorded")
    parser.add_argument("--record", action="store_true", help="copy the last proposal into the bet log (after the email is sent)")
    parser.add_argument("--sent-at", default=None, help="with --record: Eastern time the email was sent, 'YYYY-MM-DD HH:MM:SS'")
    parser.add_argument("--price", type=float, default=None, help="with --record: entry price actually shown in the screenshot")
    parser.add_argument("--stake", type=float, default=None, help="with --record: dollars actually bet")
    parser.add_argument("--settle", action="store_true", help="fill in outcomes of logged bets and print the running totals")
    args = parser.parse_args(argv)

    if args.replay and (not args.rehearsal or not args.date or args.record or args.settle):
        parser.error("--replay requires --rehearsal --date and creates a draft only")
    if args.record and (args.settle or not args.sent_at):
        parser.error("--record requires the actual --sent-at date and time")
    if not args.record and any(x is not None for x in (args.sent_at, args.price, args.stake)):
        parser.error("--sent-at, --price and --stake require --record")
    # Closeout freezes new official proposals while preserving historical
    # rehearsals, settlement and recording of an already-sent email.
    if not (args.rehearsal or args.record or args.settle):
        print("Project betting phase closed December 19, 2026. No new official proposals.")
        return
    folder = bets_dir(args.rehearsal)
    with workflow_lock(folder):
        run_workflow(args, folder)


def archived_snapshot(target, decision_label):
    quotes = load_quotes()
    selected = quotes[(quotes["target_date"] == target) & (quotes["decision"] == decision_label)]
    if selected.empty or selected["decision_utc"].nunique() != 1:
        raise ValueError("No complete archived decision for this date; run src.kalshi_history")
    meta = pd.read_csv(Path(PROCESSED_DATA_DIR) / "kalshi_markets_history.csv")
    cols = ["event_ticker", "ticker", "title", "rules_primary", "open_time", "close_time",
            "expected_expiration_time", "expiration_time", "settlement_timer_seconds"]
    if "settlement_timer_seconds" not in meta:
        meta["settlement_timer_seconds"] = 0
    markets = selected.merge(meta.reindex(columns=cols), on=["event_ticker", "ticker"], validate="one_to_one")
    markets = markets.rename(columns={"quote_utc": "quote_at_utc"})
    return markets, timestamp(selected["decision_utc"].iloc[0], "archived decision", "UTC")


def run_workflow(args, folder):
    strategy, strategy_source = betting.load_strategy(args.strategy)
    check_strategy(strategy)
    mode = "rehearsal" if args.rehearsal else "official"
    log_path, proposal_path = folder / "bet_log.csv", folder / "last_proposal.json"
    log = load_bet_log(log_path)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)

    if args.settle:
        events = log.loc[log["status"] == "placed", "event_ticker"].dropna().unique()
        if len(events):
            frames = []
            for event in events:
                rows = log[log["event_ticker"].eq(event)]
                if args.rehearsal and rows.get("quote_source", pd.Series(dtype=str)).eq("archived candle").any():
                    meta = pd.read_csv(Path(PROCESSED_DATA_DIR) / "kalshi_markets_history.csv")
                    frames.append(meta[meta["event_ticker"].eq(event)])
                else:
                    frames.append(ds.fetch_kalshi_markets(KALSHI_SERIES_TICKER, event_ticker=event))
            markets = pd.concat(frames, ignore_index=True)
            log = settle_log(log, markets)
            save_bet_log(log, log_path)
        print(log_summary(log, strategy))
        print(f"Log: {log_path}")
        return

    if args.record:
        if not proposal_path.exists():
            raise SystemExit("No proposal to record. Run `python -m src.daily_bet` first.")
        proposal = json.loads(proposal_path.read_text(encoding="utf-8"))
        log = record_bet(log, proposal, strategy, args.sent_at, args.price, args.stake, mode)
        save_bet_log(log, log_path)
        row = log.iloc[-1]
        print(f"Recorded bet {row['bet_no']}: {row['side']} {row['market_ticker']} at {row['entry_price']:.2f}, ${row['stake']:.0f}, "
              f"sent {row['email_sent_at_et']} ET")
        print(log_summary(log, strategy))
        return

    proposal_path.unlink(missing_ok=True)
    now_local = utc_now().tz_convert(COURSE_TIMEZONE)
    target = pd.Timestamp(args.date) if args.date else default_target(now_local)
    if pd.isna(target) or target.tzinfo is not None or target != target.normalize():
        raise ValueError("Target must be a local calendar date, YYYY-MM-DD")
    event = kalshi_event_ticker(KALSHI_SERIES_TICKER, target)
    model_name = bet_model()
    print(f"{'REHEARSAL' if args.rehearsal else 'OFFICIAL'} run at {now_local:%Y-%m-%d %H:%M} ET | event {event} "
          f"| model: {model_name} | strategy: {strategy_source}")

    problems = window_problems(target, now_local)
    placed = log[log["status"] == "placed"]
    if not args.rehearsal:
        if len(placed) >= strategy.total_bets:
            problems.append(f"all {strategy.total_bets} bets are already placed")
        if event in set(placed["event_ticker"]):
            problems.append(f"there is already a bet on {event}")
    if problems and not args.rehearsal:
        print("NO BET POSSIBLE: " + "; ".join(problems) + ".")
        print("Use --rehearsal to practise the routine outside the window.")
        return
    if problems:
        print("(rehearsal; a real bet would be refused because " + "; ".join(problems) + ")")

    pairs = load_pairs()
    if args.replay:
        markets, decision = archived_snapshot(target, strategy.decision)
        print(f"Archived decision: {decision.isoformat()} (hourly candle close)")
    else:
        pairs = live_bet_forecast_rows(pairs, model_name)
        markets = ds.fetch_kalshi_markets(KALSHI_SERIES_TICKER, event_ticker=event)
        decision = utc_now()
    validate_markets(markets, target, decision, args.replay)
    ends = []
    for _, market in markets.iterrows():
        if args.replay and pd.isna(market.get("expected_expiration_time")) and pd.isna(market.get("expiration_time")):
            ends.append(pd.NaT)  # older public archives lack the projected expiration
        else:
            ends.append(settlement_time(market))
    markets["settlement_utc"] = [end.isoformat() if pd.notna(end) else None for end in ends]
    if not args.rehearsal:
        violations = window_problems(target, decision, max(ends))
        if violations:
            raise ValueError("; ".join(violations))
    if any(end <= decision for end in ends):
        raise ValueError("Event is already due to settle")
    today = decision.tz_convert(COURSE_TIMEZONE).tz_localize(None).normalize()
    observed_max = args.observed_max_so_far
    if observed_max is not None and (target != today or not np.isfinite(observed_max) or observed_max != int(observed_max)):
        raise ValueError("A manual floor requires a same-day event and an observed whole degree F")
    if target == today and observed_max is None:
        observations = load_hourly_obs() if args.replay else ds.fetch_iem_asos(ASOS_STATION, target, target + pd.Timedelta(days=2))
        observed_max = HourlyObs(observations).max_so_far([target], [decision.tz_localize(None) - pd.Timedelta(minutes=15)])[0]
        if not np.isfinite(observed_max):
            raise ValueError("No published Central Park reading for this climate day; supply a verified same-day floor")
    if observed_max is not None:
        print(f"Conditioning on the observed Central Park high of at least {observed_max:g} F")
    left = events_left(target)
    forced = (not args.rehearsal) and betting.must_bet_today(len(placed), left, strategy)
    analysis = analyse_event(pairs, markets, target, strategy, must_bet=forced, observed_max_so_far=observed_max,
                             decision_utc=decision, model_name=model_name)
    analysis["quote_source"] = "archived candle" if args.replay else "live snapshot"
    run, dist, table = analysis["run"], analysis["distribution"], analysis["table"]
    run_age = (decision.tz_localize(None) - run["runtime_utc"]) / pd.Timedelta(hours=1)
    print(f"\nNBM run {run['runtime_utc']:%Y-%m-%d %H}Z ({run_age:.1f} h old, lead {int(run['lead_hours'])} h): forecast {run['forecast_f']:.0f}F, "
          f"spread {run['spread_f']:.0f}F | model mean {dist.mean:.1f}F, sd {dist.std:.1f}F, 80% interval {dist.quantile(0.1)}-{dist.quantile(0.9)}F "
          f"| trained on {analysis['n_train']} days")
    print("\nBins (probabilities; bid/ask in dollars):")
    print(table[["label", "model_prob", "market_prob", "blend_prob", "yes_bid", "yes_ask"]].round(3).to_string(index=False))
    ranked = analysis["candidates"].sort_values(["passes", "expected_log_growth", "edge"], ascending=False)
    print("\nCandidates ranked by eligibility and expected log growth:")
    print(ranked[["label", "side", "price", "win_prob", "edge", "expected_return", "stake", "expected_profit", "spread", "passes"]]
          .head(6).round(3).to_string(index=False))
    if not args.rehearsal:
        print(f"\nBets placed {len(placed)} of {strategy.total_bets}; events left including this one: {left}"
              + (" -> a bet is REQUIRED today" if forced else ""))

    bet = analysis["bet"]
    if bet is None:
        print(f"\nRECOMMENDATION: NO BET on {event}. No candidate meets the price, spread, probability, edge and stake rules.")
        proposal_path.unlink(missing_ok=True)
        return
    record = proposal_record(analysis, strategy, strategy_source, markets, mode)
    # Apply recording rules before writing a draft, including time spent fitting the model.
    record_bet(log, record, strategy, sent_at=record["proposed_at_utc"], mode=mode)
    contracts = record["stake"] / record["entry_price"]
    print(f"\nRECOMMENDATION: {'FORCED ' if analysis['forced'] else ''}BET {record['side']} on '{bet['label']}' ({record['market_ticker']}) "
          f"at ${record['entry_price']:.4f}, stake ${record['stake']:.2f}")
    print(f"  win probability {record['win_prob']:.2%} | edge {record['edge']:+.1%} | expected profit ${record['expected_profit']:+.2f} "
          f"| pays ${record['payout_if_win']:.2f} if it wins | about {contracts:.0f} contracts")
    print(f"  {record['rationale']}")

    draft_path = folder / f"email_{record['target_date']}_{record['market_ticker']}.txt"
    atomic_write(draft_path, email_draft(record, len(placed) + 1, strategy.total_bets, args.rehearsal))
    atomic_write(proposal_path, json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(f"\nEmail draft: {draft_path}\nProposal:    {proposal_path}")
    if args.rehearsal:
        print(f"Practice recording with --rehearsal --record --sent-at '{record['proposed_at_utc']}'")
    else:
        print("Send the checked draft manually, then record the actual email time with --record --sent-at.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError) as exc:
        raise SystemExit(f"Daily workflow stopped: {exc}") from None
