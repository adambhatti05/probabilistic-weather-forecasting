"""Daily betting routine: today's best bet (or "no bet"), the email draft, the bet log.

Typical day (afternoon or evening before the target day)::

    python -m src.build_dataset --skip-ghcn      # refresh observations and forecasts
    python -m src.daily_bet                      # analyse tomorrow's event, write a draft
    # take the screenshot, check the draft, send the email yourself, then:
    python -m src.daily_bet --record --sent-at "2026-12-08 16:05"
    python -m src.daily_bet --settle             # later: fill in outcomes

Rehearsal (no real bet, separate files, works before the betting window)::

    python -m src.daily_bet --rehearsal
    python -m src.daily_bet --rehearsal --settle

What one run does
-----------------
1. pulls the newest NBM / GFS / LAMP guidance, the latest hourly thermometer
   readings and the live Kalshi book of the event,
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
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src import betting
from src import data_sources as ds
from src.build_dataset import OPINION_LABELS, load_observed, load_pairs
from src.config import (BET_EMAIL_TO, BET_WINDOW_END, BET_WINDOW_START, BETS_DIR, CLI_STATION, KALSHI_EVENT_SLUG, KALSHI_SERIES_TICKER,
                        LAST_TARGET_DATE, NYC_TIMEZONE, TEAM_NAME)
from src.predict import fetch_live_runs, kalshi_event_ticker, latest_forecast_rows, predict_target, refresh_hourly_obs
from src.probability_model import bin_probabilities

BET_LOG_COLUMNS = [
    "bet_no", "mode", "status", "proposed_at_utc", "email_sent_at_et", "event_ticker", "target_date", "market_ticker",
    "contract_url", "question", "side", "entry_price", "stake", "win_prob", "model_prob_yes", "market_prob_yes",
    "edge", "expected_profit", "payout_if_win", "forced", "nbm_run_utc", "lead_hours", "nbm_forecast_f",
    "model_mean_f", "model_sd_f", "rationale", "strategy", "result", "settled_high_f", "won", "payout", "profit", "brier_term",
]
MAX_RUN_AGE_HOURS = 9.0  # NBM text guidance is issued every 6 hours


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
    log.reindex(columns=BET_LOG_COLUMNS).to_csv(path, index=False)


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


def events_left(target: pd.Timestamp, last_target=LAST_TARGET_DATE) -> int:
    """Events that can still be bet on, counting the one being analysed."""
    return max(int((pd.Timestamp(last_target) - target.normalize()).days) + 1, 0)


def window_problems(target: pd.Timestamp, now_local: pd.Timestamp) -> list[str]:
    """Course-rule violations for a real bet; empty when everything is fine."""
    problems = []
    today = now_local.tz_localize(None).normalize()
    if today < pd.Timestamp(BET_WINDOW_START):
        problems.append(f"the betting window opens on {BET_WINDOW_START}")
    if today > pd.Timestamp(BET_WINDOW_END):
        problems.append(f"the betting window closed on {BET_WINDOW_END}")
    if target > pd.Timestamp(LAST_TARGET_DATE):
        problems.append(f"the {target:%b %d} event settles after the window ends (last target day {LAST_TARGET_DATE})")
    if target < today:
        problems.append("the target day is already over")
    return problems


# --------------------------------------------------------------------------- #
# Analysis of one event
# --------------------------------------------------------------------------- #
def analyse_event(pairs: pd.DataFrame, markets: pd.DataFrame, target: pd.Timestamp, strategy: betting.Strategy,
                  must_bet: bool = False, observed_max_so_far: float | None = None) -> dict:
    """Probabilities, candidate bets and the chosen bet for one event.

    Pure function of its inputs (no network, no clock), so it is testable
    and the same code path serves live runs and rehearsals.
    """
    result = predict_target(pairs, target, observed_max_so_far=observed_max_so_far)
    table = bin_probabilities(result["distribution"], markets)
    candidates = betting.candidate_bets(table, strategy)
    table["market_prob"] = betting.market_implied_probabilities(table["yes_bid"], table["yes_ask"])
    table["blend_prob"] = betting.blend_probabilities(table["model_prob"], table["market_prob"], strategy.market_weight)
    bet = betting.choose_bet(candidates, strategy, must_bet=must_bet)
    forced = bet is not None and not bool(bet["passes"])
    return {**result, "table": table, "candidates": candidates, "bet": bet, "forced": forced}


def rationale(analysis: dict, strategy: betting.Strategy) -> str:
    bet, run, dist = analysis["bet"], analysis["run"], analysis["distribution"]
    yes_prob = bet["win_prob"] if bet["side"] == "YES" else 1 - bet["win_prob"]
    others = ", ".join(f"{label} {run['forecast_f'] + run[column]:.0f}F" for column, label in OPINION_LABELS.items()
                       if pd.notna(run.get(column)))
    text = (f"NBM {run['runtime_utc']:%m-%d %H}Z forecasts {run['forecast_f']:.0f}F{f' ({others})' if others else ''}; after "
            f"correcting for bias, the other guidance and the thermometer readings so far, the model "
            f"puts the high at {dist.mean:.1f}F (sd {dist.std:.1f}F). For '{bet['label']}' the model says "
            f"{bet['model_prob_yes']:.0%}, the market mid says {bet['market_prob_yes']:.0%}; our blended probability for YES is "
            f"{yes_prob:.0%} (market weight {strategy.market_weight:.2f}). Buying {bet['side']} at {bet['price']:.2f} "
            f"gives a {bet['win_prob']:.0%} chance to win, edge {bet['edge']:+.1%}. Stake = {strategy.kelly_fraction:.2f} x Kelly "
            f"({bet['kelly_full']:.1%} of bankroll), capped at ${strategy.max_stake:.0f}.")
    if analysis["forced"]:
        text += " Forced bet: the remaining events equal the remaining bets, so the minimum stake goes on the best available edge."
    return text


def proposal_record(analysis: dict, strategy: betting.Strategy, strategy_source: str, markets: pd.DataFrame, mode: str) -> dict:
    bet, run, dist = analysis["bet"], analysis["run"], analysis["distribution"]
    market = markets[markets["ticker"] == bet["ticker"]].iloc[0]
    event = market["event_ticker"]
    stake = float(bet["stake"])
    return {
        "mode": mode, "status": "proposed",
        "proposed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "email_sent_at_et": "",
        "event_ticker": event, "target_date": f"{analysis['target_date']:%Y-%m-%d}", "market_ticker": bet["ticker"],
        "contract_url": contract_url(KALSHI_SERIES_TICKER, event),
        "question": f"{market['title']} Rule: {market['rules_primary']}",
        "side": bet["side"], "entry_price": round(float(bet["price"]), 4), "stake": stake,
        "win_prob": round(float(bet["win_prob"]), 4), "model_prob_yes": round(float(bet["model_prob_yes"]), 4),
        "market_prob_yes": round(float(bet["market_prob_yes"]), 4), "edge": round(float(bet["edge"]), 4),
        "expected_profit": round(float(betting.expected_profit(stake, bet["win_prob"], bet["price"])), 2),
        "payout_if_win": round(stake / float(bet["price"]), 2), "forced": bool(analysis["forced"]),
        "nbm_run_utc": f"{run['runtime_utc']:%Y-%m-%dT%H:%MZ}", "lead_hours": int(run["lead_hours"]),
        "nbm_forecast_f": float(run["forecast_f"]), "model_mean_f": round(dist.mean, 2), "model_sd_f": round(dist.std, 2),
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
        f"3. Side: {record['side']}",
        f"4. Entry price: ${record['entry_price']:.2f} per $1 of payout ({record['side']} ask at the time of this email)",
        f"5. Amount: ${record['stake']:.0f}",
        f"6. Our probability that this bet wins: {record['win_prob']:.0%}",
        "",
        f"Expected profit = s*q/p - s = {record['stake']:.0f}*{record['win_prob']:.3f}/{record['entry_price']:.2f} - {record['stake']:.0f} "
        f"= ${record['expected_profit']:.2f}. If it wins the bet pays ${record['payout_if_win']:.2f}.",
        "",
        "Thanks,",
        TEAM_NAME or "<team name>",
        "",
        "-" * 72,
        "BEFORE SENDING (delete everything from the dashed line down):",
        f"[ ] Open the contract link, confirm it shows {record['market_ticker']} and that the question above matches the page.",
        f"[ ] Check the {record['side']} price on screen. The draft assumes ${record['entry_price']:.2f}. If it moved by more than",
        "    2 cents, rerun `python -m src.daily_bet`: the bet may no longer pass.",
        "[ ] Take the screenshot (price, contract name and the clock visible) and attach it.",
        "[ ] Send. The send time is the official entry time; no changes afterwards.",
        "[ ] Run `python -m src.daily_bet --record --sent-at \"YYYY-MM-DD HH:MM\"` (add --price if the entry price changed).",
        "",
        f"Why this bet: {record['rationale']}",
    ]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Record and settle
# --------------------------------------------------------------------------- #
def record_bet(log: pd.DataFrame, proposal: dict, strategy: betting.Strategy, sent_at: str | None = None,
               price: float | None = None, stake: float | None = None, mode: str = "official") -> pd.DataFrame:
    """Append a proposal to the log as a placed bet, enforcing the course rules."""
    placed = log[log["status"] == "placed"]
    if mode == "official":
        if len(placed) >= strategy.total_bets:
            raise ValueError(f"All {strategy.total_bets} bets are already in the log")
        if proposal["event_ticker"] in set(placed["event_ticker"]):
            raise ValueError(f"There is already a bet on {proposal['event_ticker']}: one bet per event")
    row = dict(proposal)
    if price is not None:
        row["entry_price"] = float(price)
    if stake is not None:
        row["stake"] = float(stake)
    if not 0 < row["entry_price"] < 1:
        raise ValueError("entry price must be between 0 and 1")
    if not 0 < row["stake"] <= strategy.max_stake:
        raise ValueError(f"stake must be positive and at most {strategy.max_stake:.0f}")
    row["edge"] = round(row["win_prob"] - row["entry_price"], 4)
    row["expected_profit"] = round(float(betting.expected_profit(row["stake"], row["win_prob"], row["entry_price"])), 2)
    row["payout_if_win"] = round(row["stake"] / row["entry_price"], 2)
    row.update({"status": "placed", "mode": mode, "bet_no": len(placed) + 1,
                "email_sent_at_et": sent_at or pd.Timestamp.now(tz=NYC_TIMEZONE).strftime("%Y-%m-%d %H:%M")})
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
        won = (market["result"] == "yes") == (row["side"] == "YES")
        payout = row["stake"] / row["entry_price"] if won else 0.0
        out.loc[i, ["result", "settled_high_f", "won", "payout", "profit", "brier_term"]] = [
            market["result"], market["expiration_value"], won, round(payout, 2), round(payout - row["stake"], 2),
            round((row["win_prob"] - float(won)) ** 2, 4)]
    return out


def log_summary(log: pd.DataFrame, strategy: betting.Strategy) -> str:
    placed = log[log["status"] == "placed"]
    settled = placed[placed["result"].isin(["yes", "no"])]
    staked_open = placed.loc[~placed.index.isin(settled.index), "stake"].sum()
    lines = [f"Bets placed: {len(placed)} of {strategy.total_bets}; settled: {len(settled)}; dollars at risk now: {staked_open:.0f}"]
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
    parser.add_argument("--rehearsal", action="store_true", help="practice run: separate files, betting window not enforced")
    parser.add_argument("--strategy", default=None, help="strategy JSON (default: strategy.local.json if present)")
    parser.add_argument("--observed-max-so-far", type=float, default=None, help="same-day bets: highest temperature already recorded")
    parser.add_argument("--record", action="store_true", help="copy the last proposal into the bet log (after the email is sent)")
    parser.add_argument("--sent-at", default=None, help="with --record: Eastern time the email was sent, 'YYYY-MM-DD HH:MM'")
    parser.add_argument("--price", type=float, default=None, help="with --record: entry price actually shown in the screenshot")
    parser.add_argument("--stake", type=float, default=None, help="with --record: dollars actually bet")
    parser.add_argument("--settle", action="store_true", help="fill in outcomes of logged bets and print the running totals")
    args = parser.parse_args(argv)

    strategy, strategy_source = betting.load_strategy(args.strategy)
    mode = "rehearsal" if args.rehearsal else "official"
    folder = bets_dir(args.rehearsal)
    log_path, proposal_path = folder / "bet_log.csv", folder / "last_proposal.json"
    log = load_bet_log(log_path)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)

    if args.settle:
        events = log.loc[log["status"] == "placed", "event_ticker"].dropna().unique()
        if len(events):
            markets = pd.concat([ds.fetch_kalshi_markets(KALSHI_SERIES_TICKER, event_ticker=e) for e in events], ignore_index=True)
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

    now_local = pd.Timestamp.now(tz=NYC_TIMEZONE)
    target = pd.Timestamp(args.date) if args.date else default_target(now_local)
    event = kalshi_event_ticker(KALSHI_SERIES_TICKER, target)
    print(f"{'REHEARSAL' if args.rehearsal else 'OFFICIAL'} run at {now_local:%Y-%m-%d %H:%M} ET | event {event} | strategy: {strategy_source}")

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

    pairs, observed = load_pairs(), load_observed()
    pairs = latest_forecast_rows(pairs, fetch_live_runs(), observed, refresh_hourly_obs())
    markets = ds.fetch_kalshi_markets(KALSHI_SERIES_TICKER, event_ticker=event)
    if len(markets) < 2:
        raise SystemExit(f"Kalshi has no open market for {event} yet (markets open at 10:00 ET the day before).")
    if (markets["status"] != "active").any():
        raise SystemExit(f"{event} is not open for trading (status: {sorted(markets['status'].unique())}).")

    today = now_local.tz_localize(None).normalize()
    observed_max = args.observed_max_so_far
    if target == today and observed_max is None:
        try:
            reported = ds.fetch_observed_max_so_far(CLI_STATION, target)
        except Exception as exc:
            reported = None
            print(f"(could not read today's observations: {exc})")
        if reported is not None:
            observed_max = float(np.floor(reported + 0.5)) - 1  # hourly reports can miss the peak by a degree
            print(f"Same-day event: highest report so far {reported:.1f}F, conditioning on high >= {observed_max:.0f}F")
    if target == today:
        print("WARNING: same-day event. The model does not use today's observations beyond that floor, while the market "
              "does. Prefer tomorrow's event unless it is still early morning.")

    left = events_left(target)
    forced = (not args.rehearsal) and betting.must_bet_today(len(placed), left, strategy)
    analysis = analyse_event(pairs, markets, target, strategy, must_bet=forced, observed_max_so_far=observed_max)
    run, dist, table = analysis["run"], analysis["distribution"], analysis["table"]
    run_age = (pd.Timestamp.now("UTC").tz_localize(None) - run["runtime_utc"]) / pd.Timedelta(hours=1)
    print(f"\nNBM run {run['runtime_utc']:%Y-%m-%d %H}Z ({run_age:.1f} h old, lead {int(run['lead_hours'])} h): forecast {run['forecast_f']:.0f}F, "
          f"spread {run['spread_f']:.0f}F | model mean {dist.mean:.1f}F, sd {dist.std:.1f}F, 80% interval {dist.quantile(0.1)}-{dist.quantile(0.9)}F "
          f"| trained on {analysis['n_train']} days")
    if run_age > MAX_RUN_AGE_HOURS:
        print(f"WARNING: the newest NBM run is {run_age:.0f} h old. Check the data source before betting.")
    print("\nBins (probabilities; bid/ask in dollars):")
    print(table[["label", "model_prob", "market_prob", "blend_prob", "yes_bid", "yes_ask", "yes_ask_size"]].round(3).to_string(index=False))
    ranked = analysis["candidates"].sort_values("edge", ascending=False)
    print("\nBest candidate bets by edge:")
    print(ranked[["label", "side", "price", "win_prob", "edge", "expected_return", "stake", "expected_profit", "spread", "passes"]]
          .head(6).round(3).to_string(index=False))
    if not args.rehearsal:
        print(f"\nBets placed {len(placed)} of {strategy.total_bets}; events left including this one: {left}"
              + (" -> a bet is REQUIRED today" if forced else ""))

    bet = analysis["bet"]
    if bet is None:
        print(f"\nRECOMMENDATION: NO BET on {event}. No candidate has edge >= {strategy.min_edge:.0%} with a tradeable quote. Keep the cash.")
        proposal_path.unlink(missing_ok=True)
        return
    record = proposal_record(analysis, strategy, strategy_source, markets, mode)
    contracts = record["stake"] / record["entry_price"]
    print(f"\nRECOMMENDATION: {'FORCED ' if analysis['forced'] else ''}BET {record['side']} on '{bet['label']}' ({record['market_ticker']}) "
          f"at ${record['entry_price']:.2f}, stake ${record['stake']:.0f}")
    print(f"  win probability {record['win_prob']:.1%} | edge {record['edge']:+.1%} | expected profit ${record['expected_profit']:+.2f} "
          f"| pays ${record['payout_if_win']:.2f} if it wins | about {contracts:.0f} contracts")
    print(f"  {record['rationale']}")

    proposal_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    draft_path = folder / f"email_{record['target_date']}_{record['market_ticker']}.txt"
    draft_path.write_text(email_draft(record, len(placed) + 1, strategy.total_bets, args.rehearsal), encoding="utf-8")
    print(f"\nEmail draft: {draft_path}\nProposal:    {proposal_path}")
    if args.rehearsal:
        log = record_bet(log, record, strategy, mode="rehearsal")
        save_bet_log(log, log_path)
        print(f"Rehearsal bet logged in {log_path} (nothing was sent). Settle it later with --rehearsal --settle.")
    else:
        print("Nothing was sent or logged. Send the email yourself, then run with --record.")


if __name__ == "__main__":
    main()
