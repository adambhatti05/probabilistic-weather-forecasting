"""Data and manual actions for the local Streamlit dashboard."""
from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
from PIL import Image

from src import betting, daily_bet as db, data_sources as ds
from src.build_dataset import HourlyObs, load_hourly_obs, load_observed, load_pairs
from src.config import ASOS_STATION, COURSE_BANKROLL, COURSE_BETS, COURSE_MAX_STAKE, COURSE_TIMEZONE, KALSHI_SERIES_TICKER
from src.predict import kalshi_event_ticker, predict_target
from src.probability_model import bins_partition_integers


@dataclass
class Snapshot:
    target: pd.Timestamp
    mode: str
    decision: pd.Timestamp | None
    markets: pd.DataFrame = field(default_factory=pd.DataFrame)
    readings: pd.DataFrame = field(default_factory=pd.DataFrame)
    forecast: dict | None = None
    analysis: dict | None = None
    messages: dict = field(default_factory=dict)
    training_range: tuple | None = None
    observed_source: str = ""
    loaded_at: pd.Timestamp = field(default_factory=db.utc_now)
    # Kept so the book can be fetched again and the same analysis repeated before a draft.
    pairs: pd.DataFrame | None = field(default=None, repr=False)
    floor: float | None = None
    # The book exactly as Kalshi returned it, also when it failed validation (to say why).
    raw_markets: pd.DataFrame = field(default_factory=pd.DataFrame, repr=False)


def load_snapshot(target, mode, strategy):
    """Fetch each public feed independently so one outage needn't hide the others."""
    model_name = db.bet_model()
    target = pd.Timestamp(target).normalize()
    snap = Snapshot(target, mode, db.utc_now())
    history = mode == "Historical replay"
    if mode not in ("Live market", "Historical replay"):
        raise ValueError("Unknown data source")
    if history:
        try:
            snap.markets, snap.decision = db.archived_snapshot(target, strategy.decision)
        except (ValueError, KeyError, OSError, RuntimeError) as exc:
            snap.messages["Kalshi"] = str(exc)
            snap.decision = None
            return snap  # no genuine historical decision timestamp
    try:
        if history:
            readings = load_hourly_obs()
            snap.observed_source = "Cached IEM ASOS"
        else:
            day = snap.decision.tz_localize(None).normalize()
            readings = ds.fetch_iem_asos(ASOS_STATION, day - pd.Timedelta(days=1), day + pd.Timedelta(days=1))
            snap.observed_source = "IEM ASOS"
        snap.readings = readings.dropna(subset=["valid_utc", "temp_f"]).sort_values("valid_utc")
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        snap.messages["Station observations"] = str(exc)
    pairs = None
    try:
        pairs = load_pairs()
        if not history:
            pairs = db.live_bet_forecast_rows(pairs, model_name)
        verified = pairs.loc[pairs.observed_f.notna(), "target_date"]
        if len(verified):
            snap.training_range = (verified.min(), verified.max())
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        pairs = None
        snap.messages["Weather guidance"] = str(exc)
    if not history:
        # Read the short-lived quote after the slower weather requests.
        try:
            event = kalshi_event_ticker(KALSHI_SERIES_TICKER, target)
            snap.markets = ds.fetch_kalshi_markets(KALSHI_SERIES_TICKER, event_ticker=event)
        except (ValueError, KeyError, OSError, RuntimeError) as exc:
            snap.messages["Kalshi"] = str(exc)
        snap.decision = db.utc_now()
    snap.loaded_at = db.utc_now()
    snap.raw_markets = snap.markets
    if not snap.markets.empty:
        try:
            db.validate_markets(snap.markets, target, snap.decision, replay=history)
            if not bins_partition_integers(snap.markets):
                raise ValueError("Contract bounds do not partition the integer temperatures")
        except (ValueError, KeyError, TypeError) as exc:
            snap.messages["Kalshi"] = str(exc)
            snap.markets = pd.DataFrame()
    elif "Kalshi" not in snap.messages:
        snap.messages["Kalshi"] = "No contracts returned for this target."
    cutoff = snap.decision.tz_localize(None) - pd.Timedelta(minutes=15)
    floor = None
    if len(snap.readings):
        latest = cutoff if history else snap.decision.tz_localize(None)
        snap.readings = snap.readings[snap.readings.valid_utc <= latest]
    if pairs is None:
        return snap
    snap.pairs = pairs
    try:
        if target.date() == snap.decision.tz_convert(COURSE_TIMEZONE).date():
            if snap.readings.empty:
                raise ValueError("Same-day forecasting needs a published Central Park reading.")
            floor = HourlyObs(snap.readings).max_so_far([target], [cutoff])[0]
            if not np.isfinite(floor):
                raise ValueError("No observed floor for this climate day.")
            snap.floor = floor
        if snap.markets.empty:
            snap.forecast = predict_target(pairs, target, db.FITTED_SPECS[model_name],
                                           observed_max_so_far=floor, decision_utc=snap.decision)
        else:
            snap.analysis = db.analyse_event(pairs, snap.markets, target, strategy, must_bet=False,
                                             observed_max_so_far=floor, decision_utc=snap.decision, model_name=model_name)
            snap.forecast = snap.analysis
    except (ValueError, KeyError, TypeError, RuntimeError) as exc:
        snap.messages["Forecast"] = str(exc)
    return snap


def cached_bins(path, target):
    """Read a single complete, timestamped snapshot for the configured betting model from src.predict."""
    if not path.is_file():
        return None
    log = pd.read_csv(path)
    if not {"model_name", "decision_utc", "retrieved_at_utc"}.issubset(log):
        return None  # legacy logs cannot establish which model generated the numbers
    cases = log[log["model_name"].eq(db.bet_model()) & log["target_date"].eq(str(target))]
    if cases.empty:
        return None
    last = cases.iloc[-1]
    bins = cases[cases.retrieved_at_utc.eq(last.retrieved_at_utc) & cases.decision_utc.eq(last.decision_utc)].copy()
    probs = bins.model_prob.to_numpy(float)
    if (len(bins) != 6 or bins.bin_source.nunique() != 1 or not bins_partition_integers(bins)
            or not np.isfinite(probs).all() or np.any(probs < 0) or not np.isclose(probs.sum(), 1)):
        raise ValueError("Saved prediction has an incomplete or invalid six-bin distribution.")
    if last.bin_source not in ("kalshi", "synthetic"):
        raise ValueError("Unknown source for saved bins.")
    label = "Cached Kalshi bins" if last.bin_source == "kalshi" else "Synthetic bin boundaries · cached forecast"
    return bins.sort_values("low_f"), label, db.timestamp(last.decision_utc, "cached decision")


def official_log(folder):
    log = db.load_bet_log(folder / "bet_log.csv")
    if len(log) and (not log["mode"].eq("official").all() or not log["status"].eq("placed").all()):
        raise ValueError("Official log contains unexpected records. Check the private bet log before continuing.")
    return log.reindex(columns=db.BET_LOG_COLUMNS)


def checked_proposal(snap, strategy, source, log):
    """Recheck the full book and all official limits at the instant of drafting."""
    if snap.mode != "Live market" or not snap.analysis or snap.analysis["bet"] is None or snap.analysis["forced"]:
        raise ValueError("A qualifying, unforced live opportunity is required.")
    now = db.utc_now()
    db.validate_markets(snap.markets, snap.target, now)
    ends = snap.markets.apply(db.settlement_time, axis=1)
    problems = db.window_problems(snap.target, now, ends.max())
    if problems or (ends <= now).any():
        raise ValueError("; ".join(problems) or "This event is due to settle.")
    record = db.proposal_record(snap.analysis, strategy, source, snap.markets, "official")
    db.record_bet(log, record, strategy, sent_at=record["proposed_at_utc"])
    return record


def revalidate(snap, strategy):
    """Fetch the six-contract book again and repeat the analysis on it.

    A snapshot may be up to five minutes old, and a price can move inside
    that time. The draft must quote what is on the screen now, so the fresh
    book replaces the one in ``snap`` (in place: the dashboard then shows the
    numbers that went into the draft). Refuses when the chosen contract or
    side is no longer the recommendation at the new prices.
    """
    if snap.mode != "Live market" or not snap.analysis or snap.analysis["bet"] is None or snap.pairs is None:
        raise ValueError("A qualifying, unforced live opportunity is required.")
    before = snap.analysis["bet"]
    event = kalshi_event_ticker(KALSHI_SERIES_TICKER, snap.target)
    markets = ds.fetch_kalshi_markets(KALSHI_SERIES_TICKER, event_ticker=event)
    now = db.utc_now()
    db.validate_markets(markets, snap.target, now)
    if not bins_partition_integers(markets):
        raise ValueError("Contract bounds do not partition the integer temperatures")
    analysis = db.analyse_event(snap.pairs, markets, snap.target, strategy, must_bet=False,
                                observed_max_so_far=snap.floor, decision_utc=now, model_name=snap.analysis["model_name"])
    after = analysis["bet"]
    if after is None:
        raise ValueError(f"Quotes moved: {before['side']} {before['label']} no longer passes the strategy filters. Load the forecast again.")
    if (after["ticker"], after["side"]) != (before["ticker"], before["side"]):
        raise ValueError(f"Quotes moved: the recommendation changed from {before['side']} {before['label']} to "
                         f"{after['side']} {after['label']}. Load the forecast again and review it.")
    snap.markets = snap.raw_markets = markets
    snap.analysis = snap.forecast = analysis
    snap.decision = snap.loaded_at = now
    return snap


def save_draft(snap, strategy, source, folder):
    folder.mkdir(parents=True, exist_ok=True)
    with db.workflow_lock(folder):
        log = official_log(folder)
        checked_proposal(snap, strategy, source, log)  # the snapshot itself must still be inside its window
        record = checked_proposal(revalidate(snap, strategy), strategy, source, log)
        draft = db.email_draft(record, len(log) + 1, COURSE_BETS, rehearsal=False)
        filename = f"email_{record['target_date']}_{record['market_ticker']}.txt"
        db.atomic_write(folder / filename, draft)
        db.atomic_write(folder / "last_proposal.json", json.dumps(record, indent=2, allow_nan=False))
    return draft


def pending_draft(folder, log):
    path = folder / "last_proposal.json"
    if not path.is_file():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    if (record.get("mode") != "official" or record.get("forced") or record.get("quote_source") != "live snapshot"
            or record["event_ticker"] in set(log.event_ticker)):
        return None
    return record


def record_submission(folder, displayed, strategy, sent_at, confirmed, screenshot):
    if not confirmed or not screenshot:
        raise ValueError("Confirm that you sent the email and attach its screenshot.")
    if len(screenshot) > 12 * 1024 * 1024:
        raise ValueError("Use a PNG or JPEG screenshot under 12 MB.")
    try:
        with Image.open(BytesIO(screenshot)) as picture:
            ext = {"PNG": "png", "JPEG": "jpg"}.get(picture.format)
            if not ext:
                raise ValueError("Use a PNG or JPEG screenshot.")
            picture.verify()
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("The screenshot could not be read as a valid image.") from exc
    with db.workflow_lock(folder):
        log = official_log(folder)
        if displayed is None or displayed != pending_draft(folder, log):
            raise ValueError("The pending draft changed or was already recorded. Review the current draft.")
        ref = Path("screenshots") / f"{uuid4().hex}.{ext}"
        log = db.record_bet(log, {**displayed, "screenshot_ref": ref.as_posix()}, strategy, sent_at=sent_at)
        path = folder / ref
        path.parent.mkdir(exist_ok=True)
        try:
            path.write_bytes(screenshot)
            db.save_bet_log(log, folder / "bet_log.csv")
        except OSError:
            path.unlink(missing_ok=True)
            raise
    return int(log.iloc[-1].bet_no)


def refresh_settlements(folder):
    with db.workflow_lock(folder):
        log = official_log(folder)
        if log.empty:
            return
        markets = [ds.fetch_kalshi_markets(KALSHI_SERIES_TICKER, event_ticker=t) for t in log.event_ticker.unique()]
        db.save_bet_log(db.settle_log(log, pd.concat(markets, ignore_index=True)), folder / "bet_log.csv")


def bankroll(log):
    settled = log.result.isin(["yes", "no"])
    staked = log.stake.astype(float).sum()
    cash = COURSE_BANKROLL - staked + log.loc[settled, "payout"].astype(float).sum()
    slots = max(0, COURSE_BETS - len(log))
    capacity = max(0., min(COURSE_BANKROLL - staked, slots * COURSE_MAX_STAKE))
    return cash, slots, capacity


def verified_scores(processed):
    """Only dated real-bin cases that agree with the local CLI observation."""
    scores = pd.read_csv(processed / "validation_scores.csv", parse_dates=["target_date"])
    truth = load_observed(processed / "observed_highs.csv")[["date", "high_f"]]
    scores = scores.merge(truth, left_on="target_date", right_on="date", validate="many_to_one")
    numeric = scores[["observed_f", "abs_error", "bin_brier", "rps"]].to_numpy(float)
    valid = (np.isfinite(numeric).all(axis=1) & scores.abs_error.ge(0) & scores.bin_brier.between(0, 1)
             & scores.rps.ge(0) & scores.observed_f.eq(scores.high_f))
    models = ["empirical_gfs", "lamp_obs"]
    if "bin_probs" in scores:  # a few early Kalshi events listed five bins; the views here are six-bin
        valid &= scores.bin_probs.map(lambda text: len(json.loads(text)) == 6)
    eligible = scores[valid & scores.bin_source.eq("kalshi") & scores.model_name.isin(models)
                      & (scores.target_date.dt.date < db.utc_now().tz_convert(COURSE_TIMEZONE).date())].copy()
    if eligible.duplicated(["target_date", "lead_hours", "model_name"]).any():
        raise ValueError("Duplicate forecast cases in validation_scores.csv.")
    if eligible.model_name.nunique() == 2:
        paired = eligible.groupby(["target_date", "lead_hours"]).model_name.transform("size").eq(2)
        eligible = eligible[paired]
    return eligible


def calibration_rows(cases):
    from src.validate_model import pooled_calibration

    out = cases.copy()
    for col in ("bin_probs", "bin_outcomes"):
        out[col] = out[col].map(json.loads)
    probabilities = np.asarray(out.bin_probs.to_list(), dtype=float)
    outcomes = np.asarray(out.bin_outcomes.to_list(), dtype=float)
    if (probabilities.shape != (len(out), 6) or outcomes.shape != probabilities.shape
            or not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1 + 1e-9).any()
            or not np.allclose(probabilities.sum(axis=1), 1) or not np.isin(outcomes, [0, 1]).all()
            or not (outcomes.sum(axis=1) == 1).all()
            or not np.allclose(((probabilities - outcomes)**2).mean(axis=1), out.bin_brier)):
        raise ValueError("Calibration inputs do not match the saved six-bin scores.")
    return pd.concat([pooled_calibration(out, name).assign(model=name)
                      for name in out.model_name.unique()], ignore_index=True)


# --------------------------------------------------------------------------- #
# What the dashboard shows: probabilities, prices, the recommendation, safety
# --------------------------------------------------------------------------- #
def event_url(event_ticker):
    """Kalshi page of one event.

    Kalshi has no page for a single temperature bracket: a market ticker in
    the address is not understood and lands on a different day's event. Every
    link therefore goes to the event page, and the bracket and its ticker are
    shown next to the link.
    """
    return db.contract_url(KALSHI_SERIES_TICKER, event_ticker)


def probability_comparison(analysis):
    """One row per bracket: three probability sources, YES and NO, and the prices to buy.

    model   our forecast distribution summed over the bracket
    market  normalised bid/ask midpoints: mid_i / sum(mid), mid_i = (YES bid_i + YES ask_i) / 2
    blend   (1 - market_weight) * model + market_weight * market (the number the bets are priced on)
    NO      1 - YES, for each source

    Prices are a different thing from probabilities: ``yes_ask`` is what one
    YES contract costs now, ``no_ask`` = 1 - YES bid is what one NO contract
    costs now. Neither is a midpoint.
    """
    table = analysis["table"].sort_values("low_f").reset_index(drop=True)
    out = pd.DataFrame({"ticker": table["ticker"], "label": table["label"], "low_f": table["low_f"], "high_f": table["high_f"]})
    for source, column in (("model", "model_prob"), ("market", "market_prob"), ("blend", "blend_prob")):
        yes = table[column].to_numpy(float)
        if not np.isfinite(yes).all() or (yes < -1e-12).any() or not np.isclose(yes.sum(), 1, atol=1e-9):
            raise ValueError(f"The {source} probabilities do not form a distribution over the brackets.")
        out[f"{source}_yes"], out[f"{source}_no"] = yes, 1 - yes
    out["model_minus_market"] = out["model_yes"] - out["market_yes"]
    out["yes_bid"], out["yes_ask"] = table["yes_bid"].to_numpy(float), table["yes_ask"].to_numpy(float)
    out["no_bid"], out["no_ask"] = 1 - out["yes_ask"], 1 - out["yes_bid"]
    out["spread"] = out["yes_ask"] - out["yes_bid"]
    out["event_url"] = [event_url(ticker) for ticker in table["event_ticker"]]
    return out


def filter_failures(row, strategy):
    """Why one candidate (a row of ``betting.candidate_bets``) does not qualify. Empty = it qualifies."""
    reasons = []
    if not row["tradeable"]:
        if row["spread"] > strategy.max_spread + 1e-9:
            reasons.append(f"bid/ask spread {row['spread']:.2f} is above the limit {strategy.max_spread:.2f}")
        if not strategy.min_price - 1e-9 <= row["price"] <= strategy.max_price + 1e-9:
            reasons.append(f"price ${row['price']:.2f} is outside ${strategy.min_price:.2f}-${strategy.max_price:.2f}")
        if not reasons:
            reasons.append("the book is one-sided or has no size on this side")
    if row["edge"] < strategy.min_edge - 1e-9:
        reasons.append(f"edge {100 * row['edge']:+.1f} pp is below the minimum {100 * strategy.min_edge:.1f} pp")
    if row["win_prob"] < strategy.min_win_prob - 1e-9:
        reasons.append(f"win probability {row['win_prob']:.1%} is below the minimum {strategy.min_win_prob:.0%}")
    if row["stake"] < max(strategy.min_stake, 1.0):
        reasons.append(f"Kelly stake ${row['stake']:.0f} is below the minimum ${strategy.min_stake:.0f}")
    return reasons


def recommendation(snap, strategy):
    """Everything the recommendation card shows, from the analysis in ``snap``. None = no bet."""
    analysis = snap.analysis
    if not analysis or analysis["bet"] is None:
        return None
    bet = analysis["bet"]
    row = probability_comparison(analysis).set_index("ticker").loc[bet["ticker"]]
    market = snap.markets.set_index("ticker").loc[bet["ticker"]]
    side, price, stake, win = bet["side"], float(bet["price"]), float(bet["stake"]), float(bet["win_prob"])
    executable = float(row["yes_ask"] if side == "YES" else row["no_ask"])
    wins_when = f"inside {row['label']}" if side == "YES" else f"outside {row['label']}"
    card = {
        "target_date": pd.Timestamp(analysis["target_date"]), "event_ticker": market["event_ticker"], "ticker": bet["ticker"],
        "label": row["label"], "side": side, "url": row["event_url"], "wins_when": wins_when,
        "model_yes": float(row["model_yes"]), "market_yes": float(row["market_yes"]),
        "blend_yes": float(row["blend_yes"]), "blend_no": float(row["blend_no"]),
        "win_prob": win, "price": price, "executable_price": executable, "price_with_fee": float(bet["price_with_fee"]),
        "yes_bid": float(row["yes_bid"]), "yes_ask": float(row["yes_ask"]), "spread": float(row["spread"]),
        "edge": float(bet["edge"]), "expected_return": float(bet["expected_return"]), "kelly_full": float(bet["kelly_full"]),
        "stake": stake, "expected_profit": float(bet["expected_profit"]), "payout_if_win": stake / price,
        "contracts": stake / price, "forced": bool(analysis["forced"]),
        "question": market["title"], "rules": market["rules_primary"],
    }
    card["why"] = (
        f"Our blended estimate gives {side} a {win:.1%} chance to win (the daily high lands {wins_when}). "
        f"Buying {side} costs ${price:.2f} per $1 of payout, which breaks even at a {price:.1%} chance. "
        f"The difference, {100 * card['edge']:+.1f} percentage points, is the edge. "
        f"For YES on this bracket the weather model says {card['model_yes']:.1%} and the Kalshi midpoints say "
        f"{card['market_yes']:.1%}; with a market weight of {strategy.market_weight:.2f} the blend is {card['blend_yes']:.1%}.")
    return card


def safety_checks(snap, now=None):
    """The live-market conditions, each with a verdict and the facts behind it.

    Returns a list of ``{"check", "ok", "detail"}``. Every check must pass
    before a recommendation is shown as something to act on. The book is
    fetched once more when the draft is generated (``revalidate``).
    """
    now = db.utc_now() if now is None else now
    target = pd.Timestamp(snap.target).normalize()
    event = kalshi_event_ticker(KALSHI_SERIES_TICKER, target)
    book = snap.raw_markets
    checks = []

    def add(check, ok, detail):
        checks.append({"check": check, "ok": bool(ok), "detail": detail})

    def et(stamp):
        return stamp.tz_convert(COURSE_TIMEZONE).strftime("%b %d %H:%M ET")

    if book.empty:
        reason = snap.messages.get("Kalshi", "Kalshi returned no contracts for this date.")
        for check in ("Six contracts of the right event", "Market is active", "Inside trading hours", "Quote is fresh"):
            add(check, False, reason)
    else:
        tickers = book["ticker"].astype(str)
        right = (len(book) == 6 and tickers.nunique() == 6 and book["event_ticker"].eq(event).all()
                 and tickers.str.startswith(event + "-").all() and bins_partition_integers(book))
        add("Six contracts of the right event", right,
            f"{len(book)} contracts of {', '.join(sorted(book['event_ticker'].astype(str).unique()))}; expected six brackets of {event} that cover every temperature once")
        statuses = sorted(book["status"].astype(str).unique())
        add("Market is active", statuses == ["active"], f"Kalshi status: {', '.join(statuses)}")
        opened = pd.to_datetime(book["open_time"], utc=True, errors="coerce")
        closed = pd.to_datetime(book["close_time"], utc=True, errors="coerce")
        if opened.isna().any() or closed.isna().any():
            add("Inside trading hours", False, "Kalshi gave no open or close time")
        else:
            inside = bool(((opened <= now) & (now < closed)).all())
            state = "open now" if inside else "not open yet" if (opened > now).any() else "closed"
            add("Inside trading hours", inside, f"{state}: trading runs {et(opened.max())} to {et(closed.min())}")
        quoted = pd.to_datetime(book["quote_at_utc"], utc=True, errors="coerce")
        if quoted.isna().any():
            add("Quote is fresh", False, "no quote time")
        else:
            age = now - quoted.min()
            add("Quote is fresh", pd.Timedelta(0) <= age <= db.QUOTE_LIFETIME,
                f"prices read from Kalshi {age.total_seconds() / 60:.1f} min ago; limit {db.QUOTE_LIFETIME.total_seconds() / 60:.0f} min")
        if snap.markets.empty and "Kalshi" in snap.messages:
            add("Book passes validation", False, snap.messages["Kalshi"])

    forecast = snap.forecast
    if not forecast:
        why = snap.messages.get("Forecast") or snap.messages.get("Weather guidance") or "No forecast was computed."
        add("Forecast is for the target date", False, why)
    else:
        run = forecast["run"]
        age = (snap.decision.tz_convert("UTC").tz_localize(None) - run["runtime_utc"]) / pd.Timedelta(hours=1)
        same_day = pd.Timestamp(forecast["target_date"]).normalize() == target and pd.Timestamp(run["target_date"]).normalize() == target
        add("Forecast is for the target date", same_day,
            f"NBM run {run['runtime_utc']:%b %d %H}Z ({age:.1f} h old at the decision) forecasts {pd.Timestamp(run['target_date']):%b %d}; target {target:%b %d}")

    analysis = snap.analysis
    if not analysis:
        add("Model and market are the same event", False, "No joint analysis of forecast and book.")
    else:
        table = analysis["table"]
        # The event ticker carries the day the contracts settle on, e.g. KXHIGHNY-26DEC09.
        market_days = table["event_ticker"].map(ds.parse_kalshi_event_date)
        same = (pd.Timestamp(analysis["target_date"]).normalize() == target and table["event_ticker"].eq(event).all()
                and market_days.eq(target).all() and set(table["ticker"]) == set(snap.markets["ticker"]))
        add("Model and market are the same event", same, f"forecast day {pd.Timestamp(analysis['target_date']):%Y-%m-%d}, market {event}")
        bet = analysis["bet"]
        if bet is not None:
            quote = snap.markets.set_index("ticker").loc[bet["ticker"]]
            ask = float(quote["yes_ask"]) if bet["side"] == "YES" else 1 - float(quote["yes_bid"])
            ok = bool(np.isclose(float(bet["price"]), ask, atol=5e-5))
            listed = quote.get("yes_ask" if bet["side"] == "YES" else "no_ask")
            if listed is not None and pd.notna(listed):
                ok &= bool(np.isclose(float(listed), ask, atol=5e-5))
            add("Recommendation uses the executable price", ok,
                f"{bet['side']} {bet['ticker']} priced at ${float(bet['price']):.4f}; the book's {bet['side']} ask is ${ask:.4f}")
    return checks


def trade_status(snap, strategy, source, log, now=None, demo=False):
    """Can the dashboard present something to act on right now, and if not, exactly why.

    ``demo`` is for showing the live rule after the project's betting phase:
    the market and forecast checks are unchanged, the course rules (window,
    five bets, bankroll) are not consulted, and a qualifying side comes back
    as "demo", which never offers a draft and is never recorded.

    ``state`` is one of
      "actionable"  every safety check and every course rule passes and a side qualifies
      "demo"        every safety check passes and a side qualifies; demonstration only
      "no_edge"     market and forecast are fine, no side passes the strategy filters
      "blocked"     a safety check or a course rule fails (closed, stale, wrong event, no forecast, ...)
      "replay"      historical replay: research only, never a recommendation to act on
      "empty"       nothing loaded
    """
    if snap is None:
        return {"state": "empty", "reasons": ["Nothing is loaded yet. Press Load forecast."], "checks": []}
    if snap.mode != "Live market":
        return {"state": "replay", "reasons": ["Historical replay shows what the rule would have done at an archived decision time."], "checks": []}
    checks = safety_checks(snap, now)
    reasons = [f"{c['check']}: {c['detail']}" for c in checks if not c["ok"]]
    if reasons:
        return {"state": "blocked", "reasons": reasons, "checks": checks}
    if snap.analysis["bet"] is None:
        ranked = snap.analysis["candidates"].sort_values("edge", ascending=False).head(3)
        closest = [f"{row['side']} {row['label']}: " + "; ".join(filter_failures(row, strategy)) for _, row in ranked.iterrows()]
        return {"state": "no_edge", "reasons": closest, "checks": checks}
    if demo:
        return {"state": "demo", "reasons": [], "checks": checks}
    try:
        checked_proposal(snap, strategy, source, log)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        checks.append({"check": "Course rules allow this bet", "ok": False, "detail": str(exc)})
        return {"state": "blocked", "reasons": [f"Course rules: {exc}"], "checks": checks}
    checks.append({"check": "Course rules allow this bet", "ok": True,
                   "detail": "inside the betting window, under five bets, one bet per event, within the bankroll"})
    return {"state": "actionable", "reasons": [], "checks": checks}


def tradable_events(markets, now):
    """Events whose six contracts are all active and inside trading hours at ``now``, nearest first."""
    rows = []
    for event, group in markets.groupby("event_ticker"):
        opened = pd.to_datetime(group["open_time"], utc=True, errors="coerce")
        closed = pd.to_datetime(group["close_time"], utc=True, errors="coerce")
        if (len(group) == 6 and group["status"].eq("active").all() and opened.notna().all() and closed.notna().all()
                and (opened <= now).all() and (now < closed).all()):
            rows.append({"event_ticker": event, "target_date": pd.Timestamp(group["target_date"].iloc[0]).normalize(),
                         "open_time": opened.max(), "close_time": closed.min()})
    return pd.DataFrame(rows, columns=["event_ticker", "target_date", "open_time", "close_time"]).sort_values("target_date").reset_index(drop=True)


def live_targets(now=None):
    """Target days worth loading now, best first.

    The first choice is the day the command line would pick (tomorrow once
    its market has opened at 10:00 Eastern, otherwise today), provided its
    market is open; then the other open events, nearest first. If Kalshi
    cannot be asked, the command-line default is returned alone.
    """
    now = db.utc_now() if now is None else now
    preferred = db.default_target(now.tz_convert(COURSE_TIMEZONE))
    try:
        events = tradable_events(ds.fetch_kalshi_markets(KALSHI_SERIES_TICKER, status="open"), now)
    except (OSError, ValueError, KeyError, RuntimeError):
        return [preferred]
    open_days = list(events["target_date"])
    ordered = [day for day in [preferred] if day in open_days] + [day for day in open_days if day != preferred]
    return ordered or [preferred]


def pacing(log, target, strategy):
    """Five-bet calendar: bets placed, events left, and whether skipping this event makes five impossible."""
    left = db.events_left(pd.Timestamp(target))
    placed = len(log)
    return {"placed": placed, "events_left": left, "must_bet": betting.must_bet_today(placed, left, strategy)}
