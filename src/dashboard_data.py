"""Data and manual actions for the local Streamlit dashboard."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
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
    try:
        if target.date() == snap.decision.tz_convert(COURSE_TIMEZONE).date():
            if snap.readings.empty:
                raise ValueError("Same-day forecasting needs a published Central Park reading.")
            floor = HourlyObs(snap.readings).max_so_far([target], [cutoff])[0]
            if not np.isfinite(floor):
                raise ValueError("No observed floor for this climate day.")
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


def save_draft(snap, strategy, source, folder):
    folder.mkdir(parents=True, exist_ok=True)
    with db.workflow_lock(folder):
        log = official_log(folder)
        record = checked_proposal(snap, strategy, source, log)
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
