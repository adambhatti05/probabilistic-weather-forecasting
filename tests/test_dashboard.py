"""Offline dashboard tests. All controlled HTTP responses, prices and outcomes are synthetic."""
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from src import dashboard_data as data, daily_bet as db
from src.betting import Strategy
from test_daily_bet import weather_and_markets  # reuse the CLI's six-market fixture

APP = str(Path(__file__).resolve().parents[1] / "dashboard.py")


@pytest.fixture
def snapshot(weather_and_markets, monkeypatch):
    pairs, markets, target = weather_and_markets
    clock = pd.Timestamp("2026-12-08 21:00Z")
    monkeypatch.setattr(db, "utc_now", lambda: clock)
    monkeypatch.setattr(db, "BET_MODEL", "empirical_gfs")
    monkeypatch.setattr(data, "load_pairs", lambda: pairs)
    monkeypatch.setattr(db, "load_observed", lambda *args: pd.DataFrame())
    monkeypatch.setattr(db, "basic_forecast_rows", lambda history, observed: history)
    monkeypatch.setattr(data.ds, "fetch_kalshi_markets", lambda *args, **kwargs: markets.copy())
    monkeypatch.setattr(data.ds, "fetch_iem_asos", lambda *args: pd.DataFrame({
        "valid_utc":pd.to_datetime(["2026-12-08 20:30", "2026-12-08 21:15"]), "temp_f":[40., 100.]}))
    return data.load_snapshot(target, "Live market", Strategy(market_weight=0))


def test_live_snapshot_and_independent_outage(snapshot, monkeypatch):
    assert snapshot.analysis["table"].model_prob.sum() == pytest.approx(1)
    assert snapshot.readings.temp_f.tolist() == [40.]
    assert snapshot.analysis["bet"]["passes"] and not snapshot.analysis["forced"]
    def outage(*args, **kwargs):
        raise OSError("test outage")
    monkeypatch.setattr(data.ds, "fetch_kalshi_markets", outage)
    partial = data.load_snapshot(snapshot.target, "Live market", Strategy())
    assert partial.forecast and partial.analysis is None and partial.messages["Kalshi"] == "test outage"


def test_draft_and_manual_record_share_official_rules(snapshot, tmp_path, monkeypatch):
    strategy = Strategy(market_weight=0)
    draft = data.save_draft(snapshot, strategy, "test strategy", tmp_path)
    log = data.official_log(tmp_path)
    proposal = data.pending_draft(tmp_path, log)
    assert log.empty and f"{proposal['win_prob']:.2%}" in draft
    image = BytesIO()
    Image.new("RGB", (8, 8)).save(image, "PNG")
    sent = proposal["proposed_at_utc"]
    with pytest.raises(ValueError, match="Confirm"):
        data.record_submission(tmp_path, proposal, strategy, sent, False, image.getvalue())
    later = pd.Timestamp(sent) + pd.Timedelta(minutes=8)
    monkeypatch.setattr(db, "utc_now", lambda: later)
    with pytest.raises(ValueError, match="Stale"):
        data.checked_proposal(snapshot, strategy, "", log)
    with pytest.raises(ValueError, match="Stale"):
        data.record_submission(tmp_path, proposal, strategy, later.isoformat(), True, image.getvalue())
    # Late logging of an on-time email is valid.
    assert data.record_submission(tmp_path, proposal, strategy, sent, True, image.getvalue()) == 1
    row = data.official_log(tmp_path).iloc[0]
    assert (tmp_path / row.screenshot_ref).read_bytes() == image.getvalue()
    assert row.model == proposal["model"] == "empirical_gfs"
    assert row.win_prob == proposal["win_prob"]
    assert data.bankroll(data.official_log(tmp_path)) == (1000 - row.stake, 4, min(1000 - row.stake, 800))
    with pytest.raises(ValueError, match="already recorded"):
        data.record_submission(tmp_path, proposal, strategy, sent, True, image.getvalue())
    snapshot.mode = "Historical replay"
    with pytest.raises(ValueError, match="unforced live"):
        data.save_draft(snapshot, strategy, "", tmp_path)


@pytest.mark.parametrize("model_name", db.BET_MODELS)
def test_dashboard_matches_betting_command(model_name, weather_and_markets, snapshot, monkeypatch, tmp_path):
    """Exercise both entry points against one synthetic weather history, clock and book."""
    pairs, _, target = weather_and_markets
    pairs = pairs.assign(opinion_lav_f=pairs.observed_f - pairs.forecast_f)
    pairs.loc[pairs.target_date.eq(target), "opinion_lav_f"] = 3.0
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(db, "BET_MODEL", model_name)
    monkeypatch.setattr(db, "BETS_DIR", str(tmp_path / "bets"))
    monkeypatch.setattr(db, "load_pairs", lambda: pairs)
    monkeypatch.setattr(data, "load_pairs", lambda: pairs)
    monkeypatch.setattr(db, "fetch_live_runs", lambda: [])
    monkeypatch.setattr(db, "refresh_hourly_obs", lambda required=False: snapshot.readings)
    monkeypatch.setattr(db, "latest_forecast_rows", lambda history, runs, observed, hourly: history)
    wrong_loader = "basic_forecast_rows" if model_name == "lamp_obs" else "latest_forecast_rows"
    monkeypatch.setattr(db, wrong_loader, lambda *args: pytest.fail("Requested guidance for the wrong model"))
    settings = {"market_weight": 0.25, "fee_rate": 0.07}
    (tmp_path / "strategy.local.json").write_text(json.dumps(settings))
    strategy = Strategy(**settings)
    view = data.load_snapshot(target, "Live market", strategy)
    reference = db.predict_target(pairs, target, db.FITTED_SPECS[model_name], decision_utc=view.decision)
    assert view.forecast["distribution"].mean == pytest.approx(reference["distribution"].mean)

    # Capture the full-precision CLI result before it formats the terminal table.
    cli_results = []
    analyse = db.analyse_event

    def capture(*args, **kwargs):
        result = analyse(*args, **kwargs)
        cli_results.append(result)
        return result

    monkeypatch.setattr(db, "analyse_event", capture)
    db.main(["--rehearsal", "--date", str(target.date())])
    cli, = cli_results
    assert cli["model_name"] == view.analysis["model_name"] == model_name
    pd.testing.assert_series_equal(cli["table"].model_prob, view.analysis["table"].model_prob)
    pd.testing.assert_frame_equal(cli["candidates"], view.analysis["candidates"])
    candidates = view.analysis["candidates"]
    for side, prices in [("YES", view.markets.yes_ask), ("NO", 1 - view.markets.yes_bid)]:
        rows = candidates[candidates.side.eq(side)]
        np.testing.assert_allclose(rows.price, prices)
        np.testing.assert_allclose(rows.expected_profit, rows.stake * (rows.win_prob / rows.price_with_fee - 1))

    folder = tmp_path / "bets/rehearsal"
    proposal = json.loads((folder / "last_proposal.json").read_text())
    best = view.analysis["bet"]
    assert (proposal["side"], proposal["market_ticker"], proposal["stake"]) == (best.side, best.ticker, best.stake)
    assert proposal["win_prob"] == round(best.win_prob, 4)
    db.main(["--rehearsal", "--record", "--sent-at", proposal["decision_utc"]])
    placed = db.load_bet_log(folder / "bet_log.csv").iloc[0]
    assert placed.model == proposal["model"] == model_name
    assert placed.win_prob == proposal["win_prob"]


@pytest.mark.parametrize("known,value,missing", [
    ("model", "lamp_obs", "screenshot_ref"),
    ("screenshot_ref", "screenshots/test.png", "model"),
])
def test_older_private_log_survives_schema_merge(tmp_path, known, value, missing):
    path = tmp_path / "bet_log.csv"
    pd.DataFrame([{"mode": "official", "status": "placed", known: value}]).to_csv(path, index=False)
    db.save_bet_log(data.official_log(tmp_path), path)
    row = db.load_bet_log(path).iloc[0]
    assert row[known] == value and pd.isna(row[missing])


def test_lamp_live_refresh_requires_expanded_history(weather_and_markets):
    pairs, _, _ = weather_and_markets
    with pytest.raises(ValueError, match="--expanded"):
        db.live_bet_forecast_rows(pairs.drop(columns="opinion_lav_f"), "lamp_obs")


def test_no_forced_or_crossed_market_opportunities(snapshot, monkeypatch):
    picky = data.load_snapshot(snapshot.target, "Live market", Strategy(market_weight=1))
    assert picky.analysis["bet"] is None
    book = snapshot.markets.copy()
    book.loc[0, "yes_bid"] = .99
    monkeypatch.setattr(data.ds, "fetch_kalshi_markets", lambda *a, **kw: book)
    invalid = data.load_snapshot(snapshot.target, "Live market", Strategy())
    assert invalid.markets.empty and invalid.analysis is None


def test_cached_probabilities_preserve_boundary_provenance(snapshot, tmp_path, monkeypatch):
    bins = snapshot.analysis["table"].assign(target_date="2026-12-09", model_name="empirical_gfs",
            decision_utc=snapshot.decision.isoformat(), retrieved_at_utc=snapshot.decision.isoformat(), bin_source="synthetic")
    path = tmp_path / "prediction_log.csv"
    bins.to_csv(path, index=False)
    table, source, when = data.cached_bins(path, snapshot.target.date())
    assert "Synthetic" in source and when == snapshot.decision and len(table) == 6
    monkeypatch.setattr(db, "BET_MODEL", "lamp_obs")
    assert data.cached_bins(path, snapshot.target.date()) is None
    bins = bins.assign(model_name="lamp_obs")
    bins.to_csv(path, index=False)
    assert data.cached_bins(path, snapshot.target.date())[0].model_name.eq("lamp_obs").all()
    bins.iloc[:-1].to_csv(path, index=False)
    with pytest.raises(ValueError, match="six-bin"):
        data.cached_bins(path, snapshot.target.date())


def validation_fixture(folder):
    from src.probability_model import HighDistribution, default_bins
    from src.validate_model import score_distribution
    folder.mkdir(parents=True)
    rows = []
    dates = pd.date_range("2025-12-01", periods=3)
    for i, day in enumerate(dates):
        for model, sd in [("empirical_gfs", 2), ("lamp_obs", 1.8)]:
            score = score_distribution(HighDistribution.from_normal(42, sd), 42, default_bins(42))
            for col in ("bin_probs", "bin_outcomes"):
                score[col] = json.dumps(score[col].tolist())
            rows.append(dict(target_date=day, model_name=model, lead_hours=24, observed_f=42.,
                             bin_source="synthetic" if i == 2 else "kalshi", **score))
    pd.DataFrame(rows).to_csv(folder / "validation_scores.csv", index=False)
    pd.DataFrame({"date":dates, "high_f":[42., 45., 42.]}).to_csv(folder / "observed_highs.csv", index=False)


def test_performance_only_compares_verified_matching_days(tmp_path):
    folder = tmp_path / "processed"
    validation_fixture(folder)
    cases = data.verified_scores(folder)
    assert len(cases) == 2 and cases.target_date.nunique() == 1
    assert data.calibration_rows(cases).forecast_count.sum() == 12
    cases["bin_brier"] = 0.
    with pytest.raises(ValueError, match="do not match"):
        data.calibration_rows(cases)


def test_calibration_survives_five_bin_events_and_rounding(tmp_path):
    """Three December 2023 Kalshi events listed five bins, and a sum of float masses can end a hair above 1."""
    folder = tmp_path / "processed"
    validation_fixture(folder)
    path = folder / "validation_scores.csv"
    scores = pd.read_csv(path)
    extra = scores[scores.target_date.eq("2025-12-01")].assign(target_date="2025-11-30")
    extra["bin_probs"], extra["bin_outcomes"] = "[0.2, 0.2, 0.2, 0.2, 0.2]", "[0.0, 0.0, 1.0, 0.0, 0.0]"
    extra["bin_brier"] = 0.16
    certain = scores[scores.target_date.eq("2025-12-01")].assign(target_date="2025-11-29")
    certain["bin_probs"], certain["bin_outcomes"] = json.dumps([0.0, 0.0, 1 + 7e-16, 0.0, 0.0, 0.0]), "[0.0, 0.0, 1.0, 0.0, 0.0, 0.0]"
    certain["bin_brier"] = 0.0
    pd.concat([scores, extra, certain]).to_csv(path, index=False)
    pd.DataFrame({"date":pd.date_range("2025-11-29", periods=5), "high_f":[42., 42., 42., 45., 42.]}).to_csv(
        folder / "observed_highs.csv", index=False)
    cases = data.verified_scores(folder)
    assert sorted(cases.target_date.dt.strftime("%m-%d").unique()) == ["11-29", "12-01"]
    assert data.calibration_rows(cases).forecast_count.sum() == 24


def test_dashboard_sections_with_empty_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    app = AppTest.from_file(APP, default_timeout=20).run()
    for section in app.radio[0].options:
        app.radio[0].set_value(section).run()
        assert not app.exception and not app.error and app.title[0].value == section


def test_dashboard_sections_with_data(snapshot, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # Use the real I/O reader to cross-check fixtures against the CLI observation table.
    from src.build_dataset import load_observed
    monkeypatch.setattr(data, "load_observed", load_observed)
    validation_fixture(tmp_path / "data/processed")
    monkeypatch.setattr(data, "load_snapshot", lambda *args: snapshot)
    (tmp_path / "strategy.local.json").write_text('{"market_weight":0.0}')
    app = AppTest.from_file(APP, default_timeout=20).run()
    assert app.radio[0].value == "Final Presentation"
    assert "Course Submission Tracker" not in app.radio[0].options
    # The sidebar's forecast controls also work on the default presentation page.
    app.button[0].click().run()
    app.radio[0].set_value("Daily Overview").run()
    assert not app.exception and not app.error
    assert {m.label: m.value for m in app.metric}["Predicted high"].endswith("°F")
    for section in ["Temperature Probabilities", "Kalshi Market Comparison", "Betting Recommendations", "Model Performance"]:
        app.radio[0].set_value(section).run()
        assert not app.exception and not app.error, (section, [e.value for e in app.error])
        assert len(app.dataframe) >= 1
        if section == "Betting Recommendations":  # betting phase closed: a live demonstration, never a draft
            assert any("Live demonstration" in e.value for e in app.info)
            assert [m for m in app.metric if m.label == "Suggested stake"] and not app.text_area
            assert not any(b.label == "Generate manual email draft" for b in app.button)
    app.radio[0].set_value("Bet Tracker").run()
    assert not app.exception and not app.error
    assert "Kalshi bet ledger" in [x.value for x in app.subheader]
    assert not app.checkbox
    assert not (tmp_path / "bets/bet_log.csv").exists()


def test_replay_uses_archive_decision_and_never_opens_official_draft(snapshot, monkeypatch, tmp_path):
    monkeypatch.setattr(db, "archived_snapshot", lambda *args: (snapshot.markets, snapshot.decision))
    monkeypatch.setattr(data, "load_hourly_obs", lambda: snapshot.readings)
    def unexpected(*args, **kwargs):
        pytest.fail("Historical replay issued a live request")
    monkeypatch.setattr(data.ds, "fetch_kalshi_markets", unexpected)
    monkeypatch.setattr(data.ds, "fetch_iem_asos", unexpected)
    monkeypatch.setattr(db, "basic_forecast_rows", unexpected)
    archive = data.load_snapshot(snapshot.target, "Historical replay", Strategy(market_weight=0))
    assert archive.decision == snapshot.decision and archive.analysis["bet"] is not None
    with pytest.raises(ValueError, match="live opportunity"):
        data.save_draft(archive, Strategy(), "", tmp_path)
    assert not (tmp_path / "last_proposal.json").exists()


def test_bet_ledger_view_is_separate_from_course_submission_tracker(snapshot, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(data, "load_snapshot", lambda *args: snapshot)
    app = AppTest.from_file(APP, default_timeout=20).run()
    app.radio[0].set_value("Bet Tracker").run()
    assert not app.exception and not app.error
    assert "Kalshi bet ledger" in [x.value for x in app.subheader]
    assert "Total actual cost" in [x.label for x in app.metric]
    from src import position_tracker as pt
    summary = pt.position_summary(pt.load_positions(Path(APP).parent / "bets" / "kalshi_positions.csv"))
    expected = "The final open position remains pending until verified settlement." if summary["open_positions"] else "Every position has settled."
    assert any(expected in x.value for x in app.caption)
    assert any("executed sample is frozen" in x.value for x in app.info)
    assert not any(b.label == "Save executed bet" for b in app.button)
    assert not (tmp_path / "bets/bet_log.csv").exists()
