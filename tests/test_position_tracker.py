"""Tests for the separate manual Kalshi position ledger."""
from pathlib import Path

import pandas as pd
import pytest

from src import position_tracker as pt


def record(position_id="p1"):
    return {
        "position_id": position_id, "target_date": "2026-12-06",
        "market": "Highest temperature in New York City today?",
        "contract": "53° or below", "side": "NO", "contracts": .22,
        "avg_entry_price": .4373, "cost": .10, "scaled_actual_stake": 10, "bankroll_scale": 100, "payout_if_right": .22,
        "last_traded_price": .41, "market_value": .09, "unrealized_pnl": -.01,
        "displayed_return": "-6%", "status": "open", "position_snapshot_at_et": "2026-12-06",
        "source": "Kalshi positions screenshot", "notes": "",
    }


def test_add_and_reload_position(tmp_path):
    path = tmp_path / "positions" / "kalshi_positions.csv"
    saved = pt.add_position(record(), path)
    assert len(saved) == 1
    assert saved.iloc[0].contracts == pytest.approx(.22)
    assert saved.iloc[0].avg_entry_price == pytest.approx(.4373)
    assert pt.position_summary(saved)["cost"] == pytest.approx(.10)


def test_reject_duplicate_and_bad_position(tmp_path):
    path = tmp_path / "positions.csv"
    pt.add_position(record(), path)
    with pytest.raises(ValueError, match="unique"):
        pt.add_position(record(), path)
    bad = record("p2")
    bad["side"] = "MAYBE"
    with pytest.raises(ValueError, match="Side"):
        pt.save_positions(pd.DataFrame([bad]), path)


def test_summary_two_screenshot_positions():
    frame = pd.DataFrame([record(), {**record("p2"), "cost": .35, "payout_if_right": .61,
        "market_value": .34, "unrealized_pnl": -.01, "scaled_actual_stake": 35}])
    summary = pt.position_summary(frame)
    assert summary["cost"] == pytest.approx(.45)
    assert summary["scaled_actual_stake"] == pytest.approx(45)
    assert summary["payout_if_right"] == pytest.approx(.83)
    assert summary["market_value"] == pytest.approx(.43)
    assert summary["unrealized_pnl"] == pytest.approx(-.02)


def test_settled_positions_separate_realized_from_open_marks(tmp_path):
    settled = {**record("settled"), "status": "settled", "actual_payout": .73,
               "realized_pnl": .37, "market_value": 0, "unrealized_pnl": 0,
               "last_traded_price": None, "displayed_return": "+105%"}
    open_row = {**record("open"), "position_id": "open", "cost": .36,
                "market_value": .34, "unrealized_pnl": -.02,
                "actual_payout": None, "realized_pnl": None}
    path = tmp_path / "positions.csv"
    saved = pt.save_positions(pd.DataFrame([settled, open_row]), path)
    loaded = pt.load_positions(path)
    summary = pt.position_summary(loaded)
    assert summary["settled_positions"] == 1
    assert summary["open_positions"] == 1
    assert summary["actual_payout"] == pytest.approx(.73)
    assert summary["realized_pnl"] == pytest.approx(.37)
    assert summary["market_value"] == pytest.approx(.34)
    assert summary["unrealized_pnl"] == pytest.approx(-.02)
    assert summary["total_pnl"] == pytest.approx(.35)


def test_repository_ledger_contains_all_six_reconciled_positions():
    path = Path(__file__).resolve().parents[1] / "bets" / "kalshi_positions.csv"
    frame = pt.load_positions(path)
    assert len(frame) == 6
    summary = pt.position_summary(frame)
    assert summary["cost"] == pytest.approx(2.27)
    assert summary["scaled_actual_stake"] == pytest.approx(227)
    assert summary["settled_positions"] == 5
    assert summary["open_positions"] == 1
    assert summary["wins"] == 2
    assert summary["losses"] == 3
    assert summary["actual_payout"] == pytest.approx(2.59)
    assert summary["realized_pnl"] == pytest.approx(.68)
    assert summary["market_value"] == pytest.approx(.34)
    assert summary["unrealized_pnl"] == pytest.approx(-.02)
    assert summary["total_pnl"] == pytest.approx(.66)
    dec6 = frame.loc[frame["target_date"] == "2026-12-06"].iloc[0]
    assert dec6["contract_ticker"] == "KXHIGHNY-26DEC06-T54"
    dec10 = frame.loc[frame["target_date"] == "2026-12-10"].iloc[0]
    assert dec10["status"] == "settled"
    assert dec10["actual_payout"] == pytest.approx(.73)
    assert dec10["realized_pnl"] == pytest.approx(.37)
    second = frame.loc[frame["target_date"] == "2026-12-07"].iloc[0]
    assert second["model_name"] == "lamp_obs"
    assert second["blended_no_probability"] == pytest.approx(.613)
