"""Manual Kalshi position and forecast ledger for the ORCA E2500 project."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

POSITION_COLUMNS = [
    "position_id", "target_date", "market", "contract", "contract_ticker", "side",
    "contracts", "avg_entry_price", "cost", "scaled_actual_stake", "bankroll_scale",
    "payout_if_right", "last_traded_price", "market_value", "unrealized_pnl",
    "displayed_return", "status", "model_name", "model_yes_probability",
    "market_yes_probability", "blended_yes_probability", "blended_no_probability",
    "edge_percentage_points", "expected_value_per_dollar", "recommended_scaled_stake",
    "model_snapshot_at_et", "position_snapshot_at_et", "course_project_bet",
    "course_email_status", "source", "notes", "actual_payout", "realized_pnl",
]
NUMERIC_COLUMNS = [
    "contracts", "avg_entry_price", "cost", "scaled_actual_stake", "bankroll_scale",
    "payout_if_right", "last_traded_price", "market_value", "unrealized_pnl",
    "model_yes_probability", "market_yes_probability", "blended_yes_probability",
    "blended_no_probability", "edge_percentage_points", "expected_value_per_dollar",
    "recommended_scaled_stake", "actual_payout", "realized_pnl",
]


def load_positions(path: str | Path) -> pd.DataFrame:
    """Load the project ledger, retaining compatibility with older CSV schemas."""
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=POSITION_COLUMNS)
    frame = pd.read_csv(path, dtype={"target_date": str, "model_snapshot_at_et": str,
                                     "position_snapshot_at_et": str})
    for column in POSITION_COLUMNS:
        if column not in frame:
            frame[column] = pd.NA
    frame = frame[POSITION_COLUMNS]
    for column in NUMERIC_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def save_positions(frame: pd.DataFrame, path: str | Path) -> None:
    """Validate and atomically save the project ledger."""
    path = Path(path)
    out = frame.reindex(columns=POSITION_COLUMNS).copy()
    if out["position_id"].isna().any() or out["position_id"].astype(str).str.strip().eq("").any():
        raise ValueError("Every position needs a unique position_id.")
    if out["position_id"].duplicated().any():
        raise ValueError("Position IDs must be unique.")
    for column in NUMERIC_COLUMNS:
        out[column] = pd.to_numeric(out[column], errors="coerce")

    required_numeric = ["contracts", "avg_entry_price", "cost", "scaled_actual_stake",
                        "bankroll_scale", "payout_if_right"]
    if out[required_numeric].isna().any().any():
        raise ValueError("Execution and scaling fields must contain numeric values.")
    if (out["contracts"] <= 0).any() or (out["cost"] < 0).any() or (out["payout_if_right"] < 0).any():
        raise ValueError("Contracts must be positive; costs and payouts cannot be negative.")
    if (~out["side"].isin(["YES", "NO"])).any():
        raise ValueError("Side must be YES or NO.")

    status = out["status"].fillna("").astype(str).str.lower()
    if (~status.isin(["open", "settled"])).any():
        raise ValueError("Position status must be open or settled.")
    open_rows = status.eq("open")
    settled_rows = status.eq("settled")

    if out.loc[open_rows, ["market_value", "unrealized_pnl"]].isna().any().any():
        raise ValueError("Open positions need a market value and unrealized P&L.")
    if out.loc[settled_rows, "actual_payout"].isna().any():
        raise ValueError("Settled positions need an actual settlement payout.")
    if out.loc[settled_rows, "realized_pnl"].isna().any():
        out.loc[settled_rows, "realized_pnl"] = (
            out.loc[settled_rows, "actual_payout"] - out.loc[settled_rows, "cost"]
        )
    if out.loc[open_rows, ["actual_payout", "realized_pnl"]].notna().any().any():
        raise ValueError("Open positions cannot have a settled payout or realized P&L.")
    if (out.loc[settled_rows, "actual_payout"] < 0).any():
        raise ValueError("Actual settlement payouts cannot be negative.")

    # Settled contracts no longer have a live mark or unrealized P&L.
    out.loc[settled_rows, "market_value"] = 0.0
    out.loc[settled_rows, "unrealized_pnl"] = 0.0
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    out.to_csv(tmp, index=False)
    tmp.replace(path)


def add_position(record: dict, path: str | Path) -> pd.DataFrame:
    """Append a manually transcribed position and preserve prior entries."""
    current = load_positions(path)
    row = {column: record.get(column, "") for column in POSITION_COLUMNS}
    if not row["position_id"]:
        row["position_id"] = f"{row['target_date']}-{row['contract']}-{row['side']}".replace(" ", "-")
    updated = pd.concat([current, pd.DataFrame([row])], ignore_index=True)
    save_positions(updated, path)
    return load_positions(path)


def position_summary(frame: pd.DataFrame) -> dict:
    """Separate settled cashflows from the latest mark on positions still open."""
    empty = {
        "positions": 0, "open_positions": 0, "settled_positions": 0,
        "wins": 0, "losses": 0, "pushes": 0, "cost": 0.0,
        "settled_cost": 0.0, "scaled_actual_stake": 0.0,
        "payout_if_right": 0.0, "actual_payout": 0.0,
        "realized_pnl": 0.0, "market_value": 0.0,
        "unrealized_pnl": 0.0, "total_pnl": 0.0, "settled_roi": 0.0,
    }
    if frame.empty:
        return empty

    work = frame.copy()
    for column in ("actual_payout", "realized_pnl", "market_value", "cost",
                   "scaled_actual_stake", "payout_if_right"):
        if column not in work:
            work[column] = pd.NA
        work[column] = pd.to_numeric(work[column], errors="coerce")
    status = work["status"].fillna("").astype(str).str.lower()
    open_rows = status.eq("open")
    settled_rows = status.eq("settled") & work["actual_payout"].notna()
    settled = work.loc[settled_rows].copy()
    if not settled.empty:
        missing_realized = settled["realized_pnl"].isna()
        settled.loc[missing_realized, "realized_pnl"] = (
            settled.loc[missing_realized, "actual_payout"] - settled.loc[missing_realized, "cost"]
        )
    open_positions = work.loc[open_rows]
    realized_pnl = float(settled["realized_pnl"].sum()) if not settled.empty else 0.0
    open_market_value = float(open_positions["market_value"].fillna(0).sum())
    open_cost = float(open_positions["cost"].sum())
    unrealized_pnl = open_market_value - open_cost
    settled_cost = float(settled["cost"].sum()) if not settled.empty else 0.0
    wins = int((settled["realized_pnl"] > 0).sum()) if not settled.empty else 0
    losses = int((settled["realized_pnl"] < 0).sum()) if not settled.empty else 0
    pushes = int((settled["realized_pnl"] == 0).sum()) if not settled.empty else 0
    return {
        "positions": len(work),
        "open_positions": int(open_rows.sum()),
        "settled_positions": len(settled),
        "wins": wins,
        "losses": losses,
        "pushes": pushes,
        "cost": float(work["cost"].sum()),
        "settled_cost": settled_cost,
        "scaled_actual_stake": float(work["scaled_actual_stake"].sum()),
        "payout_if_right": float(open_positions["payout_if_right"].sum()),
        "actual_payout": float(settled["actual_payout"].sum()) if not settled.empty else 0.0,
        "realized_pnl": realized_pnl,
        "market_value": open_market_value,
        "unrealized_pnl": unrealized_pnl,
        "total_pnl": realized_pnl + unrealized_pnl,
        "settled_roi": realized_pnl / settled_cost if settled_cost else 0.0,
    }
