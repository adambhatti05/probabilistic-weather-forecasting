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
    "course_email_status", "source", "notes",
]
NUMERIC_COLUMNS = [
    "contracts", "avg_entry_price", "cost", "scaled_actual_stake", "bankroll_scale",
    "payout_if_right", "last_traded_price", "market_value", "unrealized_pnl",
    "model_yes_probability", "market_yes_probability", "blended_yes_probability",
    "blended_no_probability", "edge_percentage_points", "expected_value_per_dollar",
    "recommended_scaled_stake",
]


def load_positions(path: str | Path) -> pd.DataFrame:
    """Load the project ledger. Missing file means no positions recorded."""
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
                        "bankroll_scale", "payout_if_right", "last_traded_price",
                        "market_value", "unrealized_pnl"]
    if out[required_numeric].isna().any().any():
        raise ValueError("Execution and scaling fields must contain numeric values.")
    if (out["contracts"] <= 0).any() or (out["cost"] < 0).any() or (out["market_value"] < 0).any():
        raise ValueError("Contracts must be positive; cost and market value cannot be negative.")
    if (~out["side"].isin(["YES", "NO"])).any():
        raise ValueError("Side must be YES or NO.")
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
    """Aggregate actual account exposure and latest manually marked position values."""
    if frame.empty:
        return {"positions": 0, "cost": 0.0, "scaled_actual_stake": 0.0,
                "payout_if_right": 0.0, "market_value": 0.0, "unrealized_pnl": 0.0}
    return {
        "positions": len(frame),
        "cost": float(frame["cost"].sum()),
        "scaled_actual_stake": float(frame["scaled_actual_stake"].sum()),
        "payout_if_right": float(frame["payout_if_right"].sum()),
        "market_value": float(frame["market_value"].sum()),
        "unrealized_pnl": float(frame["market_value"].sum() - frame["cost"].sum()),
    }
