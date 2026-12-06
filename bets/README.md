# Kalshi Bet Ledger

This is the project-wide record of executed Kalshi positions used for the Columbia ORCA E2500 forecasting project. These are project bets, not hypothetical recommendations.

## Bankroll convention

The actual Kalshi account is tracked at its real dollar amounts. For project comparisons, the account is represented as a $1,000 reference bankroll using a **100× scale**:

- `cost` is the actual amount spent in the Kalshi account.
- `scaled_actual_stake` is `cost × 100`.
- `bankroll_scale` records the multiplier (100).
- Scaled values are a reporting convention, not additional money deposited or risked.

## Files

- `kalshi_positions.csv`: one row per executed position, including entry/mark data and any forecast context preserved at the time.
- Future entries should be appended, not overwritten. Update the current market mark and settlement fields as the position evolves, preserving historical entry and forecast values.

## Data conventions

- Prices are stored in dollars per contract (for example, `0.5674` means 56.74¢).
- Probabilities are stored as decimals (for example, `0.613` means 61.3%).
- `model_snapshot_at_et` is the forecast/recommendation snapshot time.
- `position_snapshot_at_et` is the time/date of the Kalshi position screenshot.
- Blank forecast fields mean the forecast snapshot was not preserved in the available source material. They are not zero and must not be reconstructed from later forecasts.
- `course_project_bet=TRUE` identifies positions included in the project dataset. `course_email_status` is tracked separately from whether the position exists in this ledger.

## Initial entries

1. **December 6, 2026 — NO, 53°F or below.** Actual cost $0.10; 0.22 contracts; average entry 43.73¢; payout if correct $0.22. The model snapshot is unavailable in the retained record.
2. **December 7, 2026 — NO, 66°F to 67°F.** Actual cost $0.35; 0.61 contracts; average entry 56.74¢; payout if correct $0.61. The preserved `lamp_obs` dashboard snapshot showed model YES 31.4%, market YES 46.0%, blended NO 61.3%, executable NO price 55¢, +6.3 percentage-point edge, +$0.115 expected value per $1, and a $35 scaled suggested stake.

The position screenshot showed a combined actual cost of $0.45, market value of $0.43, and unrealized mark-to-market P&L of -$0.02 at that snapshot. These are open-position marks, not settled results.
