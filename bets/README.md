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
2. **December 7, 2026 — NO, 66°F to 67°F.** Actual cost $0.35; 0.61 contracts; average entry 56.74¢; payout if correct $0.61. The preserved `lamp_obs` dashboard snapshot showed model YES 31.4%, market YES 46.0%, blended NO 61.3%, executable NO price 55¢, +6.3 percentage-point edge, +$0.115 expected value per $1, and a $35 scaled suggested stake. This position remains open.
3. **December 8, 2026 — NO, 49°F to 50°F.** User-reported actual cost $0.10; $10.00 scaled stake. The dashboard snapshot at Dec. 7, 2026 14:05:43 EST showed model YES 19.2%, market YES 64.9%, blended NO 58.0%, executable NO quote 35¢, +23.0 percentage-point edge, +$0.657 expected value per $1, and an $88 scaled suggested stake. The 35¢ quote is used provisionally as the entry price; contract count and payout must be reconciled against the Kalshi fill receipt.

**Settlement update:** Bet 1 (December 6 — NO, 53°F or below) did not hit and is recorded as a settled loss: actual P&L -$0.10, or -$10.00 at the 100× reporting scale. Bet 2 and Bet 3 remain open. The Dec. 6 position screenshot's earlier mark is historical and is not a settled result.
