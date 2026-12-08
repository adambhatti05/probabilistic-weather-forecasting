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

## Position history (updated December 8, 2026)

| Target date | Side / bracket | Actual cost | Scaled stake | Status | Displayed payout if right |
| --- | --- | ---: | ---: | --- | ---: |
| Dec 6 | NO / 53°F or below | $0.10 | $10 | Settled loss | $0.22 (historical) |
| Dec 7 | NO / 66–67°F | $0.35 | $35 | Settled loss | $0.61 (historical) |
| Dec 8 | NO / 49–50°F | $0.10 | $10 | Open | $0.27 |
| Dec 9 | NO / 52–53°F | $1.00 | $100 | Open | $1.86 |

The Dec 8 closed-position screenshot shows $0.00 payouts for both Dec 6 and Dec 7. Total realized loss: $0.45 actual / $45 scaled. Total historical cost: $1.55 actual / $155 scaled; open-position cost: $1.10 actual / $110 scaled. Two settled losses and two open positions.

## Preserved decision snapshots

- **Dec 6:** Original forecast snapshot unavailable. Earlier screenshot showed 0.22 contracts and average entry 43.73¢.
- **Dec 7:** lamp_obs; model YES 31.4%, market YES 46.0%, blended NO 61.3%, executable NO quote $0.55, edge +6.3 pp, EV +$0.115 per dollar, suggested scaled stake $35. Earlier screenshot showed 0.61 contracts and average entry 56.74¢.
- **Dec 8:** lamp_obs; Dec 7 14:05:43 EST; model YES 19.2%, market YES 64.9%, blended NO 58.0%, executable NO quote $0.35, edge +23.0 pp, EV +$0.657 per dollar, suggested scaled stake $88. Executed cost $0.10, confirmed displayed payout $0.27 if correct.
- **Dec 9:** lamp_obs; Dec 8 13:28:09 EST; model YES 17.1%, market YES 47.5%, blended NO 67.7%, executable NO quote $0.52, edge +15.7 pp, EV +$0.302 per dollar, suggested scaled stake $81. All 8 safety checks passed at the decision snapshot. Executed cost $1.00, confirmed displayed payout $1.86 if correct ($186 scaled, $86 scaled net profit if correct).

## Screenshot reconciliation and limitations

At Dec 8 13:29 EST, the portfolio screenshot displays $0.99 total open-position value and NO chances of 9% (Dec 8) and 52% (Dec 9). The earlier 13:28 screenshot showed the Dec 8 position alone valued at $0.02. Individual marks at 13:29 are approximate ($0.02 and $0.97), consistent with the rounded total. These are not settlement outcomes.

For Dec 8 and Dec 9, exact execution quantities, average fill prices and fees are not available from the portfolio screenshots. To retain numeric compatibility with the tracker, contracts are approximated using the rounded displayed payout and the avg_entry_price field contains implied all-in cost divided by displayed payout, not a verified fill price. The last_traded_price field uses the displayed NO chance as a mark proxy. Original decision-time executable quotes remain documented separately in the notes and decision snapshots. Replace estimates when detailed fill receipts are available. The displayed return fields are blank for the open positions because no individual return percentages were shown.

Course email confirmation and official eligibility remain separate from this ledger; do not count the four positions as four confirmed official course submissions.
