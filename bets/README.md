# Kalshi Bet Ledger

This is the project-wide record of executed Kalshi positions used for the Columbia ORCA E2500 forecasting project. These are project bets, not hypothetical recommendations. The executed sample was frozen on December 19, 2026. The [closeout](../docs/betting_closeout.md) and CSV are the current source of truth.

## Bankroll convention

The actual Kalshi account is tracked at its real dollar amounts. For project comparisons, the account is represented as a $1,000 reference bankroll using a **100× scale**:

- `cost` is the actual amount spent in the Kalshi account.
- `scaled_actual_stake` is `cost × 100`.
- `bankroll_scale` records the multiplier (100).
- Scaled values are a reporting convention, not additional money deposited or risked.

## Files

- `kalshi_positions.csv`: one row per executed position, including entry/mark data and any forecast context preserved at the time.
- `no_bet_decisions.csv`: one row per market date on which the dashboard returned a valid-market NO BET recommendation; these are decision records, not positions.
- Do not append new executions after closeout. Update only independently verified settlement or mark fields for existing rows, preserving entry and forecast values.

## Data conventions

- Prices are stored in dollars per contract (for example, `0.5674` means 56.74¢).
- Probabilities are stored as decimals (for example, `0.613` means 61.3%).
- `model_snapshot_at_et` is the forecast/recommendation snapshot time.
- `position_snapshot_at_et` is the time/date of the Kalshi position screenshot.
- Blank forecast fields mean the forecast snapshot was not preserved in the available source material. They are not zero and must not be reconstructed from later forecasts.
- `course_project_bet=TRUE` identifies positions included in the project dataset. `course_email_status` is tracked separately from whether the position exists in this ledger.

## No-bet decision log

This separate log records valid-market decisions where no side passed the strategy filters. **These are not executed positions and do not count as official course bet submissions.** Keep them separate from `kalshi_positions.csv`.

| Target date | Event | Model | Recommendation | Reason |
| --- | --- | --- | --- | --- |
| Dec 12 | KXHIGHNY-26DEC12 | lamp_obs | NO BET | Market open and forecast valid; no side passed strategy filters. |
| Dec 13 | KXHIGHNY-26DEC13 | lamp_obs | NO BET | Market open and forecast valid; no side passed strategy filters. |
| Dec 14 | KXHIGHNY-26DEC14 | lamp_obs | NO BET | Market open and forecast valid; no side passed strategy filters. |
| Dec 15 | KXHIGHNY-26DEC15 | lamp_obs | NO BET | 45% blended win probability below 50% minimum; subsequently executed as a manual override. |
| Dec 17 | KXHIGHNY-26DEC17 | lamp_obs | NO BET | Valid market and forecast; closest candidate 47.5% blended win probability below 50% minimum; later refresh qualified NO 45–46°F and position executed. |

The machine-readable record is `no_bet_decisions.csv`. Preserve this decision record; it does not count toward the executed-position or official-submission totals.

## Position history (closeout, December 19, 2026)

| Target date | Side / bracket | Actual cost | Scaled stake | Settlement payout | Actual P&L | Status |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Dec 6 | NO / 53°F or below | $0.10 | $10 | $0.00 | -$0.10 | Settled loss |
| Dec 7 | NO / 66–67°F | $0.35 | $35 | $0.00 | -$0.35 | Settled loss |
| Dec 8 | NO / 49–50°F | $0.10 | $10 | $0.00 | -$0.10 | Settled loss |
| Dec 9 | NO / 52–53°F | $1.00 | $100 | $1.86 | +$0.86 | Settled win |
| Dec 10 | NO / 51–52°F | $0.36 | $36 | $0.73 | +$0.37 | Settled win |
| Dec 11 | NO / 49–50°F | $0.36 | $36 | $0.00 | -$0.36 | Settled loss |
| Dec 15 | NO / 64–65°F | $0.59 | $59 | $0.00 | -$0.59 | Settled loss — manual override |
| Dec 16 | NO / 57–58°F | $0.57 | $57 | $0.00 | -$0.57 | Settled loss |
| Dec 17 | NO / 45–46°F | $1.99 | $199 | $2.52 | +$0.53 | Settled win — size override |
| Dec 19 | NO / 40–41°F | $0.65 | $65 | $0.00 | -$0.65 | Settled loss |

**All ten positions settled:** $6.07 actual cost ($607 reference), $5.11 payout ($511 reference), **−$0.96 realized P&L (−$96 reference)**, 3 wins and 7 losses, ROI −15.82%. The December 19 settlement (loss) was recorded on December 20 from Kalshi's public market record, not from an account history screenshot.

## Preserved decision snapshots

- **Dec 6:** Original forecast snapshot unavailable. Earlier screenshot showed 0.22 contracts and average entry 43.73¢.
- **Dec 7:** lamp_obs; model YES 31.4%, market YES 46.0%, blended NO 61.3%, executable NO quote $0.55, edge +6.3 pp, EV +$0.115 per dollar, suggested scaled stake $35. Earlier screenshot showed 0.61 contracts and average entry 56.74¢.
- **Dec 8:** lamp_obs; Dec 7 14:05:43 EST; model YES 19.2%, market YES 64.9%, blended NO 58.0%, executable NO quote $0.35, edge +23.0 pp, EV +$0.657 per dollar, suggested scaled stake $88. Executed cost $0.10, confirmed displayed payout $0.27 if correct.
- **Dec 9:** lamp_obs; Dec 8 13:28:09 EST; model YES 17.1%, market YES 47.5%, blended NO 67.7%, executable NO quote $0.52, edge +15.7 pp, EV +$0.302 per dollar, suggested scaled stake $81. All 8 safety checks passed at the decision snapshot. Executed cost $1.00, confirmed displayed payout $1.86 if correct ($186 scaled, $86 scaled net profit if correct).

- **Dec 15:** lamp_obs; Dec 14 23:23:13 EST; model NO 62.9%, market NO 27.0%, blended NO 45.0%, executable NO quote $0.28, edge +17.0 pp, EV +$0.605 per dollar before fees, quarter-Kelly arithmetic $59 scaled. Dashboard returned NO BET; all 6 safety checks passed. Manual override executed: 2 contracts at $0.28, $0.56 cost plus $0.03 fees, $0.59 all-in, maximum payout $2.00, potential net profit $1.41. Dec 16 history screenshot confirms settlement payout $0.00 and realized loss $0.59.

- **Dec 16:** lamp_obs; Dec 15 13:37:27 EST; model YES 23.2%, market YES 51.8%, blended NO 62.5%, executable NO quote $0.51, edge +11.5 pp, EV +$0.225 per dollar before fees, recommended scaled stake $58; all 8 safety checks passed. Dec 15 13:39 EST portfolio screenshot confirms $0.58 cost and $1.09 payout if right; Dec 16 detailed positions screenshot confirms 1.09 contracts, average price 52.75 cents, displayed cost $0.57, payout $1.09, last traded 10 cents, market value $0.11 and total return -$0.47 (-81%). The December 18 settlement screenshot superseded this provisional cost: final $0.57 cost, zero payout, −$0.57 P&L; fees not separately confirmed.

- **Dec 17:** Earlier Dec 16 12:35:02 EST snapshot returned NO BET; later 17:06:19 EST snapshot qualified NO 45–46°F with all 8 checks passed, model YES 11.1%, market YES 22.6%, blended NO 83.2%, NO quote $0.77, edge +6.2 pp, EV +$0.080 per dollar, recommended scaled stake $66. Executed size differed: 2.52 contracts, 79.1-cent average price, displayed cost $1.99 ($199 scaled), payout $2.52, last traded 78 cents, market value $1.97 and displayed return -$0.03 (-1%). The December 18 settlement screenshot confirms $1.99 cost and $2.52 payout, +$0.53 realized P&L; fees unconfirmed.

- **Dec 19:** lamp_obs; Dec 18 11:16:57 EST; model YES 30.5%, market YES 68.2%, blended NO 50.6%, NO quote 33¢, +17.6 pp edge and $65 recommended scaled stake. Actual displayed cost $0.65, potential payout $1.88; last recorded value $0.62. Settled loss: Kalshi's public market record shows result YES at 41°F, payout $0.00.

## Earlier screenshot reconciliation and limitations (historical marks only)

The following preserves the chronology of provisional marks. It is superseded by the closeout table for settled cashflows.

The later Dec 16 positions screenshot shows Dec 16 mark $0.16 and Dec 17 mark $1.97, totaling $2.13. Combined open cost on ledger $2.57 and mark-based unrealized P&L -$0.44; realized P&L -$0.27, combined -$0.71. Displayed individual returns -$0.41 and -$0.03 also sum to -$0.44; individual rounded cost/mark differences vary by a cent. Dec 17 execution cost is provisional pending fees.

The Dec 16 12:35 EST positions screenshot shows the remaining Dec 16 position valued at $0.11, with displayed return -$0.47 (-81%). At that snapshot, combined ledger P&L is -$0.74 (-$74 scaled), including -$0.27 realized and -$0.47 unrealized. The Dec 16 12:36 EST history screenshot separately shows $9.27 portfolio value ($9.17 cash and $0.10 positions), reflecting a slightly later mark, and confirms the Dec 15 loss. Exact fee and rounding reconciliation remains unavailable.

The Dec 15 13:39 EST portfolio screenshot shows $10.05 account value, $9.17 cash, and $0.88 combined open-position value against $1.17 open cost. Open unrealized P&L is therefore -$0.29; combined ledger realized and unrealized P&L is +$0.03 (+$3 scaled). Account equity is separately reported as displayed, not inferred from the ledger. The Dec 15 NO chance is 17% (buy quote 21%); Dec 16 NO chance is 51%. Individual marks of $0.34 and $0.54 are estimates allocated to reconcile the screenshot total, not confirmed cash-out values. At that earlier snapshot Dec 16 quantity and entry-price field were estimates, superseded by the Dec 16 detailed position screenshot.

At Dec 8 13:29 EST, the portfolio screenshot displays $0.99 total open-position value and NO chances of 9% (Dec 8) and 52% (Dec 9). The earlier 13:28 screenshot showed the Dec 8 position alone valued at $0.02. Individual marks at 13:29 are approximate ($0.02 and $0.97), consistent with the rounded total. These are not settlement outcomes.

For Dec 8 and Dec 9, exact execution quantities, average fill prices and fees are not available from the portfolio screenshots. To retain numeric compatibility with the tracker, contracts are approximated using the rounded displayed payout and the avg_entry_price field contains implied all-in cost divided by displayed payout, not a verified fill price. The last_traded_price field uses the displayed NO chance as a mark proxy. Original decision-time executable quotes remain documented separately in the notes and decision snapshots. Replace estimates when detailed fill receipts are available. The earlier open-position screenshots did not always show individual returns; the latest Dec 16 detailed snapshot includes the displayed return.

Course email confirmation and official eligibility remain separate from this ledger; do not count the ten executions as ten confirmed official course submissions.
