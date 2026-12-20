# ORCA E2500 — Betting phase closeout

**Forecasting the Future · Adam Bhatti and Eric Wei · December 19, 2026 (ET)**

**Status: betting phase closed.** The team elected to stop adding positions on December 19. This is a freeze of the executed sample, not a claim that every position has settled. The December 19 contract remains open in the last verified position snapshot. Subsequent work is limited to reconciliation, settlement, analysis and presentation.

## Executed positions

Source of truth: [public position ledger](../bets/kalshi_positions.csv). Amounts below are actual USD, not virtual course submissions. The reference scale is 100× actual cashflows.

| Target date | Side | Temperature bracket | Cost | Settlement payout | Realized P&L | Status |
|---|---|---|---:|---:|---:|---|
| 2026-12-06 | NO | 53° or below | $0.10 | $0.00 | −$0.10 | settled |
| 2026-12-07 | NO | 66° to 67° | $0.35 | $0.00 | −$0.35 | settled |
| 2026-12-08 | NO | 49° to 50° | $0.10 | $0.00 | −$0.10 | settled |
| 2026-12-09 | NO | 52° to 53° | $1.00 | $1.86 | +$0.86 | settled |
| 2026-12-10 | NO | 51° to 52° | $0.36 | $0.73 | +$0.37 | settled |
| 2026-12-11 | NO | 49° to 50° | $0.36 | $0.00 | −$0.36 | settled |
| 2026-12-15 | NO | 64° to 65° | $0.59 | $0.00 | −$0.59 | settled |
| 2026-12-16 | NO | 57° to 58° | $0.57 | $0.00 | −$0.57 | settled |
| 2026-12-17 | NO | 45° to 46° | $1.99 | $2.52 | +$0.53 | settled |
| 2026-12-19 | NO | 40° to 41° | $0.65 | Pending | Pending | open |

## Reconciliation as of December 19

| Metric | Actual | 100× reference scale |
|---|---:|---:|
| Total executed cost | $6.07 | $607.00 |
| Settled cost | $5.42 | $542.00 |
| Settled payouts | $5.11 | $511.00 |
| Realized P&L | −$0.31 | −$31.00 |
| Open cost | $0.65 | $65.00 |
| Last recorded open market value | $0.62 | $62.00 |
| Unrealized P&L at last recorded mark | −$0.03 | −$3.00 |
| Marked total P&L (not final) | −$0.34 | −$34.00 |

- 10 executed positions; 9 settled (3 wins and 6 losses), 1 open. Settled win rate 33.3%; realized ROI -5.72% (realized P&L divided by settled cost).
- The open mark is from the recorded December 18 screenshot, not a December 19 live quote. Do not treat it as a final payout. Leave the last row open until settlement is verified.
- The reported costs and payouts use the displayed ledger amounts; exact fee breakdowns are not available for every entry.

## Decision record and deviations

The dashboard's standard decision rule uses `lamp_obs`, blended model/market probabilities and the configured probability, spread and edge filters. The [no-bet decision log](../bets/no_bet_decisions.csv) records December 12–15 and an initial no-bet decision for the December 17 target before a later qualifying recommendation. These are decision observations, not executed positions; timestamps and target-date mapping for each no-bet observation are not fully preserved. A no-bet observation can precede a later execution for the same target. Do not count these observations as additional trades or official submissions.

The December 15 target was a documented manual override of a NO BET decision (45.0% blended win probability, below the 50% threshold). The December 17 target used an execution-size override ($199 scaled versus $66 suggested). Actual reference stakes also differed from recommendations on December 8 ($10 versus $88), December 9 ($100 versus $81), December 11 ($36 versus $57) and December 16 ($57 versus $58; rounded settlement cost). The December 6 forecast snapshot is missing. Report all ten executed positions rather than selecting only favorable outcomes; distinguish rule-compliant decisions and overrides in analysis.

## Expected P&L and probability scoring

For the eight settled rows with a recorded selected-side probability q, the mean q is 60.4%, hit rate 37.5% and mean Brier 0.2375. December 6 has no saved q and is excluded from these probability-dependent measures. The actual-cash expected P&L is sum(q × payout_if_right − cost) = $1.0286 (+$102.86 on the reference scale), compared with −$0.21 realized (−$21 reference) for those eight rows. The hypothetical no-fee linear calculation sum(s × (q/p − 1)), with displayed average price p and reference stake s, gives +$108.20; it is not an actual-cash expectation or a course score. The difference reflects rounded quantities/prices and fees, particularly December 15 (two contracts at 28¢ plus 3¢ fees). The pending December 19 row contributes +$0.30128 expected actual P&L but no realized payout or Brier term until settlement.

## Official course record

The course submission tracker is a separate private record. All public ledger rows currently have `course_email_status=not_confirmed`. The ten executions do not establish that five eligible course emails were sent. The course staff permitted reporting all ten with five randomly scored, or supplying a team-selected five; the chosen official record and the treatment of the December 6 target (before the announced December 7 window and without a saved q) require confirmation. Verify timestamped entry evidence and virtual stakes separately; the actual reference cashflows are not the competition bankroll. Do not publish private submission emails, screenshots or contact details. Do not backdate or create fictional submissions.

## Research conclusion and remaining work

Historical testing in the README shows that `lamp_obs` improves weather-only forecasts relative to `empirical_gfs`, while market-implied probabilities remain the stronger benchmark. The realized sample is small, includes discretionary overrides and is not evidence of reliable profitability. Update this closeout and the presentation once the December 19 outcome is verified; keep the executed sample fixed. Historical evaluation and research-only replay remain available.
