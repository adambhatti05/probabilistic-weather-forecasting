"""Numbers behind the dashboard's Final Presentation page.

The historical tables are copied from the final report (analysis frozen
through December 4, 2026; reproduce with ``python -m src.reproduce --offline
--experimental --end 2026-12-04``). The bet results are not copied: they are
computed from the public position ledger each time the page is drawn, so a
settlement recorded there shows up without touching this file.
"""
import numpy as np
import pandas as pd

FROZEN_THROUGH = "December 4, 2026"

# Table 4 of the report: rolling-origin forecasts at the 12-hour lead, 393 matched dates.
VALIDATION_12H = pd.DataFrame(
    [("Seasonal climatology", 6.940, 0.203, 86.5),
     ("Raw NBM, fixed 3°F", 2.611, 0.141, 87.8),
     ("Fitted normal + spread", 1.869, 0.127, 87.8),
     ("Empirical errors, NBM", 1.882, 0.123, 85.8),
     ("Empirical + GFS (empirical_gfs)", 1.705, 0.120, 89.1),
     ("Add LAMP", 1.464, 0.112, 89.3),
     ("Add LAMP + observations (lamp_obs)", 1.253, 0.100, 89.3)],
    columns=["Model", "MAE (°F)", "Bin Brier", "80% interval cover (%)"])

# Table 5 of the report: mean Brier per contract bin on tightly quoted six-contract events.
MARKET_BRIER = pd.DataFrame(
    [("Prior day 11:00", 196, 0.1231, 0.1177, 0.1106, 0.1112),
     ("Prior day 16:00", 190, 0.1229, 0.1203, 0.1117, 0.1126),
     ("Prior day 22:00", 185, 0.1206, 0.1157, 0.1090, 0.1092),
     ("Event day 04:00", 151, 0.1086, 0.1036, 0.0923, 0.0935),
     ("Event day 10:00", 203, 0.1068, 0.0939, 0.0850, 0.0848)],
    columns=["Decision (EST)", "Events", "empirical_gfs", "lamp_obs", "Kalshi market", "Blend"])

# Section 6 of the report: the saved team strategy replayed at 16:00 on the prior day.
BET_BACKTEST = {"events": 232, "bets": 133, "staked": 7713, "expected": 1361.72, "realized": 772.68, "roi": 0.100,
                "hit_rate": 0.647, "stated_win_prob": 0.686, "roi_interval": (-0.061, 0.223),
                "replays": 125, "median_bankroll": 1054.43, "p10_bankroll": 940.57, "p90_bankroll": 1164.82,
                "replays_below_start": 0.24}

# Official Central Park highs (NWS Daily Climate Report, read from the IEM archive).
OFFICIAL_HIGHS = {"2026-12-06": 53, "2026-12-07": 67, "2026-12-08": 49, "2026-12-09": 51, "2026-12-10": 50,
                  "2026-12-11": 50, "2026-12-15": 65, "2026-12-16": 57, "2026-12-17": 44, "2026-12-19": 41}
# Losing days whose high was recorded around midnight instead of in the afternoon.
MIDNIGHT_HIGHS = {"2026-12-06": "11:59 p.m.", "2026-12-15": "3:03 a.m.", "2026-12-16": "12:11 a.m."}

MORE_TIME = [
    ("A cash-out tool for open positions",
     "Compare selling now (current bid, liquidity, spread, fees) with the expected value of holding under updated "
     "probabilities. Back-test it on intraday quotes before trusting it: a displayed bid does not guarantee a fill."),
    ("An untouched test season",
     "Freeze the model and the strategy, archive live quotes as they happen, and run through another winter before "
     "changing anything. Our back-test period is the same one we used to choose features and settings."),
    ("Midnight highs",
     "On the rare days when the high falls at midnight instead of in the afternoon (about 7 to 9 of 394), the model "
     "runs 1 to 3°F too warm. Three of our losses were such days."),
    ("Better station readings",
     "Hourly reports can miss a short peak between readings. Use the higher-frequency observations to track the running high."),
    ("Missing guidance is not zero disagreement",
     "A missing LAMP or GFS value currently enters the fit as a zero difference. Tell the two cases apart."),
]


def bet_results(positions: pd.DataFrame) -> pd.DataFrame:
    """One row per ledger position, scored the way the course scores a bet.

    Stake ``s`` and P&L are on the ledger's reference scale, price ``p`` is
    the average fill and ``q`` is the blended probability of the side bought,
    as saved at decision time. Expected P&L is ``s * (q / p - 1)`` and the
    Brier term is ``(q - y)**2``; both are missing when ``q`` was not saved,
    and outcome columns are missing until the ledger marks a position settled.
    """
    f = positions.sort_values("target_date").reset_index(drop=True)
    settled = f["status"].eq("settled")
    yes_side = f["side"].eq("YES")
    q = f["blended_yes_probability"].where(yes_side, f["blended_no_probability"])
    q = q.fillna((1 - f["blended_no_probability"]).where(yes_side, 1 - f["blended_yes_probability"]))
    won = (f["actual_payout"] > 0).where(settled)
    out = pd.DataFrame({
        "target_date": f["target_date"], "side": f["side"], "contract": f["contract"], "ticker": f["contract_ticker"],
        "price": f["avg_entry_price"], "win_prob": q, "stake": f["scaled_actual_stake"],
        "expected_pnl": f["scaled_actual_stake"] * (q / f["avg_entry_price"] - 1),
        "official_high": f["target_date"].map(OFFICIAL_HIGHS),
        "status": f["status"], "won": won,
        "realized_pnl": (f["realized_pnl"] * f["bankroll_scale"]).where(settled),
        "brier_term": ((q - won.astype(float)) ** 2).where(settled),
    })
    return out


def bet_summary(results: pd.DataFrame, bankroll: float = 1000.0) -> dict:
    """Portfolio measures over the settled positions; probability measures over those with a saved ``q``."""
    settled = results[results["status"].eq("settled")]
    scored = settled[settled["win_prob"].notna()]
    stake = float(settled["stake"].sum())
    realized = float(settled["realized_pnl"].sum())

    def mean(series):
        return float(series.mean()) if len(series) else np.nan

    return {"positions": len(results), "settled": len(settled), "open": len(results) - len(settled),
            "wins": int(settled["won"].sum()), "losses": int((~settled["won"].astype(bool)).sum()),
            "stake": stake, "open_stake": float(results["stake"].sum()) - stake,
            "realized": realized, "roi": realized / stake if stake else np.nan, "bankroll": bankroll + realized,
            "scored": len(scored), "expected": float(scored["expected_pnl"].sum()),
            "realized_scored": float(scored["realized_pnl"].sum()),
            "mean_win_prob": mean(scored["win_prob"]), "hit_rate_scored": mean(scored["won"].astype(float)),
            "brier": mean(scored["brier_term"])}
