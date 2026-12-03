"""Rolling-origin validation of the probability models on past days.

For every past target day and lead time the script re-fits each model using
only forecast/observation pairs that were already verified when the forecast
was issued, predicts the distribution of the daily high, and scores it against
the NWS CLI value. No future data ever enters a fit.

Run with::

    python -m src.validate_model                       # cold-season days since Nov 2023
    python -m src.validate_model --months all --start 2024-01-01

Models compared
---------------
climatology   smoothed day-of-year distribution, no forecast (skill floor)
naive_sd3     raw NBM daytime max, Normal, sigma fixed at 3 F (the old placeholder)
normal_const  fitted bias + one fitted sigma, Normal
normal        fitted bias + sigma that grows with NBM ensemble spread, Normal
student_t     same, Student-t errors
empirical     same, kernel-smoothed empirical error distribution
empirical_gfs empirical + GFS MOS as a second opinion on the mean
lamp          empirical_gfs + LAMP as another second opinion
lamp_obs      lamp + what the thermometer has said so far: how the forecast
              moved since the previous run, how warm or cold the air is
              running against the forecast, the error on the latest known
              daily high, and (on the target day) the high measured so far.
              Enable this comparison with --experimental.

Scores (all "lower is better" except coverage and hit rate)
-----------------------------------------------------------
mae            absolute error of the distribution mean, deg F
rps            ranked probability score (discrete CRPS), deg F
log_score      -log P(observed integer)
bin_brier      Brier score averaged over the six contract bins of that day
cover80        share of days inside the central 80% interval (target 0.80)
top_bin_hit    how often the most likely bin is the one that happened
"""
from __future__ import annotations

import argparse
import json
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pandas as pd

from src import evaluation as ev
from src.build_dataset import load_observed, load_pairs
from src.climatology import climatology_distribution
from src.config import BASELINE_FORECAST_STD_F, PROCESSED_DATA_DIR, STANDARD_UTC_OFFSET_HOURS
from src.error_model import ForecastErrorModel, select_training
from src.probability_model import HighDistribution, bin_probabilities, bins_partition_integers, default_bins

GUIDANCE_COVARIATES = ("opinion_lav_f",)
OBSERVED_COVARIATES = ("trend_f", "nowcast_error_f", "recent_high_error_f", "warming_f")
FITTED_SPECS = {
    "normal_const": {"family": "normal", "use_spread": False},
    "normal": {"family": "normal", "use_spread": True},
    "student_t": {"family": "student_t", "use_spread": True},
    "empirical": {"family": "empirical", "use_spread": True},
    "empirical_gfs": {"family": "empirical", "use_spread": True, "use_second_opinion": True},
    # + LAMP as a further second opinion
    "lamp": {"family": "empirical", "use_spread": True, "use_second_opinion": True, "covariates": GUIDANCE_COVARIATES},
    # + how the forecast moved and how it compares with the thermometer so far
    "lamp_obs": {"family": "empirical", "use_spread": True, "use_second_opinion": True,
                 "covariates": GUIDANCE_COVARIATES + OBSERVED_COVARIATES, "ridge": 0.3, "use_observed_floor": True},
}
BEST_MODEL = "lamp_obs"  # expanded research specification
DEFAULT_LEADS = (36, 30, 24, 18, 12)
COLD_SEASON = (11, 12, 1, 2)


def issue_date(runtime_utc: pd.Series | pd.Timestamp):
    """Local (standard-time) calendar date on which a run was issued."""
    shifted = runtime_utc + pd.Timedelta(hours=STANDARD_UTC_OFFSET_HOURS)
    return shifted.dt.normalize() if isinstance(shifted, pd.Series) else shifted.normalize()


def bins_for_day(target_date, center_f: float, markets: pd.DataFrame | None) -> tuple[pd.DataFrame, str]:
    """Real Kalshi strikes when we have them, otherwise a Kalshi-style layout."""
    if markets is not None and len(markets):
        day = markets[markets["target_date"] == target_date]
        if bins_partition_integers(day):  # a few archived events are incomplete
            return day[["low_f", "high_f", "label"]].sort_values("low_f").reset_index(drop=True), "kalshi"
    return default_bins(center_f), "synthetic"


def score_distribution(dist: HighDistribution, observed_f: float, bins: pd.DataFrame) -> dict:
    probs = bin_probabilities(dist, bins)["model_prob"].to_numpy()
    outcome = ev.bin_outcomes(bins.sort_values("low_f"), observed_f)
    return {
        "mean_f": dist.mean,
        "std_f": dist.std,
        "abs_error": abs(dist.mean - observed_f),
        "rps": ev.ranked_probability_score(dist, observed_f),
        "log_score": ev.log_score_pmf(dist, observed_f),
        "bin_brier": float(np.mean((probs - outcome) ** 2)),
        "cover80": ev.interval_coverage(dist, observed_f, 0.8),
        "top_bin_hit": bool(outcome[int(np.argmax(probs))] == 1),
        "p_outcome_bin": float(probs[outcome == 1].sum()),
        "bin_probs": probs,
        "bin_outcomes": outcome,
    }


def rolling_validation(pairs: pd.DataFrame, observed: pd.DataFrame, start, end=None, leads=DEFAULT_LEADS,
                       months=COLD_SEASON, model: str = "NBS", markets: pd.DataFrame | None = None,
                       season_window_days: int = 45, lookback_years: float = 5.0, min_train: int = 60,
                       specs: dict | None = None, verbose: bool = False) -> pd.DataFrame:
    """One row per (target day, lead, model name) with every score."""
    specs = FITTED_SPECS if specs is None else specs
    pool = pairs[pairs["model"] == model]
    verified = pool[pool["observed_f"].notna()]
    start = pd.Timestamp(start)
    end = pd.Timestamp(end) if end is not None else verified["target_date"].max()
    rows, climatology_cache = [], {}
    for lead in leads:
        cases = verified[((verified["lead_hours"] - lead).abs() <= 1) & verified["target_date"].between(start, end)
                         & verified["forecast_f"].notna()]
        if months is not None:
            cases = cases[cases["target_date"].dt.month.isin(months)]
        cases = cases.drop_duplicates("target_date", keep="last")
        for record in cases.to_dict("records"):
            case = SimpleNamespace(**record)
            as_of = issue_date(case.runtime_utc)
            train = select_training(verified, as_of, case.target_date, lead, season_window_days, lookback_years,
                                    known_at_utc=case.runtime_utc)
            if len(train) < min_train:
                continue
            raw_forecast = case.fcst_max_f if np.isfinite(case.fcst_max_f) else case.forecast_f
            bins, bin_source = bins_for_day(case.target_date, raw_forecast, markets)
            if as_of not in climatology_cache:
                climatology_cache[as_of] = climatology_distribution(observed, as_of)
            dists = {
                "climatology": climatology_cache[as_of],
                "naive_sd3": HighDistribution.from_normal(raw_forecast, BASELINE_FORECAST_STD_F),
            }
            for name, spec in specs.items():
                dists[name] = ForecastErrorModel(**spec).fit_frame(train).predict_row(record)
            for name, dist in dists.items():
                rows.append({"target_date": case.target_date, "lead_hours": lead, "model_name": name,
                             "observed_f": case.observed_f, "forecast_f": case.forecast_f, "spread_f": case.spread_f,
                             "n_train": len(train), "bin_source": bin_source,
                             **score_distribution(dist, case.observed_f, bins)})
        if verbose:
            print(f"  lead {lead:>2}h: {len(cases)} days scored")
    return pd.DataFrame(rows)


def summarise(scores: pd.DataFrame, by=("lead_hours", "model_name")) -> pd.DataFrame:
    table = scores.groupby(list(by)).agg(
        days=("observed_f", "size"), mae=("abs_error", "mean"), rps=("rps", "mean"),
        log_score=("log_score", "mean"), bin_brier=("bin_brier", "mean"),
        cover80=("cover80", "mean"), top_bin_hit=("top_bin_hit", "mean"), mean_std=("std_f", "mean"),
    )
    return table.sort_values(["lead_hours", "rps"], ascending=[False, True]) if "lead_hours" in by else table.sort_values("rps")


def pooled_calibration(scores: pd.DataFrame, model_name: str, bins: int = 10) -> pd.DataFrame:
    """Reliability table over every (day, contract bin) probability of one model."""
    subset = scores[scores["model_name"] == model_name]
    probs = np.concatenate(subset["bin_probs"].to_list())
    outcomes = np.concatenate(subset["bin_outcomes"].to_list())
    return ev.calibration_table(np.clip(probs, 0, 1), outcomes, bins=bins)


def plot_calibration(scores: pd.DataFrame, model_names, path, bins: int = 10) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot([0, 1], [0, 1], color="0.6", linestyle="--", linewidth=1, label="perfect")
    for name in model_names:
        table = pooled_calibration(scores, name, bins).dropna()
        ax.plot(table["mean_probability"], table["observed_frequency"], marker="o", label=name)
    ax.set(xlabel="Forecast probability of a contract bin", ylabel="Observed frequency",
           title="Reliability of bin probabilities", xlim=(0, 1), ylim=(0, 1))
    ax.legend()
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--experimental", action="store_true", help="include expanded guidance models")
    parser.add_argument("--start", default="2023-11-01", help="first target day to score")
    parser.add_argument("--end", default=None)
    parser.add_argument("--months", default="cold", help="'cold' (Nov-Feb), 'all', or e.g. '12,1'")
    parser.add_argument("--leads", default=",".join(map(str, DEFAULT_LEADS)))
    parser.add_argument("--season-window-days", type=int, default=45)
    parser.add_argument("--lookback-years", type=float, default=5.0)
    args = parser.parse_args(argv)

    months = COLD_SEASON if args.months == "cold" else None if args.months == "all" else tuple(int(m) for m in args.months.split(","))
    processed = Path(PROCESSED_DATA_DIR)
    pairs, observed = load_pairs(), load_observed()
    # Prefer the full market history (src.kalshi_history) so every day is scored on its real Kalshi strikes.
    history_path, live_path = processed / "kalshi_markets_history.csv", processed / "kalshi_markets.csv"
    markets_path = history_path if history_path.exists() else live_path
    markets = pd.read_csv(markets_path, parse_dates=["target_date"]) if markets_path.exists() else None

    model_name = BEST_MODEL if args.experimental else "empirical_gfs"
    specs = FITTED_SPECS if args.experimental else {model_name: FITTED_SPECS[model_name]}
    scores = rolling_validation(pairs, observed, args.start, args.end, tuple(int(x) for x in args.leads.split(",")),
                                months, specs=specs, markets=markets, season_window_days=args.season_window_days,
                                lookback_years=args.lookback_years, verbose=True)
    if scores.empty:
        raise SystemExit("No days could be scored; run `python -m src.build_dataset` first.")
    summary = summarise(scores)
    pd.set_option("display.width", 200)
    print(f"\nScored {scores['target_date'].nunique()} days from {scores['target_date'].min():%Y-%m-%d} "
          f"to {scores['target_date'].max():%Y-%m-%d}\n")
    print(summary.round(3).to_string())
    print(f"\nReliability of the selected model, {model_name} (all leads and contract bins pooled):")
    print(pooled_calibration(scores, model_name).round(3).to_string(index=False))

    # Retain the six forecast/outcome pairs so the dashboard can plot calibration
    # on exactly the same verified cases as its selected score table.
    export = scores.copy()
    for column in ("bin_probs", "bin_outcomes"):
        export[column] = export[column].map(lambda values: json.dumps(values.tolist()))
    export.to_csv(processed / "validation_scores.csv", index=False)
    summary.to_csv(processed / "validation_summary.csv")
    plot_calibration(scores, list(dict.fromkeys(["naive_sd3", "empirical_gfs", model_name])), processed / "validation_calibration.png")
    print(f"\nSaved validation_scores.csv, validation_summary.csv and validation_calibration.png in {processed}/")


if __name__ == "__main__":
    main()
