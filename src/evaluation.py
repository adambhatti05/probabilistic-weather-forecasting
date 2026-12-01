"""Proper scoring rules and calibration summaries.

Binary-event scores (``brier_score``, ``calibration_table``) work on plain
probabilities. The ``*_pmf`` scores take a ``HighDistribution`` and the
observed integer high, and judge the whole predictive distribution.
"""
import numpy as np
import pandas as pd


def brier_score(probabilities, outcomes) -> float:
    p = np.asarray(probabilities, dtype=float)
    y = np.asarray(outcomes, dtype=float)
    if p.shape != y.shape:
        raise ValueError("Inputs must have matching shapes")
    if p.size == 0:
        raise ValueError("At least one forecast is required")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Probabilities must be finite and in [0,1]")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Outcomes must be binary (0 or 1)")
    return float(np.mean((p - y) ** 2))


def calibration_table(probabilities, outcomes, bins=5) -> pd.DataFrame:
    if bins < 1:
        raise ValueError("bins must be positive")
    frame = pd.DataFrame({"forecast_probability": probabilities, "outcome": outcomes})
    if frame.empty:
        raise ValueError("At least one forecast is required")
    if not frame["forecast_probability"].between(0, 1).all() or not frame["outcome"].isin([0, 1]).all():
        raise ValueError("Invalid probabilities or outcomes")
    frame["bin"] = pd.cut(frame["forecast_probability"], np.linspace(0, 1, bins + 1), include_lowest=True)
    return frame.groupby("bin", observed=False).agg(
        forecast_count=("outcome", "size"),
        mean_probability=("forecast_probability", "mean"),
        observed_frequency=("outcome", "mean"),
    ).reset_index()


# --------------------------------------------------------------------------- #
# Scores for a full predictive distribution over integer highs
# --------------------------------------------------------------------------- #
def log_score_pmf(distribution, observed_f: float, floor: float = 1e-6) -> float:
    """Negative log probability assigned to what happened (lower is better).

    Punishes overconfidence hard: putting ~0 on the outcome costs ~13.8.
    """
    return float(-np.log(max(distribution.prob_exact(int(round(observed_f))), floor)))


def ranked_probability_score(distribution, observed_f: float) -> float:
    """Discrete CRPS in degrees F (lower is better).

    Sum over integer thresholds of (forecast CDF - observed step)^2. Unlike the
    log score it gives credit for being close, and for a point forecast it
    reduces to absolute error, so it is comparable to MAE.
    """
    observed = int(round(observed_f))
    cdf = np.cumsum(distribution.probs)
    step = (distribution.temps >= observed).astype(float)
    inside = float(np.sum((cdf - step) ** 2))
    # Thresholds outside the pmf's support still count: there the forecast CDF
    # is exactly 0 (below) or 1 (above) while the observation says otherwise.
    outside = max(int(distribution.temps[0]) - observed, 0) + max(observed - 1 - int(distribution.temps[-1]), 0)
    return inside + outside


def bin_outcomes(bins: pd.DataFrame, observed_f: float) -> np.ndarray:
    """1 for the bin containing the observed high, 0 elsewhere."""
    return ((bins["low_f"] <= observed_f) & (observed_f <= bins["high_f"])).to_numpy(dtype=float)


def interval_coverage(distribution, observed_f: float, level: float = 0.8) -> bool:
    """Is the outcome inside the central ``level`` prediction interval?"""
    tail = (1 - level) / 2
    return bool(distribution.quantile(tail) <= observed_f <= distribution.quantile(1 - tail))
