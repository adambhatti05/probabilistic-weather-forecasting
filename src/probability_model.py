"""Probability calculations for integer daily high temperatures.

Two layers live here:

1. The original closed-form Normal helpers (``probability_between`` etc.).
2. ``HighDistribution``: a discrete probability mass function over integer
   highs. Every model in this project (fitted forecast-error model,
   climatology, naive Normal) returns one, so contract-bin probabilities,
   scoring and plotting all share a single code path.

The settlement value is an integer number of degrees F, so an integer ``t``
owns the continuous interval ``[t - 0.5, t + 0.5)``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm


def _validate(mean_f: float, std_f: float) -> None:
    if not math.isfinite(mean_f):
        raise ValueError("mean_f must be finite")
    if not math.isfinite(std_f) or std_f <= 0:
        raise ValueError("std_f must be finite and positive")


def probability_exact_high(mean_f: float, std_f: float, temperature_f: int) -> float:
    """Probability rounded integer high equals temperature_f (half-degree bins)."""
    _validate(mean_f, std_f)
    return float(norm.cdf(temperature_f + 0.5, loc=mean_f, scale=std_f) - norm.cdf(temperature_f - 0.5, loc=mean_f, scale=std_f))


def probability_at_least(mean_f: float, std_f: float, threshold_f: int) -> float:
    """Probability rounded integer high is at least threshold_f."""
    _validate(mean_f, std_f)
    return float(1 - norm.cdf(threshold_f - 0.5, loc=mean_f, scale=std_f))


def probability_between(mean_f: float, std_f: float, lower_f: int, upper_f: int) -> float:
    """Probability rounded integer high is in the inclusive interval [lower_f, upper_f]."""
    _validate(mean_f, std_f)
    if lower_f > upper_f:
        raise ValueError("lower_f must be <= upper_f")
    return float(norm.cdf(upper_f + 0.5, loc=mean_f, scale=std_f) - norm.cdf(lower_f - 0.5, loc=mean_f, scale=std_f))


def temperature_probability_table(mean_f: float, std_f: float, minimum_f: int, maximum_f: int) -> pd.DataFrame:
    """Return probability mass for each integer high in an inclusive range."""
    _validate(mean_f, std_f)
    if minimum_f > maximum_f:
        raise ValueError("minimum_f must be <= maximum_f")
    temps = list(range(minimum_f, maximum_f + 1))
    return pd.DataFrame({"temperature_f": temps, "probability": [probability_exact_high(mean_f, std_f, t) for t in temps]})


# --------------------------------------------------------------------------- #
# Discrete predictive distribution
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class HighDistribution:
    """Probability mass function over consecutive integer highs (deg F)."""

    temps: np.ndarray  # consecutive integers, ascending
    probs: np.ndarray  # same length, non-negative, sums to 1

    def __post_init__(self):
        temps = np.asarray(self.temps, dtype=int)
        probs = np.asarray(self.probs, dtype=float)
        if temps.ndim != 1 or temps.shape != probs.shape or temps.size == 0:
            raise ValueError("temps and probs must be non-empty 1-D arrays of equal length")
        if temps.size > 1 and not (np.diff(temps) == 1).all():
            raise ValueError("temps must be consecutive ascending integers")
        if not np.isfinite(probs).all() or (probs < 0).any() or probs.sum() <= 0:
            raise ValueError("probs must be finite, non-negative and not all zero")
        object.__setattr__(self, "temps", temps)
        object.__setattr__(self, "probs", probs / probs.sum())

    # -- constructors ------------------------------------------------------- #
    @classmethod
    def from_normal(cls, mean_f: float, std_f: float, tail_sigmas: float = 8.0) -> "HighDistribution":
        _validate(mean_f, std_f)
        low = int(math.floor(mean_f - tail_sigmas * std_f)) - 1
        high = int(math.ceil(mean_f + tail_sigmas * std_f)) + 1
        temps = np.arange(low, high + 1)
        edges = np.arange(low - 0.5, high + 1.0, 1.0)
        return cls(temps, np.diff(norm.cdf(edges, loc=mean_f, scale=std_f)))

    @classmethod
    def from_samples(cls, highs, smoothing_f: float = 0.0, pad: int = 12) -> "HighDistribution":
        """Empirical pmf of observed integer highs, optionally Gaussian-smoothed."""
        values = np.floor(np.asarray(highs, dtype=float) + 0.5).astype(int)
        if values.size == 0:
            raise ValueError("At least one sample is required")
        temps = np.arange(values.min() - pad, values.max() + pad + 1)
        counts = np.bincount(values - temps[0], minlength=temps.size).astype(float)
        return cls(temps, smooth_pmf(counts, smoothing_f))

    # -- queries ------------------------------------------------------------ #
    def prob_between(self, low_f: float = -np.inf, high_f: float = np.inf) -> float:
        """P(low_f <= high <= high_f), inclusive on both ends."""
        mask = (self.temps >= low_f) & (self.temps <= high_f)
        return float(self.probs[mask].sum())

    def prob_exact(self, temperature_f: int) -> float:
        return self.prob_between(temperature_f, temperature_f)

    @property
    def mean(self) -> float:
        return float(np.dot(self.temps, self.probs))

    @property
    def std(self) -> float:
        return float(np.sqrt(np.dot((self.temps - self.mean) ** 2, self.probs)))

    def quantile(self, q: float) -> int:
        if not 0 <= q <= 1:
            raise ValueError("q must be in [0, 1]")
        # Smallest temperature whose cumulative probability reaches q; q = 0
        # gives the lowest temperature that has any probability at all.
        reached = np.cumsum(self.probs) >= max(q, 1e-12) - 1e-13
        return int(self.temps[int(np.argmax(reached))] if reached.any() else self.temps[-1])

    def shifted(self, degrees: int) -> "HighDistribution":
        return HighDistribution(self.temps + int(degrees), self.probs)

    def truncated_below(self, floor_f: float) -> "HighDistribution":
        """Condition on high >= floor_f (e.g. the max already observed today)."""
        mask = self.temps >= floor_f
        if self.probs[mask].sum() <= 0:
            raise ValueError("No probability mass at or above floor_f")
        return HighDistribution(self.temps[mask], self.probs[mask])

    def floored_at(self, floor_f) -> "HighDistribution":
        """Condition on a measured floor. Missing observations add no constraint."""
        if floor_f is None or pd.isna(floor_f):
            return self
        if not np.isfinite(float(floor_f)):
            raise ValueError("Observed floor must be finite")
        return self.truncated_below(float(floor_f))

    def to_frame(self, min_prob: float = 0.0) -> pd.DataFrame:
        frame = pd.DataFrame({"temperature_f": self.temps, "probability": self.probs})
        return frame[frame["probability"] >= min_prob].reset_index(drop=True)


def smooth_pmf(counts, bandwidth: float) -> np.ndarray:
    """Convolve integer-bin counts with a discretised Gaussian kernel."""
    counts = np.asarray(counts, dtype=float)
    if bandwidth <= 0:
        return counts
    radius = max(1, int(math.ceil(4 * bandwidth)))
    offsets = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (offsets / bandwidth) ** 2)
    kernel /= kernel.sum()
    return np.convolve(counts, kernel, mode="same")


def mix(distributions: list[HighDistribution], weights) -> HighDistribution:
    """Weighted mixture of pmfs (weights are normalised)."""
    weights = np.asarray(weights, dtype=float)
    if len(distributions) != weights.size or weights.size == 0 or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("Need one non-negative weight per distribution")
    weights = weights / weights.sum()
    low = min(int(d.temps[0]) for d in distributions)
    high = max(int(d.temps[-1]) for d in distributions)
    temps = np.arange(low, high + 1)
    probs = np.zeros(temps.size)
    for dist, weight in zip(distributions, weights):
        start = int(dist.temps[0]) - low
        probs[start : start + dist.temps.size] += weight * dist.probs
    return HighDistribution(temps, probs)


# --------------------------------------------------------------------------- #
# Contract bins
# --------------------------------------------------------------------------- #
def bins_partition_integers(bins: pd.DataFrame) -> bool:
    """True when the bins cover every integer exactly once (open tails, no gaps)."""
    ordered = bins.sort_values("low_f")
    lows = ordered["low_f"].to_numpy(dtype=float)
    highs = ordered["high_f"].to_numpy(dtype=float)
    return bool(np.isfinite(lows[1:]).all() and np.isfinite(highs[:-1]).all()
                and np.all(lows[1:] == np.floor(lows[1:])) and np.all(highs[:-1] == np.floor(highs[:-1]))
                and len(ordered) >= 2 and not (highs < lows).any() and np.isneginf(lows[0]) and np.isposinf(highs[-1])
                and np.array_equal(lows[1:], highs[:-1] + 1))


def bin_probabilities(distribution: HighDistribution, bins: pd.DataFrame) -> pd.DataFrame:
    """Model probability for each contract bin.

    ``bins`` needs inclusive integer bounds in columns ``low_f`` and ``high_f``
    (``-inf`` / ``inf`` for the open-ended tails), as produced by
    ``data_sources.parse_kalshi_markets``. The bins of one Kalshi event
    partition the integers, so the output sums to 1; a ValueError is raised
    if they overlap or leave a gap, because then the numbers are not a
    probability distribution over outcomes.
    """
    ordered = bins.sort_values("low_f").reset_index(drop=True)
    lows = ordered["low_f"].to_numpy(dtype=float)
    highs = ordered["high_f"].to_numpy(dtype=float)
    if (highs < lows).any():
        raise ValueError("Each bin needs low_f <= high_f")
    if not bins_partition_integers(ordered):
        raise ValueError("Bins must partition the integers: open tails, no gaps, no overlaps")
    out = ordered.copy()
    out["model_prob"] = [distribution.prob_between(lo, hi) for lo, hi in zip(lows, highs)]
    return out


def default_bins(center_f: float, n_middle: int = 4, width: int = 2) -> pd.DataFrame:
    """Kalshi-style bin layout (two open tails + ``n_middle`` bins) around a centre.

    Only for backtesting dates where the real market's strikes are unknown.
    """
    first = int(round(center_f)) - (n_middle * width) // 2
    rows = [{"low_f": -np.inf, "high_f": first - 1.0, "label": f"{first - 1}° or below"}]
    for i in range(n_middle):
        lo = first + i * width
        rows.append({"low_f": float(lo), "high_f": float(lo + width - 1), "label": f"{lo}° to {lo + width - 1}°"})
    top = first + n_middle * width
    rows.append({"low_f": float(top), "high_f": np.inf, "label": f"{top}° or above"})
    return pd.DataFrame(rows)
