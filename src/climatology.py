"""Climatological baseline: what you would predict with no forecast at all.

A probability model only has skill if it beats this. The pmf for a target
date is the empirical distribution of observed highs within ``window_days`` of
the same day of year over the previous ``years`` years, using only data from
before the target date (no look-ahead).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.probability_model import HighDistribution


def climatology_sample(observations: pd.DataFrame, target_date, window_days: int = 10, years: int = 30,
                       value_col: str = "high_f") -> np.ndarray:
    """Observed highs near the target's day of year in the preceding ``years`` years."""
    target = pd.Timestamp(target_date)
    past = observations[(observations["date"] < target) & (observations["date"] >= target - pd.DateOffset(years=years))]
    doy_gap = (past["date"].dt.dayofyear - target.dayofyear).abs()
    doy_gap = np.minimum(doy_gap, 365 - doy_gap)  # wrap around New Year
    return past.loc[doy_gap <= window_days, value_col].dropna().to_numpy()


def climatology_distribution(observations: pd.DataFrame, target_date, window_days: int = 10, years: int = 30,
                             smoothing_f: float = 1.5, value_col: str = "high_f") -> HighDistribution:
    sample = climatology_sample(observations, target_date, window_days, years, value_col)
    if sample.size < 30:
        raise ValueError(f"Only {sample.size} climatology samples for {pd.Timestamp(target_date).date()}")
    return HighDistribution.from_samples(sample, smoothing_f=smoothing_f)
