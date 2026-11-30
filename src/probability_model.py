"""Transparent probability calculations for integer daily high temperatures."""
import math
import pandas as pd
from scipy.stats import norm

def _validate(mean_f: float, std_f: float) -> None:
    if not math.isfinite(mean_f): raise ValueError("mean_f must be finite")
    if not math.isfinite(std_f) or std_f <= 0: raise ValueError("std_f must be finite and positive")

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
    if lower_f > upper_f: raise ValueError("lower_f must be <= upper_f")
    return float(norm.cdf(upper_f + 0.5, loc=mean_f, scale=std_f) - norm.cdf(lower_f - 0.5, loc=mean_f, scale=std_f))

def temperature_probability_table(mean_f: float, std_f: float, minimum_f: int, maximum_f: int) -> pd.DataFrame:
    """Return probability mass for each integer high in an inclusive range."""
    _validate(mean_f, std_f)
    if minimum_f > maximum_f: raise ValueError("minimum_f must be <= maximum_f")
    temps = list(range(minimum_f, maximum_f + 1))
    return pd.DataFrame({"temperature_f": temps, "probability": [probability_exact_high(mean_f, std_f, t) for t in temps]})
