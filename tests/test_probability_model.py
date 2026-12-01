import pytest
from src.probability_model import probability_at_least,probability_between,probability_exact_high,temperature_probability_table

def test_exact_probability_positive(): assert 0 < probability_exact_high(42,3,42) < 1

def test_range_equals_sum_of_integer_bins():
    assert probability_between(42,3,40,42) == pytest.approx(sum(probability_exact_high(42,3,t) for t in (40,41,42)))

def test_tail_probability_decreases_with_threshold(): assert probability_at_least(42,3,40) > probability_at_least(42,3,44)

def test_wide_table_captures_probability_mass(): assert temperature_probability_table(42,3,20,64).probability.sum() == pytest.approx(1,abs=1e-6)

def test_zero_std_rejected():
    with pytest.raises(ValueError): probability_exact_high(42,0,42)


# --- discrete distribution and contract bins ------------------------------- #
import numpy as np
import pandas as pd

from src.probability_model import HighDistribution, bin_probabilities, default_bins, mix

KALSHI_BINS = pd.DataFrame({
    "low_f": [-np.inf, 48, 50, 52, 54, 56],
    "high_f": [47, 49, 51, 53, 55, np.inf],
    "label": ["47 or below", "48-49", "50-51", "52-53", "54-55", "56 or above"],
})


def test_from_normal_matches_closed_form():
    dist = HighDistribution.from_normal(42, 3)
    assert dist.probs.sum() == pytest.approx(1)
    assert dist.prob_exact(42) == pytest.approx(probability_exact_high(42, 3, 42), abs=1e-9)
    assert dist.prob_between(40, 42) == pytest.approx(probability_between(42, 3, 40, 42), abs=1e-9)
    assert dist.prob_between(low_f=44) == pytest.approx(probability_at_least(42, 3, 44), abs=1e-9)
    assert dist.mean == pytest.approx(42, abs=1e-6)


def test_six_bin_probabilities_sum_to_one():
    table = bin_probabilities(HighDistribution.from_normal(50.3, 2.2), KALSHI_BINS)
    assert len(table) == 6
    assert table["model_prob"].sum() == pytest.approx(1.0)
    assert table.loc[table["label"] == "50-51", "model_prob"].iloc[0] == table["model_prob"].max()


def test_bins_with_gap_or_overlap_are_rejected():
    gap = KALSHI_BINS.drop(index=2)
    overlap = KALSHI_BINS.assign(high_f=[48, 49, 51, 53, 55, np.inf])
    no_tail = KALSHI_BINS.iloc[1:]
    for bad in (gap, overlap, no_tail):
        with pytest.raises(ValueError):
            bin_probabilities(HighDistribution.from_normal(50, 2), bad)


def test_default_bins_partition_like_kalshi():
    bins = default_bins(50)
    assert len(bins) == 6 and list(bins["low_f"][1:5]) == [46, 48, 50, 52]
    assert bin_probabilities(HighDistribution.from_normal(50, 3), bins)["model_prob"].sum() == pytest.approx(1)


def test_from_samples_quantiles_and_truncation():
    dist = HighDistribution.from_samples([40, 41, 41, 42, 42, 42, 43, 43, 44])
    assert dist.prob_exact(42) == pytest.approx(3 / 9)
    assert dist.quantile(0.5) == 42 and dist.quantile(0) == 40 and dist.quantile(1) == 44
    conditioned = dist.truncated_below(43)
    assert conditioned.prob_between(high_f=42) == 0 and conditioned.prob_exact(43) == pytest.approx(2 / 3)
    smoothed = HighDistribution.from_samples([40, 41, 41, 42, 42, 42, 43, 43, 44], smoothing_f=1.5)
    assert smoothed.prob_exact(46) > 0 and smoothed.probs.sum() == pytest.approx(1)


def test_mix_and_validation():
    blend = mix([HighDistribution.from_normal(40, 2), HighDistribution.from_normal(50, 2)], [1, 1])
    assert blend.mean == pytest.approx(45, abs=1e-6) and blend.probs.sum() == pytest.approx(1)
    with pytest.raises(ValueError):
        HighDistribution(np.array([40, 42]), np.array([0.5, 0.5]))
    with pytest.raises(ValueError):
        HighDistribution(np.array([40, 41]), np.array([-0.1, 1.1]))
