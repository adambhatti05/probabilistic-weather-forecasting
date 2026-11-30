import pytest
from src.probability_model import probability_at_least,probability_between,probability_exact_high,temperature_probability_table

def test_exact_probability_positive(): assert 0 < probability_exact_high(42,3,42) < 1

def test_range_equals_sum_of_integer_bins():
    assert probability_between(42,3,40,42) == pytest.approx(sum(probability_exact_high(42,3,t) for t in (40,41,42)))

def test_tail_probability_decreases_with_threshold(): assert probability_at_least(42,3,40) > probability_at_least(42,3,44)

def test_wide_table_captures_probability_mass(): assert temperature_probability_table(42,3,20,64).probability.sum() == pytest.approx(1,abs=1e-6)

def test_zero_std_rejected():
    with pytest.raises(ValueError): probability_exact_high(42,0,42)
