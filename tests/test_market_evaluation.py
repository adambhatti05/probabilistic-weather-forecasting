import pytest
from src.market_analysis import compare_yes_probability
from src.evaluation import brier_score

def test_market_edge(): assert compare_yes_probability(.70,.45)["yes_edge"] == pytest.approx(.25)

def test_invalid_market_probability_rejected():
    with pytest.raises(ValueError): compare_yes_probability(1.2,.45)

def test_brier_score(): assert brier_score([.8,.2],[1,0]) == pytest.approx(.04)
