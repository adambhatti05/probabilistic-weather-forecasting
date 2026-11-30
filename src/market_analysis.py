"""Simple model-versus-market comparison; excludes execution costs."""
import math

def compare_yes_probability(model_yes_probability: float, market_yes_price: float) -> dict[str,float]:
    """Compare model probability to a YES price expressed in dollars per $1 payout."""
    vals=(model_yes_probability,market_yes_price)
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in vals): raise ValueError("Inputs must be finite and between 0 and 1")
    edge=model_yes_probability-market_yes_price
    return {"model_yes_probability":model_yes_probability,"market_yes_price":market_yes_price,"yes_edge":edge,"no_edge":-edge,"yes_ev_per_contract_before_costs":edge,"no_ev_per_contract_before_costs":-edge}
