"""Proper scoring and calibration summaries for binary probability forecasts."""
import numpy as np
import pandas as pd

def brier_score(probabilities, outcomes) -> float:
    p=np.asarray(probabilities,dtype=float); y=np.asarray(outcomes,dtype=float)
    if p.shape != y.shape: raise ValueError("Inputs must have matching shapes")
    if p.size == 0: raise ValueError("At least one forecast is required")
    if not np.isfinite(p).all() or ((p<0)|(p>1)).any(): raise ValueError("Probabilities must be finite and in [0,1]")
    if not np.isin(y,[0,1]).all(): raise ValueError("Outcomes must be binary (0 or 1)")
    return float(np.mean((p-y)**2))

def calibration_table(probabilities, outcomes, bins=5) -> pd.DataFrame:
    if bins < 1: raise ValueError("bins must be positive")
    frame=pd.DataFrame({"forecast_probability":probabilities,"outcome":outcomes})
    if frame.empty: raise ValueError("At least one forecast is required")
    if not frame["forecast_probability"].between(0,1).all() or not frame["outcome"].isin([0,1]).all(): raise ValueError("Invalid probabilities or outcomes")
    frame["bin"]=pd.cut(frame["forecast_probability"],np.linspace(0,1,bins+1),include_lowest=True)
    return frame.groupby("bin",observed=False).agg(forecast_count=("outcome","size"),mean_probability=("forecast_probability","mean"),observed_frequency=("outcome","mean")).reset_index()
