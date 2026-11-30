"""NOAA GHCN-Daily and NWS API clients."""
from datetime import date
from pathlib import Path
import pandas as pd
import requests
from src.config import NWS_USER_AGENT
GHCN_BASE = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/all"

def _session(session=None):
    client = session or requests.Session()
    client.headers.update({"User-Agent": NWS_USER_AGENT, "Accept": "application/geo+json, application/json"})
    return client

def parse_ghcn_dly(text: str, station_id: str) -> pd.DataFrame:
    """Parse GHCN .dly TMAX records; source values are tenths °C."""
    if len(station_id) != 11: raise ValueError("Station ID must contain 11 characters")
    rows=[]
    for line in text.splitlines():
        if len(line) < 21 or line[:11] != station_id or line[17:21] != "TMAX": continue
        year, month = int(line[11:15]), int(line[15:17])
        for day in range(1, 32):
            field=line[21+(day-1)*8:21+day*8]
            if len(field) < 8: continue
            value=int(field[:5]); qflag=field[6]
            if value == -9999 or qflag.strip(): continue
            try: obs_date=date(year,month,day)
            except ValueError: continue
            rows.append({"date":pd.Timestamp(obs_date),"tmax_f":(value/10)*9/5+32,"station_id":station_id})
    return pd.DataFrame(rows,columns=["date","tmax_f","station_id"]).sort_values("date").reset_index(drop=True)

def download_ghcn_daily(station_id: str, raw_output_path=None, session=None) -> pd.DataFrame:
    """Download one station's GHCN-Daily file and return parsed TMAX observations."""
    if len(station_id)!=11 or not station_id.isalnum(): raise ValueError("Invalid GHCN station ID")
    response=_session(session).get(f"{GHCN_BASE}/{station_id}.dly",timeout=60)
    response.raise_for_status()
    if raw_output_path:
        path=Path(raw_output_path); path.parent.mkdir(parents=True,exist_ok=True); path.write_text(response.text,encoding="utf-8")
    return parse_ghcn_dly(response.text,station_id)

def fetch_nws_daily_high_forecast(latitude: float, longitude: float, timezone="America/New_York", session=None) -> pd.DataFrame:
    """Fetch hourly NWS forecast and aggregate hourly temperatures by local date."""
    client=_session(session)
    point=client.get(f"https://api.weather.gov/points/{latitude:.4f},{longitude:.4f}",timeout=30)
    point.raise_for_status(); forecast_url=point.json().get("properties",{}).get("forecastHourly")
    if not forecast_url: raise RuntimeError("NWS response missing forecastHourly URL")
    response=client.get(forecast_url,params={"units":"us"},timeout=30); response.raise_for_status()
    rows=[]
    for period in response.json().get("properties",{}).get("periods",[]):
        if period.get("startTime") is None or period.get("temperature") is None: continue
        ts=pd.Timestamp(period["startTime"]).tz_convert(timezone)
        temp=float(period["temperature"])
        if str(period.get("temperatureUnit","F")).upper().endswith("C"): temp=temp*9/5+32
        rows.append({"date":ts.date(),"hourly_temperature_f":temp})
    if not rows: return pd.DataFrame(columns=["date","forecast_high_f","hours_available"])
    frame=pd.DataFrame(rows)
    daily=frame.groupby("date",as_index=False).agg(forecast_high_f=("hourly_temperature_f","max"),hours_available=("hourly_temperature_f","count"))
    daily["date"]=pd.to_datetime(daily["date"])
    return daily.sort_values("date").reset_index(drop=True)
