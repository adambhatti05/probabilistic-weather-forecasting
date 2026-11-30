"""Download initial historical observations and an operational NWS forecast snapshot."""
from pathlib import Path
from src.config import GHCN_STATION_ID,NYC_LATITUDE,NYC_LONGITUDE,NYC_TIMEZONE,RAW_DATA_DIR,PROCESSED_DATA_DIR
from src.data_sources import download_ghcn_daily,fetch_nws_daily_high_forecast

def main():
    raw=Path(RAW_DATA_DIR); processed=Path(PROCESSED_DATA_DIR)
    raw.mkdir(parents=True,exist_ok=True); processed.mkdir(parents=True,exist_ok=True)
    print(f"Downloading candidate GHCN station {GHCN_STATION_ID}...")
    history=download_ghcn_daily(GHCN_STATION_ID,raw/f"{GHCN_STATION_ID}.dly")
    history.to_csv(processed/"historical_daily_highs.csv",index=False)
    print(f"Saved {len(history):,} historical observations.")
    print("Fetching NWS hourly forecast...")
    forecast=fetch_nws_daily_high_forecast(NYC_LATITUDE,NYC_LONGITUDE,NYC_TIMEZONE)
    forecast.to_csv(processed/"nws_daily_high_forecast.csv",index=False)
    print(f"Saved {len(forecast):,} forecast dates.")
    print("Verify the exact contract settlement station before treating these data as the target.")

if __name__=="__main__": main()
