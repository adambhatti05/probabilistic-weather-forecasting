"""Project configuration; station settings are provisional until contract verification."""
import os
from dotenv import load_dotenv
load_dotenv()
NYC_LATITUDE = float(os.getenv("NYC_LATITUDE", "40.7789"))
NYC_LONGITUDE = float(os.getenv("NYC_LONGITUDE", "-73.9692"))
NYC_TIMEZONE = os.getenv("NYC_TIMEZONE", "America/New_York")
GHCN_STATION_ID = os.getenv("GHCN_STATION_ID", "USW00094728")
NWS_USER_AGENT = os.getenv("NWS_USER_AGENT", "ProbabilisticWeatherForecasting/0.1 (research project)")
BASELINE_FORECAST_STD_F = float(os.getenv("BASELINE_FORECAST_STD_F", "3.0"))
RAW_DATA_DIR = "data/raw"
PROCESSED_DATA_DIR = "data/processed"
