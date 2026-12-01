"""Project configuration.

Everything station-specific lives here so the settlement target is defined in
exactly one place. Values can be overridden through environment variables or a
local ``.env`` file.
"""
import os

from dotenv import load_dotenv

load_dotenv()

NYC_LATITUDE = float(os.getenv("NYC_LATITUDE", "40.7789"))
NYC_LONGITUDE = float(os.getenv("NYC_LONGITUDE", "-73.9692"))
NYC_TIMEZONE = os.getenv("NYC_TIMEZONE", "America/New_York")

# --- Settlement target -------------------------------------------------------
# Kalshi's NYC daily-high contract names "New York City (CLINYC)", i.e. the
# Central Park climate site. CLI_STATION is that site's ID in the NWS Daily
# Climate Report (CLI) archive; GHCN_STATION_ID is the same site in GHCN-Daily.
CLI_STATION = os.getenv("CLI_STATION", "KNYC")
GHCN_STATION_ID = os.getenv("GHCN_STATION_ID", "USW00094728")
# The climate day runs midnight-to-midnight local STANDARD time all year
# (so 1 AM to 1 AM clock time during daylight saving). EST = UTC-5.
STANDARD_UTC_OFFSET_HOURS = int(os.getenv("STANDARD_UTC_OFFSET_HOURS", "-5"))

# --- Forecast guidance -------------------------------------------------------
MOS_STATION = os.getenv("MOS_STATION", "KNYC")
# NBS = National Blend of Models short-range text bulletin (primary guidance).
# GFS = GFS MOS (MAV). Both are archived by the Iowa Environmental Mesonet.
MOS_MODELS = tuple(os.getenv("MOS_MODELS", "NBS,GFS").split(","))

# --- Market ------------------------------------------------------------------
KALSHI_SERIES_TICKER = os.getenv("KALSHI_SERIES_TICKER", "KXHIGHNY")

# --- HTTP --------------------------------------------------------------------
NWS_USER_AGENT = os.getenv("NWS_USER_AGENT", "ProbabilisticWeatherForecasting/0.1 (research project)")

# Legacy placeholder kept only as the "naive" benchmark in validation.
BASELINE_FORECAST_STD_F = float(os.getenv("BASELINE_FORECAST_STD_F", "3.0"))

RAW_DATA_DIR = "data/raw"
PROCESSED_DATA_DIR = "data/processed"
