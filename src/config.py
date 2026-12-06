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
# GFS = GFS MOS (MAV). All are archived by the Iowa Environmental Mesonet.
# LAV = LAMP, the short-range guidance that is refreshed with the latest
# observations. (NAM MOS was tried as well: it added nothing and its archive
# stops in November 2026.)
MOS_MODELS = tuple(os.getenv("MOS_MODELS", "NBS,GFS,LAV").split(","))
# The same thermometer as CLI_STATION in the IEM hourly (ASOS) archive.
ASOS_STATION = os.getenv("ASOS_STATION", "NYC")

# --- Market ------------------------------------------------------------------
KALSHI_SERIES_TICKER = os.getenv("KALSHI_SERIES_TICKER", "KXHIGHNY")
# Part of the event page address: kalshi.com/markets/<series>/<slug>/<event>
KALSHI_EVENT_SLUG = os.getenv("KALSHI_EVENT_SLUG", "highest-temperature-in-nyc")

# Confirmed course rules. Private strategy or legacy .env values cannot relax these.
COURSE_TIMEZONE = "America/New_York"
FIRST_SUBMISSION = "2026-12-02 00:00"
FINAL_SUBMISSION = "2026-12-22 08:30"
FINAL_SETTLEMENT = "2026-12-21 23:59"
COURSE_BANKROLL = 1000
COURSE_MAX_STAKE = 200
COURSE_BETS = 5
# Bet log, email drafts and rehearsal files. Git-ignored: never public.
BETS_DIR = os.getenv("BETS_DIR", "bets")
BET_EMAIL_TO = os.getenv("BET_EMAIL_TO", "")
TEAM_NAME = os.getenv("TEAM_NAME", "")
# Model behind the daily bet proposal and the dashboard:
# "lamp_obs" (default): NBM + GFS MOS + LAMP + the hourly Central Park readings.
#     Needs the expanded data set: `python -m src.build_dataset --expanded`.
# "empirical_gfs": NBM + GFS MOS only. Kept as the comparison baseline.
# Override with BET_MODEL in the environment or `.env`. One team must use one
# setting for all five bets. An unknown name is an error, never a fallback.
DEFAULT_BET_MODEL = "lamp_obs"
BET_MODEL = os.getenv("BET_MODEL", DEFAULT_BET_MODEL).strip()

# --- HTTP --------------------------------------------------------------------
NWS_USER_AGENT = os.getenv("NWS_USER_AGENT", "ProbabilisticWeatherForecasting/0.1 (research project)")

# Legacy placeholder kept only as the "naive" benchmark in validation.
BASELINE_FORECAST_STD_F = float(os.getenv("BASELINE_FORECAST_STD_F", "3.0"))

RAW_DATA_DIR = "data/raw"
PROCESSED_DATA_DIR = "data/processed"
