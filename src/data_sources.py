"""Data clients: observations (NWS CLI, GHCN-Daily), forecast guidance (IEM MOS
archive, live NWS API) and public Kalshi market data.

Conventions
-----------
* Temperatures are degrees Fahrenheit.
* ``date`` / ``target_date`` columns are the local climate day (see
  ``STANDARD_UTC_OFFSET_HOURS`` in ``config``), stored as ``datetime64``.
* Timestamps ending in ``_utc`` are timezone-naive UTC.
* Every downloader takes an optional ``session`` so tests can inject a fake.
"""
from __future__ import annotations

import io
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from src.config import NWS_USER_AGENT, STANDARD_UTC_OFFSET_HOURS

GHCN_BASE = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/all"
IEM_BASE = "https://mesonet.agron.iastate.edu"
KALSHI_BASE = "https://api.elections.kalshi.com/trade-api/v2"
RETRY_STATUS = {429, 500, 502, 503, 504}


# --------------------------------------------------------------------------- #
# HTTP helpers
# --------------------------------------------------------------------------- #
def _session(session=None):
    client = session or requests.Session()
    client.headers.update({"User-Agent": NWS_USER_AGENT, "Accept": "application/geo+json, application/json"})
    return client


def get_with_retry(url, params=None, session=None, timeout=90, max_tries=7, base_delay=4.0, sleep=time.sleep,
                   backoff=2.0):
    """GET with exponential backoff on rate limits (429) and server errors.

    IEM and Kalshi both throttle anonymous clients, so every bulk download in
    this module goes through here. The wait after attempt ``n`` is
    ``base_delay * backoff**n`` (capped at two minutes); ``backoff=1`` gives a
    constant wait, which suits Kalshi's short rate-limit window.
    """
    client = _session(session)
    last_error = None
    for attempt in range(max_tries):
        try:
            response = client.get(url, params=params, timeout=timeout)
        except requests.exceptions.ProxyError as exc:
            if "403" in str(exc):
                raise  # proxy policy denial will not improve on retry
            last_error = exc
        except requests.RequestException as exc:  # network hiccup: retry
            last_error = exc
        else:
            if response.status_code not in RETRY_STATUS:
                response.raise_for_status()
                return response
            last_error = requests.HTTPError(f"{response.status_code} from {url}")
            retry_after = response.headers.get("Retry-After", "")
            if retry_after.isdigit():
                sleep(min(float(retry_after), 120.0))
                continue
        sleep(min(base_delay * backoff**attempt, 120.0))
    raise RuntimeError(f"Giving up on {url} after {max_tries} attempts: {last_error}")


def _number(value):
    """IEM uses 'M' (missing) and 'T' (trace) inside numeric fields."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


# --------------------------------------------------------------------------- #
# Observations 1: NWS Daily Climate Report (CLI) -- the settlement-style truth
# --------------------------------------------------------------------------- #
CLI_COLUMNS = ["date", "high_f", "low_f", "high_time", "station", "product_id"]


def parse_iem_cli(payload: dict) -> pd.DataFrame:
    """Parse IEM's JSON rendering of NWS CLI products into one row per day.

    The CLI is the official daily climate summary for the station; its integer
    maximum is the number the "CLINYC" contract language refers to.
    """
    rows = []
    for item in payload.get("results", []):
        high = _number(item.get("high"))
        if not np.isfinite(high):
            continue
        rows.append(
            {
                "date": pd.Timestamp(item["valid"]),
                "high_f": high,
                "low_f": _number(item.get("low")),
                "high_time": item.get("high_time"),
                "station": item.get("station"),
                "product_id": item.get("product"),
            }
        )
    frame = pd.DataFrame(rows, columns=CLI_COLUMNS)
    return frame.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)


def fetch_cli_year(station: str, year: int, session=None) -> pd.DataFrame:
    response = get_with_retry(f"{IEM_BASE}/json/cli.py", {"station": station, "year": year}, session)
    return parse_iem_cli(response.json())


def download_cli_history(station: str, start_year: int, end_year: int | None = None, cache_dir=None, session=None, pause=1.0) -> pd.DataFrame:
    """Download CLI daily highs for ``start_year..end_year`` inclusive.

    Completed years are cached as CSV in ``cache_dir``; the current year is
    always refreshed so yesterday's report shows up.
    """
    this_year = datetime.now(timezone.utc).year
    end_year = end_year or this_year
    cache = Path(cache_dir) if cache_dir else None
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
    frames = []
    for year in range(start_year, end_year + 1):
        path = cache / f"cli_{station}_{year}.csv" if cache else None
        if path is not None and path.exists() and year < this_year:
            frames.append(pd.read_csv(path, parse_dates=["date"]))
            continue
        frame = fetch_cli_year(station, year, session)
        if path is not None:
            frame.to_csv(path, index=False)
        frames.append(frame)
        time.sleep(pause)
    frames = [f for f in frames if len(f)]
    if not frames:
        return pd.DataFrame(columns=CLI_COLUMNS)
    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"])
    return out.sort_values("date").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Observations 2: NOAA GHCN-Daily (long record, used for climatology)
# --------------------------------------------------------------------------- #
def parse_ghcn_dly(text: str, station_id: str) -> pd.DataFrame:
    """Parse GHCN .dly TMAX records; source values are tenths of a degree C."""
    if len(station_id) != 11:
        raise ValueError("Station ID must contain 11 characters")
    rows = []
    for line in text.splitlines():
        if len(line) < 21 or line[:11] != station_id or line[17:21] != "TMAX":
            continue
        year, month = int(line[11:15]), int(line[15:17])
        for day in range(1, 32):
            field = line[21 + (day - 1) * 8 : 21 + day * 8]
            if len(field) < 8:
                continue
            value = int(field[:5])
            qflag = field[6]
            if value == -9999 or qflag.strip():
                continue
            try:
                obs_date = date(year, month, day)
            except ValueError:
                continue
            rows.append({"date": pd.Timestamp(obs_date), "tmax_f": (value / 10) * 9 / 5 + 32, "station_id": station_id})
    return pd.DataFrame(rows, columns=["date", "tmax_f", "station_id"]).sort_values("date").reset_index(drop=True)


def download_ghcn_daily(station_id: str, raw_output_path=None, session=None) -> pd.DataFrame:
    """Download one station's GHCN-Daily file and return parsed TMAX observations."""
    if len(station_id) != 11 or not station_id.isalnum():
        raise ValueError("Invalid GHCN station ID")
    response = get_with_retry(f"{GHCN_BASE}/{station_id}.dly", session=session)
    if raw_output_path:
        path = Path(raw_output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(response.text, encoding="utf-8")
    return parse_ghcn_dly(response.text, station_id)


def compare_observation_sources(cli: pd.DataFrame, ghcn: pd.DataFrame) -> pd.DataFrame:
    """Join CLI and GHCN highs by date; ``diff_f`` = CLI minus rounded GHCN."""
    merged = cli[["date", "high_f"]].merge(ghcn[["date", "tmax_f"]], on="date", how="inner")
    merged["ghcn_high_f"] = np.floor(merged["tmax_f"] + 0.5)
    merged["diff_f"] = merged["high_f"] - merged["ghcn_high_f"]
    return merged


# --------------------------------------------------------------------------- #
# Forecast archive: IEM MOS / NBM text guidance
# --------------------------------------------------------------------------- #
def _month_starts(start: pd.Timestamp, end: pd.Timestamp):
    cursor = pd.Timestamp(start.year, start.month, 1)
    while cursor <= end:
        yield cursor
        cursor = cursor + pd.offsets.MonthBegin(1)


def fetch_iem_mos(station: str, model: str, start, end, session=None) -> pd.DataFrame:
    """Raw MOS rows for model runs issued in ``[start, end)`` (UTC)."""
    params = {
        "station": station,
        "model": model,
        "sts": pd.Timestamp(start).strftime("%Y-%m-%dT%H:%MZ"),
        "ets": pd.Timestamp(end).strftime("%Y-%m-%dT%H:%MZ"),
        "format": "csv",
    }
    response = get_with_retry(f"{IEM_BASE}/cgi-bin/request/mos.py", params, session, timeout=180)
    text = response.text
    if not text.strip():
        return pd.DataFrame()
    return pd.read_csv(io.StringIO(text), parse_dates=["runtime", "ftime"], low_memory=False)


def download_mos_archive(station: str, model: str, start, end=None, cache_dir=None, session=None, pause=3.0, verbose=True) -> pd.DataFrame:
    """Download a MOS archive month by month, caching each finished month.

    Months that ended more than two days ago are immutable and read from the
    cache; the current month is always re-downloaded.
    """
    now = pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None))
    start = pd.Timestamp(start)
    end = min(pd.Timestamp(end), now) if end is not None else now
    cache = Path(cache_dir) if cache_dir else None
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
    frames = []
    for month in _month_starts(start, end):
        nxt = month + pd.offsets.MonthBegin(1)
        path = cache / f"mos_{station}_{model}_{month:%Y%m}.csv" if cache else None
        finished = nxt + pd.Timedelta(days=2) < now
        if path is not None and path.exists() and finished:
            frame = pd.read_csv(path, parse_dates=["runtime", "ftime"], low_memory=False)
        else:
            frame = fetch_iem_mos(station, model, month, nxt, session)
            if verbose:
                print(f"  {model} {month:%Y-%m}: {len(frame):,} rows")
            if path is not None and len(frame):
                frame.to_csv(path, index=False)
            time.sleep(pause)
        if len(frame):
            frames.append(frame)
    if not frames:
        return pd.DataFrame()
    # A run issued exactly at a month boundary is returned by both months.
    out = pd.concat(frames, ignore_index=True).drop_duplicates(["model", "runtime", "ftime"])
    return out[(out["runtime"] >= start) & (out["runtime"] <= end)].reset_index(drop=True)


MOS_DAILY_COLUMNS = [
    "model", "runtime_utc", "target_date", "lead_hours",
    "fcst_max_f", "fcst_hourly_max_f", "fcst_spread_f", "n_hours",
]


def mos_daily_high_forecasts(raw: pd.DataFrame, utc_offset_hours: int = STANDARD_UTC_OFFSET_HOURS) -> pd.DataFrame:
    """Collapse raw MOS rows into one row per (model run, target climate day).

    Columns
    -------
    fcst_max_f         the bulletin's own daytime maximum (NBS ``txn`` / GFS
                       ``n_x`` at the 00Z valid time, i.e. the evening of the
                       target day). NaN when the run does not carry one.
    fcst_hourly_max_f  max of the 3-hourly temperatures valid inside the
                       midnight-to-midnight climate day. Catches days whose
                       high happens at night, which the daytime max misses.
    fcst_spread_f      NBM ensemble standard deviation of the max (``xnd``).
    n_hours            how many temperature points fell inside the climate
                       day (8 = a 3-hourly run covers the whole day; hourly
                       guidance such as LAMP has up to 24).
    lead_hours         hours from run time to 00Z after the target day
                       (7 PM EST on the target day).
    """
    if raw.empty:
        return pd.DataFrame(columns=MOS_DAILY_COLUMNS)
    frame = raw.drop_duplicates(["model", "runtime", "ftime"]).copy()
    for col in ("runtime", "ftime"):
        frame[col] = pd.to_datetime(frame[col], utc=True).dt.tz_localize(None)
    offset = pd.Timedelta(hours=utc_offset_hours)
    max_col = "txn" if "txn" in frame.columns and frame["txn"].notna().any() else "n_x"
    # Hourly-only guidance (LAMP) carries no daily maximum at all.
    frame["max_value"] = pd.to_numeric(frame[max_col], errors="coerce") if max_col in frame.columns else np.nan
    frame["spread"] = pd.to_numeric(frame["xnd"], errors="coerce") if "xnd" in frame.columns else np.nan
    frame["tmp"] = pd.to_numeric(frame["tmp"], errors="coerce")

    # Daytime max is reported at the 00Z valid time and belongs to the local
    # day that is ending (00Z = 7 PM EST). The 12Z value is the overnight min.
    is_max_row = (frame["ftime"].dt.hour == 0) & frame["max_value"].notna()
    daytime = frame.loc[is_max_row, ["model", "runtime", "ftime", "max_value", "spread"]].copy()
    daytime["target_date"] = (daytime["ftime"] - pd.Timedelta(hours=6)).dt.normalize()
    daytime = daytime.rename(columns={"max_value": "fcst_max_f", "spread": "fcst_spread_f"})

    # 3-hourly temperatures inside the climate day [00:00, 24:00) local standard.
    hourly = frame.loc[frame["tmp"].notna(), ["model", "runtime", "ftime", "tmp"]].copy()
    hourly["target_date"] = (hourly["ftime"] + offset).dt.normalize()
    hourly = hourly.groupby(["model", "runtime", "target_date"], as_index=False).agg(
        fcst_hourly_max_f=("tmp", "max"), n_hours=("tmp", "count")
    )

    daily = hourly.merge(
        daytime[["model", "runtime", "target_date", "fcst_max_f", "fcst_spread_f"]],
        on=["model", "runtime", "target_date"], how="outer",
    )
    valid_time = daily["target_date"] + pd.Timedelta(days=1)  # 00Z after the target day
    daily["lead_hours"] = ((valid_time - daily["runtime"]) / pd.Timedelta(hours=1)).round().astype(int)
    daily["n_hours"] = daily["n_hours"].fillna(0).astype(int)
    daily = daily.rename(columns={"runtime": "runtime_utc"})
    daily = daily[daily["lead_hours"] > 0]
    return daily[MOS_DAILY_COLUMNS].sort_values(["model", "runtime_utc", "target_date"]).reset_index(drop=True)


def fetch_latest_mos(station: str, model: str, session=None) -> pd.DataFrame:
    """Most recent run of a MOS model, in the same raw layout as the archive."""
    response = get_with_retry(f"{IEM_BASE}/api/1/mos.json", {"station": station, "model": model}, session)
    frame = pd.DataFrame(response.json().get("data", []))
    if frame.empty:
        return frame
    frame["runtime"] = pd.to_datetime(frame["runtime"], utc=True).dt.tz_localize(None)
    frame["ftime"] = pd.to_datetime(frame["ftime"], utc=True).dt.tz_localize(None)
    return frame


# --------------------------------------------------------------------------- #
# Live NWS forecast (no public archive -> log a snapshot every day)
# --------------------------------------------------------------------------- #
def fetch_nws_daily_high_forecast(latitude: float, longitude: float, timezone="America/New_York", session=None) -> pd.DataFrame:
    """Fetch the hourly NWS point forecast and aggregate to local-date highs."""
    client = _session(session)
    point = client.get(f"https://api.weather.gov/points/{latitude:.4f},{longitude:.4f}", timeout=30)
    point.raise_for_status()
    forecast_url = point.json().get("properties", {}).get("forecastHourly")
    if not forecast_url:
        raise RuntimeError("NWS response missing forecastHourly URL")
    response = client.get(forecast_url, params={"units": "us"}, timeout=30)
    response.raise_for_status()
    rows = []
    for period in response.json().get("properties", {}).get("periods", []):
        if period.get("startTime") is None or period.get("temperature") is None:
            continue
        ts = pd.Timestamp(period["startTime"]).tz_convert(timezone)
        temp = float(period["temperature"])
        if str(period.get("temperatureUnit", "F")).upper().endswith("C"):
            temp = temp * 9 / 5 + 32
        rows.append({"date": ts.date(), "hourly_temperature_f": temp})
    if not rows:
        return pd.DataFrame(columns=["date", "forecast_high_f", "hours_available"])
    frame = pd.DataFrame(rows)
    daily = frame.groupby("date", as_index=False).agg(
        forecast_high_f=("hourly_temperature_f", "max"), hours_available=("hourly_temperature_f", "count")
    )
    daily["date"] = pd.to_datetime(daily["date"])
    return daily.sort_values("date").reset_index(drop=True)


def append_forecast_snapshot(forecast: pd.DataFrame, log_path, source: str, retrieved_at=None) -> pd.DataFrame:
    """Append a forecast to a growing CSV log, stamped with retrieval time.

    The NWS API only serves the current forecast, so the only way to get an
    honest archive (no look-ahead) is to save a copy every day.
    """
    retrieved_at = retrieved_at or datetime.now(timezone.utc)
    stamped = forecast.copy()
    stamped.insert(0, "retrieved_at_utc", pd.Timestamp(retrieved_at).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"))
    stamped.insert(1, "source", source)
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        stamped = pd.concat([pd.read_csv(path), stamped], ignore_index=True)
    stamped.to_csv(path, index=False)
    return stamped


def fetch_observed_max_so_far(station: str, target_date, utc_offset_hours: int = STANDARD_UTC_OFFSET_HOURS, session=None):
    """Highest temperature (deg F) reported so far on a climate day, or None.

    Reads the station's routine observations from the NWS API. These are
    roughly hourly and in tenths of a degree C, so the result can sit a degree
    below the high the climate report will show; treat it as a lower bound.
    """
    start = pd.Timestamp(target_date).normalize() - pd.Timedelta(hours=utc_offset_hours)
    end = start + pd.Timedelta(days=1)
    response = get_with_retry(f"https://api.weather.gov/stations/{station}/observations",
                              {"start": f"{start:%Y-%m-%dT%H:%M:%SZ}", "end": f"{end:%Y-%m-%dT%H:%M:%SZ}"}, session, max_tries=3)
    temps = [f["properties"]["temperature"]["value"] for f in response.json().get("features", [])
             if f.get("properties", {}).get("temperature", {}).get("value") is not None]
    return max(temps) * 9 / 5 + 32 if temps else None


# --------------------------------------------------------------------------- #
# Hourly thermometer readings (IEM ASOS archive, near real time)
# --------------------------------------------------------------------------- #
HOURLY_OBS_COLUMNS = ["valid_utc", "temp_f"]


def parse_iem_asos(text: str) -> pd.DataFrame:
    """IEM ``asos.py`` CSV -> one row per report with a temperature."""
    if not text.strip():
        return pd.DataFrame(columns=HOURLY_OBS_COLUMNS)
    frame = pd.read_csv(io.StringIO(text), na_values=["M"])
    if frame.empty or "valid" not in frame.columns:
        return pd.DataFrame(columns=HOURLY_OBS_COLUMNS)
    out = pd.DataFrame({"valid_utc": pd.to_datetime(frame["valid"]), "temp_f": pd.to_numeric(frame["tmpf"], errors="coerce")})
    return out.dropna().drop_duplicates("valid_utc").sort_values("valid_utc").reset_index(drop=True)


def fetch_iem_asos(station: str, start, end, session=None) -> pd.DataFrame:
    """Routine and special reports of one ASOS station in ``[start, end)`` (UTC)."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    params = {
        "station": station, "data": "tmpf", "tz": "Etc/UTC", "format": "onlycomma", "latlon": "no",
        "missing": "M", "trace": "T", "report_type": ["3", "4"],
        "year1": start.year, "month1": start.month, "day1": start.day,
        "year2": end.year, "month2": end.month, "day2": end.day,
    }
    response = get_with_retry(f"{IEM_BASE}/cgi-bin/request/asos.py", params, session, timeout=300)
    return parse_iem_asos(response.text)


def download_asos_history(station: str, start_year: int, cache_dir=None, session=None, pause=3.0) -> pd.DataFrame:
    """Hourly temperatures since ``start_year``, one cached file per year.

    Finished years are read from the cache; the current year is downloaded
    again on every call so that the newest readings are always included.
    """
    now = datetime.now(timezone.utc)
    cache = Path(cache_dir) if cache_dir else None
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
    frames = []
    for year in range(start_year, now.year + 1):
        path = cache / f"asos_{station}_{year}.csv" if cache else None
        if path is not None and path.exists() and year < now.year:
            frame = pd.read_csv(path, parse_dates=["valid_utc"])
        else:
            frame = fetch_iem_asos(station, f"{year}-01-01", f"{year + 1}-01-01", session)
            if path is not None and len(frame):
                frame.to_csv(path, index=False)
            time.sleep(pause)
        frames.append(frame)
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=HOURLY_OBS_COLUMNS)
    return out.drop_duplicates("valid_utc").sort_values("valid_utc").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Kalshi public market data (no account or key needed)
# --------------------------------------------------------------------------- #
KALSHI_MARKET_COLUMNS = [
    "event_ticker", "target_date", "ticker", "strike_type", "floor_strike", "cap_strike",
    "low_f", "high_f", "label", "status", "result", "expiration_value",
    "yes_bid", "yes_ask", "last_price", "volume", "open_time", "close_time",
    "yes_bid_size", "yes_ask_size", "title", "rules_primary", "quote_at_utc", "expected_expiration_time",
    "expiration_time", "settlement_timer_seconds", "settlement_ts", "no_bid", "no_ask",
]


def kalshi_bin_bounds(strike_type: str, floor_strike, cap_strike) -> tuple[float, float]:
    """Inclusive integer range ``[low, high]`` that makes a market resolve YES.

    Kalshi's wording is strict: "greater than 55" means 56 or above and
    "less than 48" means 47 or below; "between 54-55" is inclusive.
    """
    if strike_type == "greater":
        return float(floor_strike) + 1, np.inf
    if strike_type == "less":
        return -np.inf, float(cap_strike) - 1
    if strike_type == "between":
        return float(floor_strike), float(cap_strike)
    raise ValueError(f"Unsupported strike_type: {strike_type!r}")


def parse_kalshi_event_date(event_ticker: str) -> pd.Timestamp:
    """'KXHIGHNY-26DEC02' -> Timestamp('2026-12-02')."""
    return pd.Timestamp(datetime.strptime(event_ticker.rsplit("-", 1)[-1], "%y%b%d"))


def parse_kalshi_markets(markets: list[dict]) -> pd.DataFrame:
    rows = []
    for m in markets:
        try:
            low, high = kalshi_bin_bounds(m.get("strike_type"), m.get("floor_strike"), m.get("cap_strike"))
        except (ValueError, TypeError):
            continue
        rows.append(
            {
                "event_ticker": m["event_ticker"],
                "target_date": parse_kalshi_event_date(m["event_ticker"]),
                "ticker": m["ticker"],
                "strike_type": m["strike_type"],
                "floor_strike": m.get("floor_strike"),
                "cap_strike": m.get("cap_strike"),
                "low_f": low,
                "high_f": high,
                "label": m.get("yes_sub_title"),
                "status": m.get("status"),
                "result": m.get("result"),
                "expiration_value": _number(m.get("expiration_value")),
                "yes_bid": _number(m.get("yes_bid_dollars")),
                "yes_ask": _number(m.get("yes_ask_dollars")),
                "last_price": _number(m.get("last_price_dollars")),
                "volume": _number(m.get("volume_fp")),
                "open_time": m.get("open_time"),
                "close_time": m.get("close_time"),
                "yes_bid_size": _number(m.get("yes_bid_size_fp")),
                "yes_ask_size": _number(m.get("yes_ask_size_fp")),
                "title": m.get("title"),
                "rules_primary": m.get("rules_primary"),
                "quote_at_utc": m.get("quote_at_utc"),
                "expected_expiration_time": m.get("expected_expiration_time"),
                "expiration_time": m.get("expiration_time"),
                "settlement_ts": m.get("settlement_ts"),
                "settlement_timer_seconds": m.get("settlement_timer_seconds", 0),
                "no_bid": _number(m.get("no_bid_dollars")),
                "no_ask": _number(m.get("no_ask_dollars")),
            }
        )
    frame = pd.DataFrame(rows, columns=KALSHI_MARKET_COLUMNS)
    return frame.sort_values(["target_date", "low_f"]).reset_index(drop=True)


def fetch_kalshi_markets(series_ticker: str, status: str | None = None, event_ticker: str | None = None,
                         max_pages: int = 50, session=None, pause=0.5) -> pd.DataFrame:
    """All markets of a series (optionally one event / one status), paginated."""
    params = {"series_ticker": series_ticker, "limit": 1000}
    if status:
        params["status"] = status
    if event_ticker:
        params["event_ticker"] = event_ticker
    markets, cursor = [], None
    for _ in range(max_pages):
        if cursor:
            params["cursor"] = cursor
        requested = pd.Timestamp.now("UTC")
        response = get_with_retry(f"{KALSHI_BASE}/markets", params, session)
        payload = response.json()
        # HTTP Date identifies the snapshot, including a response served from cache.
        headers = getattr(response, "headers", {})
        stamp = pd.to_datetime(headers.get("Date"), utc=True, errors="coerce")
        if pd.isna(stamp):
            stamp = requested - pd.Timedelta(seconds=float(headers.get("Age", 0)))
        markets.extend(dict(m, quote_at_utc=stamp.isoformat()) for m in payload.get("markets", []))
        cursor = payload.get("cursor")
        if not cursor or not payload.get("markets"):
            break
        time.sleep(pause)
    return parse_kalshi_markets(markets)


def kalshi_settlements(markets: pd.DataFrame) -> pd.DataFrame:
    """One row per settled event: the settled high and the winning bin."""
    settled = markets[markets["result"].isin(["yes", "no"])]
    rows = []
    for event, group in settled.groupby("event_ticker"):
        winner = group[group["result"] == "yes"]
        rows.append(
            {
                "event_ticker": event,
                "target_date": group["target_date"].iloc[0],
                "settled_high_f": group["expiration_value"].dropna().iloc[0] if group["expiration_value"].notna().any() else np.nan,
                "winning_ticker": winner["ticker"].iloc[0] if len(winner) == 1 else None,
                "n_markets": len(group),
            }
        )
    return pd.DataFrame(rows, columns=["event_ticker", "target_date", "settled_high_f", "winning_ticker", "n_markets"]).sort_values("target_date").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Kalshi history: archived markets and hourly quote candles
# --------------------------------------------------------------------------- #
def fetch_kalshi_historical_markets(series_ticker: str, max_pages: int = 100, session=None, pause=0.5) -> pd.DataFrame:
    """Markets that Kalshi has moved to its ``/historical`` archive.

    ``/markets`` only keeps roughly the last 70 days. Older events sit under
    ``/historical/markets`` (back to 2021 for this series, where the ticker
    prefix was ``HIGHNY`` before it became ``KXHIGHNY``).
    """
    params = {"series_ticker": series_ticker, "limit": 1000}
    markets, cursor = [], None
    for _ in range(max_pages):
        if cursor:
            params["cursor"] = cursor
        payload = get_with_retry(f"{KALSHI_BASE}/historical/markets", params, session).json()
        markets.extend(payload.get("markets", []))
        cursor = payload.get("cursor")
        if not cursor or not payload.get("markets"):
            break
        time.sleep(pause)
    return parse_kalshi_markets(markets)


CANDLE_COLUMNS = ["ticker", "end_utc", "yes_bid", "yes_ask", "last_price", "volume", "open_interest"]


def _candle_value(block: dict | None, key: str = "close"):
    """Live candles name fields ``close_dollars``; archived ones just ``close``."""
    if not block:
        return np.nan
    return _number(block.get(f"{key}_dollars", block.get(key)))


def parse_kalshi_candles(ticker: str, candles: list[dict]) -> pd.DataFrame:
    """One row per candle: the bid/ask quoted at the END of each period."""
    rows = [
        {
            "ticker": ticker,
            "end_utc": pd.Timestamp(c["end_period_ts"], unit="s"),
            "yes_bid": _candle_value(c.get("yes_bid")),
            "yes_ask": _candle_value(c.get("yes_ask")),
            "last_price": _candle_value(c.get("price")),
            "volume": _number(c.get("volume_fp", c.get("volume"))),
            "open_interest": _number(c.get("open_interest_fp", c.get("open_interest"))),
        }
        for c in candles
    ]
    return pd.DataFrame(rows, columns=CANDLE_COLUMNS)


def fetch_kalshi_candles(series_ticker: str, ticker: str, start, end, period_minutes: int = 60, session=None,
                         archived_first: bool = False) -> pd.DataFrame:
    """Hourly bid/ask candles of one market between two UTC times.

    Kalshi serves recent markets from one endpoint and archived ones from
    another. Both are tried (``archived_first`` only sets the order), so
    callers do not need to know on which side of the cutoff a market sits.
    """
    params = {
        "start_ts": int(pd.Timestamp(start).tz_localize("UTC").timestamp()),
        "end_ts": int(pd.Timestamp(end).tz_localize("UTC").timestamp()),
        "period_interval": period_minutes,
    }
    urls = [f"{KALSHI_BASE}/series/{series_ticker}/markets/{ticker}/candlesticks",
            f"{KALSHI_BASE}/historical/markets/{ticker}/candlesticks"]
    candles: list[dict] = []
    for url in reversed(urls) if archived_first else urls:
        try:
            candles = get_with_retry(url, params, session, max_tries=30, base_delay=0.7, backoff=1.0).json().get("candlesticks", [])
        except requests.HTTPError as exc:
            if exc.response is not None and exc.response.status_code == 404:
                continue
            raise
        if candles:
            break
    return parse_kalshi_candles(ticker, candles)
