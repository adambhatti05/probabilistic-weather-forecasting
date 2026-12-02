"""Download historical Kalshi quotes for the NYC daily-high markets.

Run with::

    python -m src.kalshi_history                 # cold-season events since Nov 2023
    python -m src.kalshi_history --months all --start 2025-01-01

For every past event this pulls the hourly bid/ask candles of its contract
bins and keeps the quote that was on the screen at five fixed decision times
(see ``DECISION_TIMES``). Those snapshots are what the model is compared with
in ``src.market_backtest``: a price we could really have traded at, at a time
when the forecast we use was already public.

Outputs
-------
``data/raw/kalshi_candles/<event>.csv``      every hourly candle (cache)
``data/processed/kalshi_markets_history.csv`` all markets, archive + live
``data/processed/kalshi_quotes.csv``          one row per (market, decision time)
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from src import data_sources as ds
from src.probability_model import bins_partition_integers
from src.config import KALSHI_SERIES_TICKER, PROCESSED_DATA_DIR, RAW_DATA_DIR

# Decision times as hours relative to 00:00 UTC of the target day. The labels
# are Eastern Standard Time (UTC-5), the clock the climate day runs on.
# "D-1" is the day before the target day; markets open at 10:00 EST on D-1.
DECISION_TIMES = {
    "D-1 11:00": -8,   # one hour after the market opens
    "D-1 16:00": -3,
    "D-1 22:00": 3,
    "D 04:00": 9,
    "D 10:00": 15,
}
COLD_SEASON = (11, 12, 1, 2)
ARCHIVE_AFTER_DAYS = 55  # Kalshi moves markets to /historical after about two months
QUOTE_COLUMNS = [
    "event_ticker", "target_date", "ticker", "low_f", "high_f", "label", "result",
    "decision", "decision_utc", "quote_utc", "quote_age_hours", "yes_bid", "yes_ask", "last_price", "volume_so_far",
]


def decision_time_utc(target_date, decision: str) -> pd.Timestamp:
    return pd.Timestamp(target_date).normalize() + pd.Timedelta(hours=DECISION_TIMES[decision])


def load_all_markets(series_ticker: str = KALSHI_SERIES_TICKER, session=None) -> pd.DataFrame:
    """Archive + live markets of the series, one row per market."""
    frames = [ds.fetch_kalshi_historical_markets(series_ticker, session=session),
              ds.fetch_kalshi_markets(series_ticker, session=session)]
    markets = pd.concat([f for f in frames if len(f)], ignore_index=True)
    return markets.drop_duplicates("ticker", keep="last").sort_values(["target_date", "low_f"]).reset_index(drop=True)


def complete_events(markets: pd.DataFrame) -> pd.DataFrame:
    """Settled events whose bins partition the integers and have one winner."""
    settled = markets[markets["result"].isin(["yes", "no"])]
    keep = []
    for event, group in settled.groupby("event_ticker"):
        partition = bins_partition_integers(group)
        if partition and (group["result"] == "yes").sum() == 1:
            keep.append(event)
    return settled[settled["event_ticker"].isin(keep)]


def download_event_candles(event_markets: pd.DataFrame, cache_dir, series_ticker: str = KALSHI_SERIES_TICKER,
                           session=None, pause: float = 0.2) -> pd.DataFrame:
    """Hourly candles for every market of one event, cached as one CSV."""
    event = event_markets["event_ticker"].iloc[0]
    path = Path(cache_dir) / f"{event}.csv"
    if path.exists():
        return pd.read_csv(path, parse_dates=["end_utc"])
    frames = []
    for market in event_markets.itertuples(index=False):
        start = pd.Timestamp(market.open_time).tz_convert("UTC").tz_localize(None) - pd.Timedelta(hours=1)
        end = pd.Timestamp(market.close_time).tz_convert("UTC").tz_localize(None) + pd.Timedelta(hours=2)
        archived = end < pd.Timestamp.now("UTC").tz_localize(None) - pd.Timedelta(days=ARCHIVE_AFTER_DAYS)
        frames.append(ds.fetch_kalshi_candles(series_ticker, market.ticker, start, end, session=session,
                                              archived_first=archived))
        time.sleep(pause)
    candles = pd.concat(frames, ignore_index=True)
    if len(candles):  # do not cache an empty answer; it may be a temporary gap
        path.parent.mkdir(parents=True, exist_ok=True)
        candles.to_csv(path, index=False)
    return candles


def quotes_at_decision_times(event_markets: pd.DataFrame, candles: pd.DataFrame) -> pd.DataFrame:
    """The bid/ask on screen at each decision time for each market of an event.

    A candle's closing bid/ask is the quote at ``end_utc``. Kalshi only writes
    a candle for hours in which the book or the tape changed, so the quote at
    a decision time is the close of the last candle that ended at or before
    it (never a later one). ``quote_age_hours`` says how long that quote had
    been standing; nothing is returned for times before the first candle.
    """
    rows = []
    target = event_markets["target_date"].iloc[0]
    by_ticker = {t: g.sort_values("end_utc") for t, g in candles.groupby("ticker")}
    for market in event_markets.itertuples(index=False):
        series = by_ticker.get(market.ticker)
        if series is None:
            continue
        for decision in DECISION_TIMES:
            when = decision_time_utc(target, decision)
            past = series[series["end_utc"] <= when]
            if past.empty:
                continue
            quote = past.iloc[-1]
            rows.append({
                "event_ticker": market.event_ticker, "target_date": target, "ticker": market.ticker,
                "low_f": market.low_f, "high_f": market.high_f, "label": market.label, "result": market.result,
                "decision": decision, "decision_utc": when, "quote_utc": quote["end_utc"],
                "quote_age_hours": (when - quote["end_utc"]) / pd.Timedelta(hours=1),
                "yes_bid": quote["yes_bid"], "yes_ask": quote["yes_ask"], "last_price": quote["last_price"],
                "volume_so_far": past["volume"].sum(),
            })
    return pd.DataFrame(rows, columns=QUOTE_COLUMNS)


def load_quotes(path=None) -> pd.DataFrame:
    path = Path(path or Path(PROCESSED_DATA_DIR) / "kalshi_quotes.csv")
    return pd.read_csv(path, parse_dates=["target_date", "decision_utc", "quote_utc"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--start", default="2023-11-01", help="first target day")
    parser.add_argument("--end", default=None)
    parser.add_argument("--months", default="cold", help="'cold' (Nov-Feb), 'all', or e.g. '12,1'")
    args = parser.parse_args(argv)

    months = COLD_SEASON if args.months == "cold" else None if args.months == "all" else tuple(int(m) for m in args.months.split(","))
    raw, processed = Path(RAW_DATA_DIR) / "kalshi_candles", Path(PROCESSED_DATA_DIR)
    processed.mkdir(parents=True, exist_ok=True)

    print(f"[1/2] Market list for {KALSHI_SERIES_TICKER} (archive + live) ...")
    markets = load_all_markets()
    markets.to_csv(processed / "kalshi_markets_history.csv", index=False)
    events = complete_events(markets)
    events = events[events["target_date"] >= pd.Timestamp(args.start)]
    if args.end:
        events = events[events["target_date"] <= pd.Timestamp(args.end)]
    if months is not None:
        events = events[events["target_date"].dt.month.isin(months)]
    names = events["event_ticker"].drop_duplicates().tolist()
    print(f"      {len(markets):,} markets in total; {len(names)} settled events selected")

    print("[2/2] Hourly candles (cached per event) ...")
    quotes = []
    for i, (event, group) in enumerate(events.groupby("event_ticker", sort=False), 1):
        candles = download_event_candles(group, raw)
        quotes.append(quotes_at_decision_times(group, candles))
        if i % 25 == 0 or i == len(names):
            print(f"      {i}/{len(names)} events")
    out = pd.concat(quotes, ignore_index=True) if quotes else pd.DataFrame(columns=QUOTE_COLUMNS)
    out.to_csv(processed / "kalshi_quotes.csv", index=False)
    print(f"Done. {len(out):,} quote snapshots for {out['event_ticker'].nunique()} events in {processed}/kalshi_quotes.csv")


if __name__ == "__main__":
    main()
