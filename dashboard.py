"""Local project dashboard. Launch from the repository root with streamlit run dashboard.py."""
import base64
from html import escape
from io import BytesIO
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from src import betting, daily_bet as db, dashboard_data as data, data_sources as ds, position_tracker as positions, presentation as deck
from src.config import (BETS_DIR, COURSE_BETS, COURSE_MAX_STAKE, COURSE_TIMEZONE, FINAL_SETTLEMENT,
                        FINAL_SUBMISSION, KALSHI_SERIES_TICKER, PROCESSED_DATA_DIR)
from src.validate_model import summarise

st.set_page_config(page_title="Forecasting the Future · NYC", page_icon="🌡️", layout="wide")
ROOT = Path(__file__).resolve().parent
PROCESSED = Path(PROCESSED_DATA_DIR)
PRIVATE = Path(BETS_DIR)
POSITION_LOG = ROOT / "bets" / "kalshi_positions.csv"
SECTIONS = ("Daily Overview", "Temperature Probabilities", "Kalshi Market Comparison",
            "Betting Recommendations", "Course Submission Tracker", "Bet Tracker", "Model Performance", "Final Presentation")
TEAL, NAVY, GOLD = "#147268", "#183440", "#a86420"
DATA_ERRORS = (OSError, ValueError, KeyError, TypeError, RuntimeError)

st.html("""<style>
.stMainBlockContainer {max-width:1330px;padding-top:4.25rem;padding-bottom:3rem}
h1,h2,.identity,.station-name {font-family:"STIX Two Text",Georgia,serif!important;letter-spacing:-.04em}
h1 {font-weight:500!important;line-height:1.05!important}
h2 {font-weight:500!important}
.identity {font-size:2.1rem;line-height:1.04;font-weight:600;color:#173440;margin:.5rem 0}
.kicker {font:650 .67rem/1.5 "Source Sans 3",sans-serif;letter-spacing:.14em;text-transform:uppercase;color:#4d6b70}
.station {padding:1.6rem 2rem;border-radius:14px;background-color:#142d3c;background-repeat:no-repeat;background-position:right center;background-size:cover,auto 145%;color:#fff;margin:.25rem 0 .45rem}
.station .kicker {color:#a6d8c9}.station-name {font-size:clamp(2.2rem,4vw,3.3rem);line-height:1.15;margin:.36rem 0}
.feed {display:flex;align-items:center;justify-content:space-between;gap:1rem;padding:.66rem .9rem;border-bottom:1px solid #dce5df}.feed:last-child{border:0}.feed small{display:block;color:#597072}.feed strong{font-weight:600}.feed-status{font-size:.79rem;background:#edf1ec;color:#38575b;border-radius:4px;padding:.13rem .55rem;white-space:nowrap}.feed-box{border:1px solid #dce5df;border-radius:8px;background:white}.station-detail {font-size:.93rem;color:#d8e6e6}
[data-testid="stMetric"] {background:#fff;border:1px solid #dae2de;border-radius:10px;padding:.8rem 1rem;height:100%}
[data-testid="stMetricValue"] {font-variant-numeric:tabular-nums;font-weight:520;letter-spacing:-.035em}
[data-testid="stSidebar"] [role="radiogroup"] {gap:.12rem}
[data-testid="stSidebar"] [role="radiogroup"] label {padding:.32rem .45rem;border-radius:6px}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {background:#d8e8df;color:#113f39}
@media(max-width:700px){.stMainBlockContainer{padding-top:3.7rem}.station{padding:1.2rem;background-position:65% center}}
</style>""")


def local_time(value):
    return pd.to_datetime(value, utc=True).tz_convert(COURSE_TIMEZONE).strftime("%b %d, %Y · %H:%M:%S %Z")


def updated(path):
    return local_time(pd.Timestamp(path.stat().st_mtime, unit="s", tz="UTC"))


def csv_download(table, filename):
    st.download_button("Download table · CSV", table.to_csv(index=False).encode(), filename,
                       "text/csv", key=filename, on_click="ignore")


def show_figure(fig, filename):
    fig.set_facecolor("#fafaf7")
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=175, bbox_inches="tight", facecolor=fig.get_facecolor())
    st.image(buf.getvalue(), width="stretch")
    st.download_button("Download chart · PNG", buf.getvalue(), filename, "image/png", key=filename, on_click="ignore")


def axes(title, height=3.0):
    fig = Figure(figsize=(8.6, height), layout="constrained")
    ax = fig.subplots()
    ax.set_facecolor("#fafaf7")
    ax.set_title(title, loc="left", color=NAVY, fontsize=14, pad=15)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#bac9c7")
    ax.tick_params(length=0, labelcolor=NAVY, labelsize=9)
    ax.grid(axis="y", color="#dce4e0", lw=.7)
    ax.set_axisbelow(True)
    return fig, ax


def missing_data(snap):
    """Say plainly which input is missing, instead of leaving it folded away."""
    if snap and snap.messages:
        st.warning("Not available for this event:\n\n" + "\n".join(f"- **{name}** · {message}" for name, message in snap.messages.items()))


def source_details(snap):
    if snap:
        decision = f" · Decision {local_time(snap.decision)}" if snap.decision is not None else ""
        st.caption(f"{snap.mode}{decision} · Last request {local_time(snap.loaded_at)}")
        if snap.messages:
            with st.expander("Unavailable sources · " + ", ".join(snap.messages)):
                for name, message in snap.messages.items():
                    st.text(f"{name} — {message}")


def overview(snap, target, today):
    image = base64.b64encode((ROOT / "assets/central-park.webp").read_bytes()).decode()
    st.html(f"""<section class="station" aria-label="Map of the Central Park settlement station"
        style="background-image:linear-gradient(90deg,#142d3c 8%,rgba(20,45,60,.86) 37%,transparent 70%),url(data:image/webp;base64,{image})">
        <div class="kicker">Settlement station · KNYC</div><div class="station-name">Central Park</div>
        <div class="station-detail">Manhattan, New York &nbsp;·&nbsp; 40.78° N, 73.97° W</div></section>""")
    st.caption(f"Today in New York · {today:%B %d, %Y}　/　Forecast target · {target:%B %d, %Y}")
    forecast = snap.forecast if snap else None
    dist = forecast["distribution"] if forecast else None
    observation = None if not snap or snap.readings.empty else snap.readings.iloc[-1]
    observation_source = snap.observed_source if snap else ""
    if observation is None and (not snap or snap.mode == "Live market"):
        try:
            stored = data.load_hourly_obs()
            stored = stored[stored.valid_utc <= db.utc_now().tz_localize(None)].dropna().sort_values("valid_utc")
            if len(stored):
                observation, observation_source = stored.iloc[-1], "Cached IEM ASOS"
        except DATA_ERRORS as exc:
            st.caption(f"Cached observations unavailable · {exc}")
    a, b, c = st.columns(3)
    a.metric("Predicted high", f"{dist.mean:.1f} °F" if dist else "—", help="Mean of the fitted distribution of daily highs.")
    b.metric("Central 80% interval", f"{dist.quantile(.1)}–{dist.quantile(.9)} °F" if dist else "—")
    c.metric("Latest station reading", f"{observation.temp_f:.1f} °F" if observation is not None else "—")
    if forecast:
        st.caption(f"NBM run {local_time(forecast['run'].runtime_utc)} · Forecast SD {dist.std:.1f} °F · "
                   f"{forecast['n_train']} training cases through {forecast['train_last_day']:%b %d, %Y}.")
    if observation is not None:
        st.caption(f"{observation_source} · Reading {local_time(observation.valid_utc)}.")
    st.subheader("Data connections")
    if snap:
        source_details(snap)
    else:
        st.caption("Live feeds have not been requested in this session. Use Load forecast to check the selected date.")
    rows = []
    guidance = "NBM / GFS MOS / LAMP" if db.bet_model() == "lamp_obs" else "NBM / GFS MOS"
    for label, key, ok in [(guidance, "Weather guidance", bool(forecast)),
                           ("Central Park ASOS", "Station observations", observation is not None),
                           ("Kalshi · KXHIGHNY", "Kalshi", snap is not None and not snap.markets.empty)]:
        if snap and key in snap.messages:
            status = "Unavailable"
        elif key == "Station observations" and observation is not None and observation_source.startswith("Cached"):
            status = "Cached"
        elif snap is None:
            status = "Not checked"
        elif ok:
            status = "Live request" if snap.mode == "Live market" else "Historical archive"
        else:
            status = "No usable data"
        detail = {"Weather guidance":"Iowa Environmental Mesonet · issued guidance",
                  "Station observations":"IEM · hourly thermometer readings",
                  "Kalshi":"Public market API · six contracts"}[key]
        if key == "Station observations" and observation is not None:
            detail += f" · {local_time(observation.valid_utc)}"
        if key == "Weather guidance" and forecast:
            detail += f" · {local_time(forecast['run'].runtime_utc)}"
        if key == "Kalshi" and ok:
            detail += f" · {local_time(pd.to_datetime(snap.markets.quote_at_utc, utc=True).min())}"
        rows.append(f'<div class="feed"><div><strong>{escape(label)}</strong><small>{escape(detail)}</small></div>'
                    f'<span class="feed-status">{escape(status)}</span></div>')
    st.html('<div class="feed-box">' + ''.join(rows) + '</div>')
    path = PROCESSED / "forecast_pairs.csv"
    if path.is_file():
        detail = f"Training cache updated {updated(path)}."
        if snap and snap.training_range:
            detail += f" Verified dates in file {snap.training_range[0]:%Y-%m-%d} to {snap.training_range[1]:%Y-%m-%d}."
        st.caption(detail)
    else:
        st.info("Build the local weather history once before requesting a fitted forecast.")
        expanded = " --expanded" if db.bet_model() == "lamp_obs" else ""
        st.code(f"python -m src.build_dataset{expanded} --skip-ghcn --skip-kalshi", language="bash")


def probabilities(snap, target, mode):
    if snap and snap.analysis:
        table = snap.analysis["table"]
        source = f"{snap.mode} · Kalshi contract bins"
        stamp = snap.decision
    elif mode == "Live market":
        cached = data.cached_bins(PROCESSED / "prediction_log.csv", target)
        if cached is None:
            st.info("Load a forecast with a complete six-contract book. Saved predictions for the selected model also appear here.")
            source_details(snap)
            return
        table, source, stamp = cached
    else:
        st.info("Load an archived event with all six temperature bins.")
        source_details(snap)
        return
    total = table.model_prob.sum()
    if len(table) != 6 or not np.isclose(total, 1):
        raise ValueError("The probability distribution failed its six-bin total check.")
    st.caption(f"{source} · {local_time(stamp)} · Forecast model {db.bet_model()}")
    fig, ax = axes(f"NYC daily high probability  ·  {target:%b %d, %Y}")
    values = table.model_prob.to_numpy()
    labels = table.label.to_list()
    bars = ax.bar(np.arange(6), values, width=.67, color=[TEAL if x == max(values) else "#81ada5" for x in values])
    ax.bar_label(bars, labels=[f"{v:.1%}" for v in values], padding=4, color=NAVY, fontsize=9)
    ax.set_xticks(np.arange(6), labels, rotation=12, ha="right")
    ax.set_xlabel(f"{source}  •  {local_time(stamp)}", fontsize=8, color=NAVY, labelpad=9)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylim(0, min(1.15, max(.1, values.max()*1.25)))
    show_figure(fig, "temperature-probabilities.png")
    view = table[["label", "model_prob"]].rename(columns={"label":"Temperature bin", "model_prob":"Model probability (%)"}).copy()
    view["Model probability (%)"] *= 100
    st.dataframe(view, hide_index=True, width="stretch", column_config={
        "Model probability (%)":st.column_config.ProgressColumn(format="%.2f%%", min_value=0, max_value=100)})
    st.caption(f"Six mutually exclusive bins · Unrounded total {total:.2%}.")
    csv_download(view.assign(target_date=target, model=db.bet_model(), source=source, decision_utc=stamp.isoformat()), "temperature-probabilities.csv")


PCT = "%.1f%%"
GLOSSARY = """
| Number | Meaning |
|---|---|
| **YES / NO** | YES wins when the day's official high lands **inside** the bracket. NO wins when it lands **outside**. NO probability = 100% − YES probability. |
| **Model probability** | Our own weather forecast: the share of the fitted temperature distribution that falls in the bracket. Uses no market prices. |
| **Market-implied probability** | What Kalshi's quotes say. For each bracket take the midpoint of the YES bid and YES ask, then divide by the sum of the six midpoints so they total 100%. It is an estimate of the market's opinion, **not a price you can buy at**. |
| **Blended probability** | (1 − market weight) × model + market weight × market. This is the probability every bet is judged on. |
| **Win probability** | The blended probability that the side you buy wins: blended YES for a YES contract, blended NO for a NO contract. |
| **Executable price** | What one contract costs right now and pays $1 if it wins. Buy YES at the YES ask. Buy NO at 1 − YES bid (Kalshi shows this as the NO ask). The spread is YES ask − YES bid. |
| **Edge (pp)** | Win probability − executable price, in percentage points. A 58% win probability at a $0.49 price is a 9-point edge. A 58% chance is not a 58-cent price. |
| **Expected value per $1** | Win probability ÷ price − 1. Average profit per dollar staked if the probability is right. |
| **Kelly stake** | Kelly fraction × (win probability − price) ÷ (1 − price) × $1,000, capped at $200 per event and rounded down to whole dollars. |
| **Expected profit** | Stake × (win probability ÷ price − 1). An average over many such bets, **not a guarantee**: a single bet either pays stake ÷ price or loses the whole stake. |
"""


def strategy_caption(strategy, source):
    st.caption(f"Strategy · {source} · market weight {strategy.market_weight:.2f} · minimum edge {100*strategy.min_edge:.0f} pp · "
               f"{strategy.kelly_fraction:.2f} × Kelly · minimum win probability {strategy.min_win_prob:.0%} · "
               f"maximum spread ${strategy.max_spread:.2f} · fee {strategy.fee_rate:.2f}")
    if source == "built-in example defaults":
        st.warning("No strategy.local.json was found, so the neutral example parameters are in use (no minimum win probability). "
                   "Copy the team's private strategy file into this folder before trusting a recommendation.")
    if strategy.fee_rate == 0:
        st.caption("Fee 0 follows the course scoring rule (profit = stake ÷ price − stake). A real Kalshi order would also pay "
                   f"a taker fee of about {betting.KALSHI_TAKER_FEE_RATE:.2f} × price × (1 − price) per contract.")


@st.fragment(run_every="30s")
def market_comparison(snap, strategy):
    if not snap or snap.markets.empty:
        st.info("Load an event to compare the forecast with its six Kalshi contracts.")
        missing_data(snap)
        source_details(snap)
        return
    hist = snap.mode == "Historical replay"
    source_details(snap)
    st.caption("Historical candle prices at the archived decision." if hist else quote_caption(snap))
    m = snap.markets.sort_values("low_f").reset_index(drop=True)
    event = m.event_ticker.iloc[0]
    url = data.event_url(event)
    if snap.analysis:
        cmp = data.probability_comparison(snap.analysis)
    else:  # a book without a forecast: market side only
        market = betting.market_implied_probabilities(m.yes_bid, m.yes_ask)
        cmp = pd.DataFrame({"ticker":m.ticker, "label":m.label, "market_yes":market, "market_no":1 - market,
                            "yes_bid":m.yes_bid, "yes_ask":m.yes_ask, "no_bid":1 - m.yes_ask, "no_ask":1 - m.yes_bid,
                            "spread":m.yes_ask - m.yes_bid, "event_url":url})
        st.warning("No forecast is available for this event, so only the market side is shown. " + snap.messages.get("Forecast", ""))
    sources = [(key, name) for key, name in (("model", "Model"), ("market", "Market"), ("blend", "Blended")) if f"{key}_yes" in cmp]

    st.subheader("1 · Probabilities: our model, Kalshi, and the blend")
    st.markdown("**YES** = the day's high lands *inside* the bracket. **NO** = it lands *outside*. NO is always 100% − YES. "
                "These are probabilities, not prices.")
    if snap.analysis:
        gap = cmp.loc[cmp.model_minus_market.abs().idxmax()]
        st.markdown(f"Largest disagreement · **{gap.label}** · model {gap.model_yes:.1%} against market {gap.market_yes:.1%} "
                    f"({100*gap.model_minus_market:+.1f} pp). The model is {'more' if gap.model_minus_market > 0 else 'less'} "
                    "confident than Kalshi that the high lands in this bracket.")
        fig, ax = axes(f"Chance of YES per bracket  ·  {snap.target:%b %d, %Y}", 3.2)
        x, width = np.arange(len(cmp)), .27
        for i, (key, name, color) in enumerate((("model", "Weather model", TEAL), ("market", "Kalshi market", GOLD), ("blend", "Blend", NAVY))):
            bars = ax.bar(x + (i - 1)*width, cmp[f"{key}_yes"], width=width, color=color, label=name)
            ax.bar_label(bars, labels=[f"{v:.0%}" for v in cmp[f"{key}_yes"]], padding=2, color=NAVY, fontsize=7)
        ax.set_xticks(x, cmp.label, rotation=12, ha="right")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_ylim(0, min(1.12, max(.1, cmp[[f"{k}_yes" for k, _ in sources]].to_numpy().max()*1.2)))
        ax.legend(frameon=False, fontsize=8, ncols=3, loc="upper right")
        show_figure(fig, "probability-comparison.png")
    probs = pd.DataFrame({"Temperature":cmp.label})
    for side in ("yes", "no"):
        for key, name in sources:
            probs[f"{name} {side.upper()}"] = 100*cmp[f"{key}_{side}"]
    if snap.analysis:
        probs["Model − Market (pp)"] = 100*cmp.model_minus_market
    probs["Kalshi"] = cmp.event_url
    config = {name:st.column_config.NumberColumn(format=PCT) for name in probs.columns if name.endswith((" YES", " NO"))}
    config["Model − Market (pp)"] = st.column_config.NumberColumn(format="%+.1f", help="Model YES minus market YES, in percentage points. Positive: the model thinks this bracket is likelier than Kalshi does.")
    config["Kalshi"] = st.column_config.LinkColumn(display_text="Open event", help="Kalshi has one page per event, not per bracket. Find this row's bracket on that page.")
    st.dataframe(probs, hide_index=True, width="stretch", column_config=config)
    totals = " · ".join(f"{name} {cmp[f'{key}_yes'].sum():.2%}" for key, name in sources)
    st.caption(f"YES totals across the six brackets · {totals}. Model = our forecast alone. Market = each bracket's bid/ask midpoint "
               f"divided by the sum of the six midpoints. Blended = (1 − {strategy.market_weight:.2f}) × model + {strategy.market_weight:.2f} × market.")

    st.subheader("2 · Prices you can actually buy at")
    prices = pd.DataFrame({"Temperature":cmp.label, "Ticker":cmp.ticker, "Buy YES ($)":cmp.yes_ask, "Buy NO ($)":cmp.no_ask,
                           "YES bid ($)":cmp.yes_bid, "Spread ($)":cmp.spread, "Midpoint ($)":(cmp.yes_bid + cmp.yes_ask)/2,
                           "Quote read (ET)":m.quote_at_utc.map(local_time), "Kalshi":cmp.event_url})
    st.dataframe(prices, hide_index=True, width="stretch", column_config={
        **{name:st.column_config.NumberColumn(format="%.2f") for name in ("Buy YES ($)", "Buy NO ($)", "YES bid ($)", "Spread ($)")},
        "Midpoint ($)":st.column_config.NumberColumn(format="%.3f", help="Only used to estimate the market's probability. Nobody can trade at the midpoint."),
        "Kalshi":st.column_config.LinkColumn(display_text="Open event")})
    st.caption("Buy YES = the YES ask. Buy NO = 1 − YES bid, which Kalshi lists as the NO ask. Each contract pays $1 if it wins. "
               "A price is what you pay; it equals the probability only by coincidence. Buying YES and NO of one bracket costs "
               "$1 plus the spread, which is the market maker's margin.")
    with st.expander("What each number means"):
        st.markdown(GLOSSARY)

    st.subheader("Contract questions")
    endpoint = "historical/markets" if hist else "markets"
    contract_links = m.ticker.map(lambda ticker: f"{ds.KALSHI_BASE}/{endpoint}/{quote(ticker, safe='')}")
    for row in m.itertuples():
        with st.expander(f"{row.label}　·　{row.ticker}"):
            st.write(row.title)
            st.write(f"YES wins · the high is {row.label}　/　NO wins · any other temperature")
            st.write(row.rules_primary)
            st.markdown(f"[Open the event on Kalshi]({url}) and find the row **{row.label}**　·　"
                        f"[Raw contract data (API)]({contract_links.iloc[row.Index]})")
    export = probs.merge(prices, on=["Temperature", "Kalshi"])
    export["Question"], export["Rules"], export["Contract details URL"] = m.title, m.rules_primary, contract_links
    csv_download(export.assign(source=snap.mode, decision_utc=snap.decision.isoformat(), market_weight=strategy.market_weight),
                 "kalshi-market-comparison.csv")


def quote_caption(snap):
    stamp = pd.to_datetime(snap.markets.quote_at_utc, utc=True).min()
    age = db.utc_now() - stamp
    fresh = pd.Timedelta(0) <= age <= db.QUOTE_LIFETIME
    return (f"{'Fresh' if fresh else 'Expired'} at last check · Prices read from Kalshi {local_time(stamp)} · "
            "Five-minute window; the book is read again when a draft is generated.")


def recommendation_card(card, strategy, historical, demo=False):
    with st.container(border=True):
        kicker = "Historical selection · not tradable" if historical else "Live demonstration · not a project bet" if demo else "Recommended bet"
        st.html(f'<div class="kicker">{kicker}</div>')
        st.markdown(f"## BUY {card['side']} · {card['label']}")
        st.markdown(
            f"- **Market** · NYC daily high temperature (Central Park)\n"
            f"- **Date** · {card['target_date']:%A, %B %d, %Y}\n"
            f"- **Temperature bracket** · {card['label']}\n"
            f"- **Position** · BUY {card['side']} — wins if the high lands **{card['wins_when']}**\n"
            f"- **Contract ticker** · `{card['ticker']}`")
        st.link_button(f"Open {card['event_ticker']} on Kalshi", card["url"], icon=":material/open_in_new:")
        st.caption(f"Kalshi has one page per event, not per bracket. On that page choose the row **{card['label']}** and the "
                   f"**{card['side'].title()}** button. The order ticket should show `{card['ticker']}`.")
        a, b, c, d = st.columns(4)
        a.metric("Model YES", f"{card['model_yes']:.1%}", help="Our weather forecast alone: chance the high lands inside this bracket.")
        b.metric("Market YES", f"{card['market_yes']:.1%}", help="Kalshi's opinion: this bracket's bid/ask midpoint divided by the sum of all six midpoints. Not a price.")
        c.metric("Blended YES", f"{card['blend_yes']:.1%}", help=f"(1 − {strategy.market_weight:.2f}) × model + {strategy.market_weight:.2f} × market.")
        d.metric("Blended NO", f"{card['blend_no']:.1%}", help="100% − blended YES: chance the high lands outside this bracket.")
        a, b, c, d = st.columns(4)
        a.metric(f"Executable {card['side']} price", f"${card['price']:.2f}",
                 help="What one contract costs now; it pays $1 if it wins. YES is bought at the YES ask, NO at 1 − YES bid. Never a midpoint.")
        b.metric("Edge", f"{100*card['edge']:+.1f} pp", help="Win probability minus price. The win probability is the blended probability of the side being bought.")
        c.metric("Expected value per $1", f"{card['expected_return']:+.3f}", help="Win probability ÷ price − 1: average profit per dollar staked if our probability is right.")
        d.metric("Suggested stake", f"${card['stake']:,.0f}",
                 help=f"{strategy.kelly_fraction:.2f} × Kelly × $1,000, capped at ${strategy.max_stake:.0f}. Full Kelly here is {card['kelly_full']:.1%} of the bankroll.")
        a, b, c, d = st.columns(4)
        a.metric("Win probability", f"{card['win_prob']:.1%}", help="Blended probability that this side wins. This is the probability that goes into the email.")
        b.metric("Expected profit", f"{'−' if card['expected_profit'] < 0 else '+'}${abs(card['expected_profit']):,.2f}", help="Stake × (win probability ÷ price − 1). An average over many such bets, not a guarantee.")
        c.metric("If it wins", f"+${card['payout_if_win'] - card['stake']:,.2f}", help=f"Payout ${card['payout_if_win']:,.2f} = stake ÷ price, about {card['contracts']:.0f} contracts.")
        d.metric("If it loses", f"−${card['stake']:,.0f}", help="The whole stake.")
        st.info(card["why"])
        st.caption(f"YES bid ${card['yes_bid']:.2f} · YES ask ${card['yes_ask']:.2f} · spread ${card['spread']:.2f}. "
                   f"A {card['win_prob']:.0%} win probability is not a {card['win_prob']*100:.0f}-cent price: the price is what the "
                   "market charges, the probability is what we believe.")


@st.fragment(run_every="30s")
def recommendations(snap, strategy, source, demo=False):
    """``demo`` shows what the live rule picks now, after the betting phase: no draft, no log, nothing recorded."""
    try:
        log = None if demo else data.official_log(PRIVATE)
        status = data.trade_status(snap, strategy, source, log, demo=demo)
    except DATA_ERRORS as exc:
        log, status = None, {"state":"blocked", "reasons":[str(exc)], "checks":[]}
    state = status["state"]
    if demo and snap is not None and snap.mode == "Live market":
        st.info("**Live demonstration.** The project's betting phase closed on December 19, 2026. This page still runs the same "
                "model, strategy and market checks on the current Kalshi book to show what the rule would pick right now. "
                "Nothing here is drafted, recorded or added to the ledger.")
    if state == "empty":
        st.info("NO BET · Nothing is loaded. Press **Load forecast** to read the weather guidance and the Kalshi book.")
        return
    historical = state == "replay"
    analysis = snap.analysis
    if state == "blocked":
        st.error("**NO BET — Market unavailable, closed, stale, or forecast unavailable.**\n\n" + "\n".join(f"- {r}" for r in status["reasons"]))
    elif state == "no_edge":
        st.warning("**NO BET — the market is open and the forecast is valid, but no side passes the strategy filters.**\n\n"
                   "Closest candidates:\n" + "\n".join(f"- {r}" for r in status["reasons"]))
    elif historical:
        st.info("Historical replay · research only. Prices and ranking apply to the archived decision time and cannot be traded.")
        if analysis and analysis["bet"] is None:
            st.info("NO BET · No side passed the price, spread, probability, edge and stake filters at that time.")
    if status["checks"]:
        failed = sum(not c["ok"] for c in status["checks"])
        with st.expander(f"Live-market safety checks · {len(status['checks']) - failed} of {len(status['checks'])} passed", expanded=bool(failed)):
            for check in status["checks"]:
                st.markdown(f"{'✅' if check['ok'] else '❌'} **{check['check']}** · {check['detail']}")
            st.caption("All checks must pass before a bet is shown. " + (
                "The course-rule check (window, five bets, bankroll) is left out of a demonstration." if demo else
                "The Kalshi book is read again when a draft is generated, and the draft is refused if the recommended contract or side changed."))
    if not analysis:
        if historical:
            missing_data(snap)
        source_details(snap)
        return
    card = data.recommendation(snap, strategy)
    if card and (state in ("actionable", "demo") or historical):
        recommendation_card(card, strategy, historical, demo=state == "demo")
    quoted = "" if historical else f" · {quote_caption(snap)}"
    st.caption(f"Ranking at {local_time(snap.decision)}" + (quoted.split(" · Five-minute window")[0] + "." if demo else quoted))
    strategy_caption(strategy, source)
    if log is not None and not historical:
        pace = data.pacing(log, snap.target, strategy)
        st.caption(f"Official bets recorded {pace['placed']} of {COURSE_BETS} · events left in the window including this one {pace['events_left']}.")
        if pace["must_bet"] and state != "actionable":
            st.warning("Calendar warning · the bets still to place equal the events left, so skipping this event makes five bets impossible. "
                       "The dashboard never forces a bet. Run `python -m src.daily_bet`, which applies the forced-bet rule, and review its draft.")
    with st.expander("What each number means"):
        st.markdown(GLOSSARY)

    st.subheader("All twelve candidates")
    candidates = analysis["candidates"].sort_values(["passes", "expected_log_growth", "edge"], ascending=False)
    urls = snap.markets.set_index("ticker").event_ticker.map(data.event_url)
    model_yes, market_yes = candidates.model_prob_yes, candidates.market_prob_yes
    is_yes = candidates.side.eq("YES")
    show = pd.DataFrame({"Bracket":candidates.label, "Side":candidates.side, "Qualifies":candidates.passes,
                         "Model win (%)":100*np.where(is_yes, model_yes, 1 - model_yes),
                         "Market win (%)":100*np.where(is_yes, market_yes, 1 - market_yes),
                         "Blended win (%)":100*candidates.win_prob, "Price ($)":candidates.price, "Edge (pp)":100*candidates.edge,
                         "EV per $1":candidates.expected_return, "Kelly stake ($)":candidates.stake,
                         "Expected profit ($)":candidates.expected_profit, "Expected log growth":candidates.expected_log_growth})
    show["Why"] = [
        f"Passes · {100*row['edge']:+.1f} pp edge at a ${row['spread']:.2f} spread." if row["passes"]
        else "Fails · " + "; ".join(data.filter_failures(row, strategy)) + "."
        for _, row in candidates.iterrows()]
    show["Ticker"] = candidates.ticker
    show["Kalshi"] = candidates.ticker.map(urls)
    st.dataframe(show, hide_index=True, width="stretch", column_config={
        **{name:st.column_config.NumberColumn(format=PCT) for name in ("Model win (%)", "Market win (%)", "Blended win (%)")},
        "Price ($)":st.column_config.NumberColumn(format="%.2f"), "Edge (pp)":st.column_config.NumberColumn(format="%+.1f"),
        "EV per $1":st.column_config.NumberColumn(format="%+.3f"), "Kelly stake ($)":st.column_config.NumberColumn(format="%.0f"),
        "Expected profit ($)":st.column_config.NumberColumn(format="%+.2f"), "Expected log growth":st.column_config.NumberColumn(format="%.5f"),
        "Kalshi":st.column_config.LinkColumn(display_text="Open event")})
    st.caption("Both sides of every bracket. Each row's win probability is for the side in that row (NO = 100% − YES). Edge, EV and stake use "
               "the blended win probability and the executable price. Among qualifying rows the rule takes the highest expected log growth, "
               "which weighs gain and loss at the suggested stake, so the largest edge alone does not always win. Stakes on rows that fail are shown for the arithmetic only.")
    csv_download(show.assign(target_date=snap.target.date(), source=snap.mode, decision_utc=snap.decision.isoformat()), "candidate-ranking.csv")
    if state == "actionable":
        if st.button("Generate manual email draft", type="primary"):
            try:
                draft = data.save_draft(snap, strategy, source, PRIVATE)
                st.session_state["draft_preview"] = (snap.decision.isoformat(), draft)
            except DATA_ERRORS as exc:
                st.error(f"NO BET — the draft was refused. {exc}")
    preview = st.session_state.get("draft_preview")
    if preview and preview[0] == snap.decision.isoformat():
        st.text_area("Prepared draft", preview[1], disabled=True, height=240)
        st.download_button("Download email draft", preview[1], "bet-draft.txt", "text/plain", on_click="ignore")
        st.caption("The Kalshi book was read again for this draft. Check the exact price on Kalshi and attach the screenshot before sending. "
                   "Nothing is sent or traded by this dashboard. Record the actual send time in Bet Tracker.")


def tracker(strategy):
    log = data.official_log(PRIVATE)
    cash, slots, capacity = data.bankroll(log)
    a, b, c = st.columns(3)
    a.metric("Official bets", f"{len(log)} / {COURSE_BETS}")
    b.metric("Available cash", f"${cash:,.2f}", help="Starting cash minus all stakes plus payouts on settled contracts.")
    c.metric("Remaining betting capacity", f"${capacity:,.0f}",
             help="The smaller of the unused course stake allowance and the remaining slots times $200.")
    st.progress(min(len(log)/COURSE_BETS, 1.), text=f"{slots} submission slots remaining · ${COURSE_MAX_STAKE} maximum per event")
    st.caption(f"Latest settlement {FINAL_SETTLEMENT} ET　/　Final email {FINAL_SUBMISSION} ET")
    notice = st.session_state.pop("tracker_notice", None)
    if notice:
        st.success(notice)
    if log.empty:
        st.info("The official log is empty. A draft appears here for recording after you generate it.")
    else:
        settled = log[log.result.isin(["yes", "no"]) & log.settlement_eligibility.eq("within deadline")]
        if len(settled):
            st.caption(f"Course-eligible settlements · {len(settled)}　/　Realized P&L ${settled.profit.sum():+,.2f}"
                       f"　/　Mean bet Brier {settled.brier_term.mean():.4f}")
        cols = {"bet_no":"Bet", "target_date":"Target", "market_ticker":"Contract", "question":"Resolution question",
                "contract_url":"Event", "side":"Side", "entry_price":"Entry ($)", "stake":"Stake ($)",
                "model":"Forecast model", "win_prob":"Win probability", "screenshot_ref":"Private screenshot", "email_sent_at_et":"Submitted (ET)",
                "won":"Won", "result":"Market outcome", "profit":"P&L ($)", "brier_term":"Bet Brier",
                "actual_settlement_utc":"Settlement (UTC)", "settlement_eligibility":"Course eligibility"}
        view = log[list(cols)].rename(columns=cols)
        st.dataframe(view, hide_index=True, width="stretch", column_config={
            "Event":st.column_config.LinkColumn(display_text="Open event"), "Win probability":st.column_config.NumberColumn(format="percent")})
        csv_download(view, "private-official-bet-log.csv")
        if st.button("Check public settlement results"):
            with st.spinner("Checking Kalshi settlements…"):
                data.refresh_settlements(PRIVATE)
            st.session_state.tracker_notice = "Checked the official log against the public settlement results."
            st.rerun()
    draft = data.pending_draft(PRIVATE, log)
    if draft is not None:
        st.subheader("Record a manually submitted bet")
        st.write(f"**{draft['side']} · {draft['market_ticker']}**　·　${draft['entry_price']:.4f} entry　·　"
                 f"${draft['stake']:.2f} stake　·　{draft['win_prob']:.2%} win probability")
        st.caption(draft["question"])
        # A new/replaced proposal must never inherit the previous confirmation.
        key = draft["proposed_at_utc"]
        with st.form(f"record-{key}"):
            sent = st.text_input("Actual email send time (Eastern)", placeholder="YYYY-MM-DD HH:MM:SS", key=f"sent-{key}")
            screenshot = st.file_uploader("Screenshot attached to that email", type=["jpg", "jpeg", "png"], key=f"shot-{key}")
            confirmed = st.checkbox("I manually sent this exact bet to Alessandra at the time above.", key=f"sent-confirm-{key}")
            submit = st.form_submit_button("Record submitted bet")
        if submit:
            number = data.record_submission(PRIVATE, draft, strategy, sent, confirmed, screenshot.getvalue() if screenshot else None)
            st.session_state.tracker_notice = f"Recorded official bet {number} and saved its private screenshot."
            st.rerun()


def performance():
    path = PROCESSED / "validation_scores.csv"
    if not path.is_file() or not (PROCESSED / "observed_highs.csv").is_file():
        st.info("No verified validation run is available locally. Generate the historical scores to compare the models.")
        st.code("python -m src.build_dataset --expanded\npython -m src.kalshi_history\npython -m src.validate_model --experimental", language="bash")
        return
    cases = data.verified_scores(PROCESSED)
    if cases.empty:
        st.info("No scored dates match the CLI observations and actual Kalshi bins for comparison.")
        return
    leads = sorted(cases.lead_hours.unique(), reverse=True)
    lead = st.selectbox("Forecast lead", leads, index=leads.index(24) if 24 in leads else 0,
                        format_func=lambda h: f"{h} hours")
    cases = cases[cases.lead_hours == lead]
    st.caption(f"Historical rolling validation · {cases.target_date.min():%b %d, %Y} – {cases.target_date.max():%b %d, %Y} · "
               f"{cases.target_date.nunique()} verified target days · Scores updated {updated(path)}")
    summary = summarise(cases).reset_index()[["model_name", "days", "mae", "bin_brier", "rps"]]
    summary.columns = ["Model", "Days", "MAE (°F)", "Bin Brier", "RPS (°F)"]
    st.dataframe(summary.round(4), hide_index=True, width="stretch")
    st.caption("MAE measures the average miss in degrees. Bin Brier measures squared probability error across six contracts. RPS also accounts for how far a temperature forecast misses. Lower is better for all three.")
    sample = dict(lead_hours=lead, start=cases.target_date.min().date(), end=cases.target_date.max().date(), source="CLI verified / Kalshi bins")
    csv_download(summary.assign(**sample), "model-performance.csv")
    if cases.model_name.nunique() < 2:
        st.info("Run validation with --experimental on the expanded dataset to compare empirical_gfs and lamp_obs on the same days.")
    st.subheader("Probability calibration")
    if not {"bin_probs", "bin_outcomes"}.issubset(cases):
        st.info("This validation file predates per-bin exports. Rerun src.validate_model to draw calibration for these exact cases.")
        return
    cal = data.calibration_rows(cases)
    fig, ax = axes(f"Reliability of temperature-bin forecasts  ·  {lead} h lead", 3.6)
    ax.plot([0, 1], [0, 1], linestyle="--", color="#83918d", label="Perfect calibration", lw=1)
    for name, group in cal[cal.forecast_count.gt(0)].groupby("model"):
        ax.plot(group.mean_probability, group.observed_frequency, marker="o", color=TEAL if name == "empirical_gfs" else GOLD, label=name)
    ax.set(xlim=(-.01,1.01), ylim=(-.03,1.03), xlabel="Mean predicted probability", ylabel="Observed frequency")
    ax.set_xlabel(f"Mean predicted probability\nCLI-verified days · {sample['start']} to {sample['end']}")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False)
    show_figure(fig, "model-calibration.png")
    st.caption("A point on the dashed line means the predicted probability matched the frequency of the outcome. The CSV includes the number of forecasts behind each point.")
    csv_download(cal.assign(**sample), "model-calibration.csv")

def money(value, digits=0):
    return "—" if pd.isna(value) else f"{'−' if value < 0 else '+'}${abs(value):,.{digits}f}"


def presentation(strategy, source):
    """The class presentation: question, data and model, back-test, the ten bets, and what comes next."""
    st.caption(f"Adam Bhatti and Eric Wei · ORCA E2500 · December 22, 2026 · Historical analysis frozen through {deck.FROZEN_THROUGH}")
    question, model, backtest, bets, more = st.tabs(
        ["1 · The question", "2 · Data and model", "3 · Back-test", "4 · Our ten bets", "5 · With more time"])

    with question:
        st.header("Can past forecast errors beat the price of a two-degree range?")
        st.markdown(
            "Every day Kalshi lists six contracts on the **highest temperature at Central Park**: two tails and four "
            "two-degree ranges. Exactly one pays $1. We estimate the chance of each range from weather guidance and "
            "compare it with the price a buyer would actually pay.")
        a, b, c = st.columns(3)
        a.metric("Event", "NYC daily high", help="One climate day at the Central Park station (KNYC) is one event; its six contracts are its possible outcomes.")
        b.metric("Past forecasts replayed", "394 days", help="Cold-season dates from November 1, 2023 through December 4, 2026, at five lead times.")
        c.metric("Settlement check", "364 of 364", help="Kalshi's winning range matched the range containing the NWS climate-report high on every matched historical event.")
        st.markdown(
            "**Why this market.** The same question recurs daily, one station supplies the answer, and the answer is "
            "observable, so we could score hundreds of comparable past forecasts before committing to real ones.\n\n"
            "**Where an edge could come from.** A newer short-range forecast, or a thermometer already running colder "
            "than the last bulletin, can move probability across a two-degree boundary before the quote adjusts. "
            "Traders see much of the same information, so a large disagreement is also a reason to recheck the station, "
            "the contract wording, the clock and the price.")

    with model:
        st.header("Start from the forecast, model the error that is left")
        st.markdown("**High = NBM forecast + bias + feature correction + spread-adjusted error**")
        left, right = st.columns(2)
        left.markdown(
            "**Data** (Iowa Environmental Mesonet archives and Kalshi's public API)\n"
            "- **NWS Daily Climate Report** · the official high, our target\n"
            "- **NBM** · the starting forecast and its ensemble spread\n"
            "- **GFS MOS and LAMP** · second opinions; LAMP is the short-range one\n"
            "- **Central Park hourly readings** · recent forecast errors and the high so far\n"
            "- **Kalshi quotes** · contract ranges, bid and ask, settlements")
        right.markdown(
            "**Model** (`lamp_obs`, the default since December 6)\n"
            "1. Ridge regression corrects the NBM high using the other guidance and recent station errors.\n"
            "2. The size of the remaining error scales with the ensemble spread.\n"
            "3. Its shape comes from smoothed past errors, so it can be skewed.\n"
            "4. Temperatures below the high already observed are ruled out.\n"
            "5. Summing the integer degrees in each range gives six probabilities.")
        st.subheader("Each added input improved the 12-hour forecast")
        table = deck.VALIDATION_12H
        fig, ax = axes("Mean absolute error of the forecast high, 12 hours ahead  ·  393 past days", 3.1)
        shown = table.iloc[1:]
        bars = ax.barh(np.arange(len(shown)), shown["MAE (°F)"], height=.62,
                       color=[TEAL if "lamp_obs" in name else "#81ada5" for name in shown.Model])
        ax.bar_label(bars, labels=[f"{v:.2f} °F" for v in shown["MAE (°F)"]], padding=4, color=NAVY, fontsize=9)
        ax.set_yticks(np.arange(len(shown)), shown.Model)
        ax.invert_yaxis()
        ax.grid(False)
        ax.set_xlim(0, shown["MAE (°F)"].max()*1.15)
        ax.set_xlabel("Each forecast is fitted only on earlier verified days. Seasonal climatology, not drawn, misses by 6.94 °F.", fontsize=8, color=NAVY)
        show_figure(fig, "presentation-validation-mae.png")
        st.dataframe(table, hide_index=True, width="stretch", column_config={
            "MAE (°F)":st.column_config.NumberColumn(format="%.3f"), "Bin Brier":st.column_config.NumberColumn(format="%.3f"),
            "80% interval cover (%)":st.column_config.NumberColumn(format="%.1f")})
        st.caption("MAE is the average miss in degrees. Bin Brier is the squared probability error across the six ranges. "
                   "Lower is better for both. The 80% interval should contain the high about 80% of the time.")

    with backtest:
        st.header("Better weather forecasts, but the market was still ahead")
        market = deck.MARKET_BRIER
        fig, ax = axes("Brier score against Kalshi at five decision times  ·  lower is better", 3.3)
        x = np.arange(len(market))
        for name, color, style in (("empirical_gfs", "#81ada5", "-"), ("lamp_obs", TEAL, "-"), ("Kalshi market", GOLD, "-"), ("Blend", NAVY, "--")):
            ax.plot(x, market[name], marker="o", color=color, linestyle=style, label=name, lw=1.8, ms=5)
        ax.set_xticks(x, market["Decision (EST)"])
        ax.legend(frameon=False, fontsize=8, ncols=4, loc="upper right")
        ax.set_ylim(.08, .13)
        show_figure(fig, "presentation-market-brier.png")
        st.dataframe(market, hide_index=True, width="stretch", column_config={
            name:st.column_config.NumberColumn(format="%.4f") for name in ("empirical_gfs", "lamp_obs", "Kalshi market", "Blend")})
        st.markdown(
            "- `lamp_obs` beat our first model at every decision time, and **Kalshi's prices beat both** at every decision time.\n"
            "- At 4 p.m. the day before, `lamp_obs` trailed the market by 0.0086 (95% interval 0.0032 to 0.0137).\n"
            "- A blend of model and market is statistically level with the market, so we bet on the blend and "
            "always check the price a buyer actually pays, never the midpoint.")
        st.subheader("The betting rule on past events")
        r = deck.BET_BACKTEST
        a, b, c, d = st.columns(4)
        a.metric("Simulated bets", f"{r['bets']} of {r['events']} events", help="The team's saved strategy at 16:00 on the prior day, through December 4, 2026.")
        b.metric("Realized profit", f"${r['realized']:,.0f}")
        b.caption(f"{r['roi']:.1%} on ${r['staked']:,} staked")
        c.metric("Hit rate", f"{r['hit_rate']:.1%}",
                 help="Share of simulated bets that won, against the average win probability the rule stated.")
        c.caption(f"stated {r['stated_win_prob']:.1%}")
        d.metric("Median five-bet bankroll", f"${r['median_bankroll']:,.0f}",
                 help=f"{r['replays']} overlapping five-slot replays starting from $1,000; 10th to 90th percentile ${r['p10_bankroll']:,.0f} to ${r['p90_bankroll']:,.0f}.")
        d.caption(f"{r['replays_below_start']:.0%} of replays lose money")
        st.caption(f"The 95% interval for the mean return per bet is {r['roi_interval'][0]:+.1%} to {r['roi_interval'][1]:+.1%}, which includes zero. "
                   "These results come from the same period we used to choose features and settings, so they are optimistic.")
        st.caption(f"How a bet is chosen · price both sides of all six ranges · blend model and market ({strategy.market_weight:.0%} market) · "
                   f"require {100*strategy.min_edge:.0f} points of edge, a {strategy.min_win_prob:.0%} win probability and a spread of at most "
                   f"${strategy.max_spread:.2f} · stake {strategy.kelly_fraction:.2f} × Kelly, at most ${strategy.max_stake:.0f} · settings from {source}.")

    with bets:
        st.header("Ten live bets, all NO on one two-degree range")
        results = deck.bet_results(positions.load_positions(POSITION_LOG))
        if results.empty:
            st.info("The position ledger bets/kalshi_positions.csv is empty.")
        else:
            total = deck.bet_summary(results)
            a, b, c, d = st.columns(4)
            a.metric("Settled bets won", f"{total['wins']} of {total['settled']}")
            a.caption(f"{total['open']} still open" if total["open"] else "")
            b.metric("Realized P&L", money(total["realized"]),
                     help=f"Bankroll ${total['bankroll']:,.0f} from $1,000, on the ledger's 100× reference scale.")
            b.caption(f"{total['roi']:+.1%} on ${total['stake']:,.0f} staked")
            c.metric("Expected P&L", money(total["expected"], 2),
                     help="Stake × (win probability ÷ price − 1), summed over settled bets with a saved probability.")
            c.caption(f"realized {money(total['realized_scored'])} on the same {total['scored']} bets")
            d.metric("Brier score", f"{total['brier']:.4f}",
                     help=f"Mean of (win probability − outcome)² over the {total['scored']} settled bets with a saved probability.")
            d.caption("0.25 = always saying 50%")
            done = results[results.status.eq("settled")]
            fig, ax = axes("Expected and realized P&L per bet  ·  100× reference scale", 3.1)
            x = np.arange(len(done))
            ax.bar(x - .2, done.expected_pnl.fillna(0), width=.38, color="#81ada5", label="Expected")
            ax.bar(x + .2, done.realized_pnl, width=.38, color=[TEAL if won else GOLD for won in done.won], label="Realized (win teal, loss gold)")
            ax.axhline(0, color="#83918d", lw=.8)
            ax.set_xticks(x, [f"{pd.Timestamp(day):%b %d}" for day in done.target_date])
            ax.yaxis.set_major_formatter(lambda v, _: f"{'−' if v < 0 else ''}${abs(v):.0f}")
            ax.legend(frameon=False, fontsize=8, loc="upper left")
            show_figure(fig, "presentation-bet-pnl.png")
            outcome = np.where(results.status.ne("settled"), "Open in ledger", np.where(results.won.fillna(False).astype(bool), "Win", "Loss"))
            view = pd.DataFrame({
                "Event date":[f"{pd.Timestamp(day):%b %d}" for day in results.target_date],
                "Position":results.side + " on " + results.contract,
                "Price p (¢)":100*results.price, "Win prob. q (%)":100*results.win_prob, "Stake s ($)":results.stake,
                "Expected P&L ($)":results.expected_pnl, "Official high (°F)":results.official_high, "Outcome":outcome,
                "Realized P&L ($)":results.realized_pnl, "Brier term":results.brier_term})
            st.dataframe(view, hide_index=True, width="stretch", column_config={
                "Price p (¢)":st.column_config.NumberColumn(format="%.2f"), "Win prob. q (%)":st.column_config.NumberColumn(format="%.1f"),
                "Stake s ($)":st.column_config.NumberColumn(format="%.0f"), "Expected P&L ($)":st.column_config.NumberColumn(format="%+.2f"),
                "Official high (°F)":st.column_config.NumberColumn(format="%.0f"),
                "Realized P&L ($)":st.column_config.NumberColumn(format="%+.0f"), "Brier term":st.column_config.NumberColumn(format="%.4f")})
            st.caption("Read from bets/kalshi_positions.csv each time this page is drawn. q is the blended probability that the side wins, saved at decision "
                       "time; it was not saved for December 6. Official highs are from the NWS Daily Climate Report. "
                       "No side passed the filters on December 12 to 14, and no bet was placed for December 18.")
            if total["scored"]:
                midnight = [f"{pd.Timestamp(day):%b %d} ({hour})" for day, hour in deck.MIDNIGHT_HIGHS.items()
                            if results[results.target_date.eq(day) & results.won.eq(False)].shape[0]]
                st.markdown(
                    f"- The {total['scored']} scored bets stated an average **{total['mean_win_prob']:.1%}** chance of winning and won "
                    f"**{total['hit_rate_scored']:.1%}** of the time: overconfident, as our reliability chart had warned.\n"
                    + (f"- {len(midnight)} of the losses fell on days when the high was recorded around midnight, a known weakness of the model: "
                       f"{', '.join(midnight)}.\n" if midnight else "")
                    + f"- {total['settled']} outcomes leave a lot of room for luck. This sample cannot settle whether the rule finds value at real prices.")
            csv_download(results, "presentation-bet-results.csv")

    with more:
        st.header("If we had more time")
        for number, (title, text) in enumerate(deck.MORE_TIME, 1):
            st.markdown(f"**{number} · {title}**  \n{text}")
        st.divider()
        st.subheader("What we take away")
        st.markdown(
            "An overnight thermometer reading can improve a temperature forecast and still leave very little advantage at the quoted price. "
            "We prefer `lamp_obs` because it forecast the weather better, not because it beat Kalshi.")
        st.info("**Live demonstration.** Choose **Betting Recommendations** in the sidebar and press **Load forecast** to see what the model "
                "would pick on the market that is open right now. It is a demonstration and is never recorded.")


def main():
    now = db.utc_now().tz_convert(COURSE_TIMEZONE)
    model_name = db.bet_model()
    with st.sidebar:
        st.html('<div class="kicker">Columbia University<br>ORCA E2500 · Data Science</div><div class="identity">Forecasting<br>the Future</div>')
        st.caption("Adam Bhatti & Eric Wei")
        st.divider()
        section = st.radio("Dashboard sections", SECTIONS, label_visibility="collapsed")
        st.divider()
        st.markdown("**Forecast controls**")
        st.caption(f"Betting model · {model_name}")
        mode = st.selectbox("Data source", ["Live market", "Historical replay"])
        live = mode == "Live market"
        auto = live and st.toggle("Pick the open market automatically", value=True,
                                  help="Asks Kalshi which NYC high-temperature events are open for trading and loads the nearest one "
                                       "with a usable forecast. Switch off to choose any date yourself.")
        if auto:
            manual = None
        else:
            initial = db.default_target(now) if live else now - pd.Timedelta(days=2)
            manual = st.date_input("Target date (New York)", value=initial.date(), key=f"date-{mode}")
        refresh = st.button("Load forecast", icon=":material/refresh:", type="primary", width="stretch")
        note = st.empty()
    st.html('<div class="kicker">NYC daily high temperature &nbsp;/&nbsp; Kalshi</div>')
    st.title(section)
    if section == "Final Presentation":
        presentation(*betting.load_strategy())
        return
    if not (section == "Betting Recommendations" and mode == "Live market"):  # that page carries its own, longer notice
        st.info("Project betting phase closed December 19, 2026. No new positions. Betting Recommendations still shows what the "
                "model would pick on the live market, as a demonstration that is never recorded.")
    strategy, strategy_source = betting.load_strategy()
    db.check_strategy(strategy)
    selection = (auto, manual, mode, strategy, model_name)
    if selection != st.session_state.get("selection"):
        st.session_state.selection = selection
        for key in ("snapshot", "draft_preview", "open_days"):
            st.session_state.pop(key, None)
    if refresh:
        st.session_state.pop("snapshot", None)
        st.session_state.pop("draft_preview", None)
        with st.spinner("Loading weather guidance and the market book…"):
            days = data.live_targets(db.utc_now()) if auto else [manual]
            st.session_state.open_days = days if auto else None
            for day in days:  # nearest open event first; move on only if it has no usable forecast and book
                loaded = data.load_snapshot(day, mode, strategy)
                if loaded.analysis or "snapshot" not in st.session_state:
                    st.session_state.snapshot = loaded
                if loaded.analysis:
                    break
    snap = st.session_state.get("snapshot")
    target = snap.target.date() if snap else manual if manual else db.default_target(now).date()
    if auto:
        days = st.session_state.get("open_days")
        if snap is None:
            note.caption("Press Load forecast. The nearest open Kalshi event is selected for you.")
        else:
            others = ", ".join(f"{day:%b %d}" for day in days or [] if day.date() != target)
            note.caption(f"Loaded · {pd.Timestamp(target):%a %b %d} · {db.kalshi_event_ticker(KALSHI_SERIES_TICKER, target)}"
                         + (f". Also open · {others} (switch off automatic to load it)." if others else "."))
    snap = st.session_state.get("snapshot")
    if section == SECTIONS[0]:
        overview(snap, target, now.date())
    elif section == SECTIONS[1]:
        probabilities(snap, target, mode)
    elif section == SECTIONS[2]:
        market_comparison(snap, strategy)
    elif section == SECTIONS[3]:
        recommendations(snap, strategy, strategy_source, demo=live)
    elif section == SECTIONS[4]:
        tracker(strategy)
    elif section == SECTIONS[5]:
        bet_ledger()
    else:
        performance()


def bet_ledger():
    """Project-wide record of actual Kalshi positions and their forecast context."""
    frame = positions.load_positions(POSITION_LOG)
    summary = positions.position_summary(frame)
    st.subheader("Kalshi bet ledger")
    st.caption("Executed sample frozen December 19, 2026. " + ("The final open position remains pending until verified settlement."
                                                              if summary["open_positions"] else "Every position has settled."))
    st.caption("Actual Kalshi positions used in the ORCA project dataset. Settled cashflows and open-position marks are reported separately. Course email submissions are tracked separately under Course Submission Tracker.")
    a, b, c, d, e, f = st.columns(6)
    a.metric("Total actual cost", f"${summary['cost']:.2f}")
    b.metric("Settled payouts", f"${summary['actual_payout']:.2f}")
    c.metric("Realized P&L", f"${summary['realized_pnl']:+.2f}")
    d.metric("Open market value", f"${summary['market_value']:.2f}")
    e.metric("Unrealized P&L", f"${summary['unrealized_pnl']:+.2f}")
    f.metric("Total P&L", f"${summary['total_pnl']:+.2f}")
    st.caption(
        f"{summary['positions']} recorded positions · {summary['settled_positions']} settled "
        f"({summary['wins']} wins, {summary['losses']} losses) · {summary['open_positions']} open · "
        f"{summary['settled_roi']:.1%} realized ROI · "
        f"${summary['scaled_actual_stake']:.2f} at the 100x reference scale. "
        "Open values use the last recorded snapshot, not live quotes."
    )
    if not frame.empty:
        view = frame[["target_date", "market", "side", "contract", "contract_ticker", "contracts", "avg_entry_price",
                      "cost", "scaled_actual_stake", "model_name", "model_yes_probability", "market_yes_probability",
                      "blended_no_probability", "edge_percentage_points", "expected_value_per_dollar",
                      "recommended_scaled_stake", "payout_if_right", "actual_payout", "realized_pnl",
                      "last_traded_price", "market_value", "unrealized_pnl", "displayed_return",
                      "status", "position_snapshot_at_et"]].copy()
        view = view.rename(columns={"target_date":"Target", "market":"Market", "side":"Side",
            "contract":"Contract", "contract_ticker":"Ticker", "contracts":"Contracts", "avg_entry_price":"Avg entry ($)",
            "cost":"Actual cost ($)", "scaled_actual_stake":"Scaled stake ($)", "model_name":"Model",
            "model_yes_probability":"Model YES probability", "market_yes_probability":"Market YES probability",
            "blended_no_probability":"Blended NO probability", "edge_percentage_points":"Edge (pp)",
            "expected_value_per_dollar":"EV per $1", "recommended_scaled_stake":"Recommended scaled stake ($)",
            "payout_if_right":"Payout if right ($)", "actual_payout":"Actual payout ($)",
            "realized_pnl":"Realized P&L ($)", "last_traded_price":"Last traded ($)",
            "market_value":"Open market value ($)", "unrealized_pnl":"Unrealized P&L ($)",
            "displayed_return":"Displayed return", "status":"Status",
            "position_snapshot_at_et":"Snapshot (ET)"})
        st.dataframe(view, hide_index=True, width="stretch")
        csv_download(frame, "kalshi-position-ledger.csv")
    else:
        st.info("No positions are recorded in this ledger.")
    st.info("The executed sample is frozen. Reconcile verified settlements in the existing ledger; do not append new positions.")



try:
    main()
except DATA_ERRORS as exc:
    st.error(f"This view could not complete the request. {exc}")
