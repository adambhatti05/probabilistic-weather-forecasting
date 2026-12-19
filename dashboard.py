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

from src import betting, daily_bet as db, dashboard_data as data, data_sources as ds, position_tracker as positions
from src.config import (BETS_DIR, COURSE_BETS, COURSE_MAX_STAKE, COURSE_TIMEZONE, FINAL_SETTLEMENT,
                        FINAL_SUBMISSION, KALSHI_SERIES_TICKER, PROCESSED_DATA_DIR)
from src.validate_model import summarise

st.set_page_config(page_title="Forecasting the Future · NYC", page_icon="🌡️", layout="wide")
ROOT = Path(__file__).resolve().parent
PROCESSED = Path(PROCESSED_DATA_DIR)
PRIVATE = Path(BETS_DIR)
POSITION_LOG = ROOT / "bets" / "kalshi_positions.csv"
SECTIONS = ("Daily Overview", "Temperature Probabilities", "Kalshi Market Comparison",
            "Betting Recommendations", "Course Submission Tracker", "Bet Tracker", "Model Performance")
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


def recommendation_card(card, strategy, historical):
    with st.container(border=True):
        st.html(f'<div class="kicker">{"Historical selection · not tradable" if historical else "Recommended bet"}</div>')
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
def recommendations(snap, strategy, source):
    try:
        log = data.official_log(PRIVATE)
        status = data.trade_status(snap, strategy, source, log)
    except DATA_ERRORS as exc:
        log, status = None, {"state":"blocked", "reasons":[str(exc)], "checks":[]}
    state = status["state"]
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
            st.caption("All checks must pass before a bet is shown. The Kalshi book is read again when a draft is generated, "
                       "and the draft is refused if the recommended contract or side changed.")
    if not analysis:
        if historical:
            missing_data(snap)
        source_details(snap)
        return
    card = data.recommendation(snap, strategy)
    if card and (state == "actionable" or historical):
        recommendation_card(card, strategy, historical)
    st.caption(f"Ranking at {local_time(snap.decision)}" + ("" if historical else f" · {quote_caption(snap)}"))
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
    st.info("Project betting phase closed December 19, 2026. No new positions; historical analysis and settlement reconciliation only.")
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
        if live:
            st.info("Live recommendations and new email drafts are closed for this project. Use Historical replay for research or Bet Tracker to review executed positions.")
        else:
            recommendations(snap, strategy, strategy_source)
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
    st.caption("Executed sample frozen December 19, 2026. The final open position remains pending until verified settlement.")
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
        st.info("No positions recorded yet. Add each executed Kalshi position here so its forecast and settlement can be evaluated in the final report.")
    with st.expander("Add an executed Kalshi bet", expanded=frame.empty):
        with st.form("add-personal-position"):
            target = st.date_input("Contract target date", value=pd.Timestamp("2026-12-06").date())
            market = st.text_input("Market question", value="Highest temperature in New York City")
            side = st.selectbox("Side", ["NO", "YES"])
            contract = st.text_input("Contract bracket", value="53° or below")
            contracts = st.number_input("Contracts", min_value=0.0001, value=0.22, step=0.01, format="%.4f")
            avg = st.number_input("Average entry price ($)", min_value=0.0001, max_value=0.9999, value=0.4373, step=0.0001, format="%.4f")
            cost = st.number_input("Actual cost ($)", min_value=0.0, value=0.10, step=0.01, format="%.2f")
            payout = st.number_input("Payout if right ($)", min_value=0.0, value=0.22, step=0.01, format="%.2f")
            actual_payout = st.number_input("Actual settlement payout ($; used only if settled)", min_value=0.0, value=0.0, step=0.01, format="%.2f")
            last = st.number_input("Last traded price ($)", min_value=0.0, max_value=1.0, value=0.41, step=0.01, format="%.2f")
            market_value = st.number_input("Open market value ($)", min_value=0.0, value=0.09, step=0.01, format="%.2f")
            displayed_return = st.text_input("Displayed return from Kalshi", value="-6%")
            status = st.selectbox("Position status", ["open", "settled"])
            position_snapshot_at = st.text_input("Position screenshot date/time (ET)", value="2026-12-06")
            model_snapshot_at = st.text_input("Forecast snapshot date/time (ET)", placeholder="Leave blank if unavailable")
            notes = st.text_input("Notes (optional)")
            model_name = st.text_input("Forecast model (leave blank if not preserved)", placeholder="lamp_obs or empirical_gfs")
            model_yes = st.text_input("Model YES probability (%)", placeholder="e.g. 31.4")
            market_yes = st.text_input("Market YES probability (%)", placeholder="e.g. 46.0")
            blended_yes = st.text_input("Blended YES probability (%)", placeholder="e.g. 38.7")
            blended_no = st.text_input("Blended NO probability (%)", placeholder="e.g. 61.3")
            edge_pp = st.text_input("Edge (percentage points)", placeholder="e.g. 6.3")
            ev = st.text_input("Expected value per $1", placeholder="e.g. 0.115")
            recommended = st.text_input("Model-recommended scaled stake ($)", placeholder="e.g. 35")
            ticker = st.text_input("Kalshi contract ticker (if known)")
            submitted = st.form_submit_button("Save executed bet")
        if submitted:
            is_settled = status == "settled"
            record = {
                "position_id": f"{target.isoformat()}-{contract}-{side}",
                "target_date": target.isoformat(), "market": market, "contract": contract,
                "side": side, "contracts": contracts, "avg_entry_price": avg, "cost": cost,
                "payout_if_right": payout, "actual_payout": actual_payout if is_settled else None,
                "realized_pnl": round(actual_payout - cost, 2) if is_settled else None,
                "last_traded_price": last if not is_settled else None,
                "market_value": market_value if not is_settled else 0.0,
                "scaled_actual_stake": round(cost * 100, 2), "bankroll_scale": 100,
                "model_name": model_name.strip(),
                "model_yes_probability": float(model_yes) / 100 if model_yes.strip() else None,
                "market_yes_probability": float(market_yes) / 100 if market_yes.strip() else None,
                "blended_yes_probability": float(blended_yes) / 100 if blended_yes.strip() else None,
                "blended_no_probability": float(blended_no) / 100 if blended_no.strip() else None,
                "edge_percentage_points": float(edge_pp) if edge_pp.strip() else None,
                "expected_value_per_dollar": float(ev) if ev.strip() else None,
                "recommended_scaled_stake": float(recommended) if recommended.strip() else None,
                "contract_ticker": ticker.strip(), "course_project_bet": True,
                "model_snapshot_at_et": model_snapshot_at.strip(), "position_snapshot_at_et": position_snapshot_at,
                "course_email_status": "not_recorded",
                "unrealized_pnl": round(market_value - cost, 2) if not is_settled else 0.0,
                "displayed_return": displayed_return, "status": status,
                "source": "Manually transcribed Kalshi position", "notes": notes,
            }
            positions.add_position(record, POSITION_LOG)
            st.success("Kalshi bet saved to the project ledger.")
            st.rerun()


try:
    main()
except DATA_ERRORS as exc:
    st.error(f"This view could not complete the request. {exc}")
