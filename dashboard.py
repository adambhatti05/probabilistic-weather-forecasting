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

from src import betting, daily_bet as db, dashboard_data as data, data_sources as ds
from src.config import (BETS_DIR, COURSE_BETS, COURSE_MAX_STAKE, COURSE_TIMEZONE, FINAL_SETTLEMENT,
                        FINAL_SUBMISSION, KALSHI_SERIES_TICKER, PROCESSED_DATA_DIR)
from src.validate_model import summarise

st.set_page_config(page_title="Forecasting the Future · NYC", page_icon="🌡️", layout="wide")
ROOT = Path(__file__).resolve().parent
PROCESSED = Path(PROCESSED_DATA_DIR)
PRIVATE = Path(BETS_DIR)
SECTIONS = ("Daily Overview", "Temperature Probabilities", "Kalshi Market Comparison",
            "Betting Recommendations", "Bet Tracker", "Model Performance")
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


@st.fragment(run_every="30s")
def market_comparison(snap):
    if not snap or snap.markets.empty:
        st.info("Load an event to view its six contracts and executable prices.")
        source_details(snap)
        return
    m = snap.markets.sort_values("low_f").reset_index(drop=True)
    analysis = snap.analysis
    yes = analysis["candidates"].query("side == 'YES'").set_index("ticker") if analysis else None
    no = analysis["candidates"].query("side == 'NO'").set_index("ticker") if analysis else None
    hist = snap.mode == "Historical replay"
    source_details(snap)
    st.caption("Historical candle prices at the archived decision." if hist else quote_caption(snap))
    book = pd.DataFrame({"Bin":m.label, "YES bid ($)":m.yes_bid, "YES ask ($)":m.yes_ask,
                         "NO price ($)":m.ticker.map(no.price) if analysis else 1 - m.yes_bid,
                         "Midpoint ($)":(m.yes_bid + m.yes_ask)/2,
                         "Market implied (%)":100*betting.market_implied_probabilities(m.yes_bid, m.yes_ask)})
    if analysis:
        book["Model YES (%)"] = 100*m.ticker.map(yes.model_prob_yes)
        book["YES edge (pp)"] = 100*m.ticker.map(yes.edge)
        book["YES EV ($ per $1)"] = m.ticker.map(yes.expected_return)
    book["Quote time (ET)"] = m.quote_at_utc.map(local_time)
    st.dataframe(book.round(4), hide_index=True, width="stretch")
    st.caption("The midpoint is halfway between the YES bid and ask. Market-implied probabilities rescale all six midpoints to sum to 100%. Edge and EV use the blended probability and the cost to enter.")
    st.subheader("Contract questions")
    event = m.event_ticker.iloc[0]
    event_url = db.contract_url(KALSHI_SERIES_TICKER, event)
    endpoint = "historical/markets" if hist else "markets"
    contract_links = m.ticker.map(lambda ticker: f"{ds.KALSHI_BASE}/{endpoint}/{quote(ticker, safe='')}")
    for row in m.itertuples():
        with st.expander(f"{row.label}　·　{row.ticker}"):
            st.write(row.title)
            st.write(f"YES outcome · {row.label}")
            st.write(row.rules_primary)
            st.markdown(f"[Open Kalshi event]({event_url})　·　[Public contract details]({contract_links.iloc[row.Index]})")
    book["Ticker"], book["Question"], book["Rules"], book["Event URL"] = m.ticker, m.title, m.rules_primary, event_url
    book["Contract details URL"] = contract_links
    csv_download(book.assign(source=snap.mode, decision_utc=snap.decision.isoformat()), "kalshi-market-comparison.csv")


def quote_caption(snap):
    stamp = pd.to_datetime(snap.markets.quote_at_utc, utc=True).min()
    age = db.utc_now() - stamp
    fresh = pd.Timedelta(0) <= age <= db.QUOTE_LIFETIME
    return f"{'Fresh' if fresh else 'Expired'} at last check · Oldest quote {local_time(stamp)} · Five-minute draft window."


@st.fragment(run_every="30s")
def recommendations(snap, strategy, source):
    if not snap or not snap.analysis:
        st.info("NO BET · A fitted forecast and a valid six-contract book are required.")
        source_details(snap)
        return
    analysis = snap.analysis
    historical = snap.mode == "Historical replay"
    candidates = analysis["candidates"].sort_values(["passes", "expected_log_growth", "edge"], ascending=False)
    allowed = False
    if historical:
        st.info("Historical replay · The prices and ranking below apply only to the archived decision.")
    elif analysis["bet"] is not None:
        try:
            data.checked_proposal(snap, strategy, source, data.official_log(PRIVATE))
            allowed = True
        except DATA_ERRORS as exc:
            st.warning(f"NO BET · {exc}")
    st.caption(f"Ranking at {local_time(snap.decision)}" + ("" if historical else f" · {quote_caption(snap)}"))
    if analysis["bet"] is None:
        st.info("NO BET · No side passed the price, spread, probability, edge and stake filters.")
    elif allowed or historical:
        best = analysis["bet"]
        st.subheader(f"{'Historical selection' if historical else 'Top qualifying opportunity'} · {best.side} {best.label}")
        a, b, c = st.columns(3)
        a.metric("Win probability", f"{best.win_prob:.2%}")
        b.metric("Executable price", f"${best.price:.4f}")
        c.metric("Suggested stake", f"${best.stake:,.0f}")
    show = pd.DataFrame({"Bin":candidates.label, "Side":candidates.side, "Qualifies at snapshot":candidates.passes,
                         "Win (%)":100*candidates.win_prob, "Price ($)":candidates.price, "Edge (pp)":100*candidates.edge,
                         "EV ($ per $1)":candidates.expected_return, "Kelly stake ($)":candidates.stake,
                         "EV at stake ($)":candidates.expected_profit, "Expected log growth":candidates.expected_log_growth})
    show["Ranking explanation"] = [
        (f"Passes · {row.edge:+.1%} edge at a {row.spread:.1%} spread; log growth {row.expected_log_growth:.5f}."
         if row.passes else "Quote fails a trading filter." if not row.tradeable
         else "Quote is tradeable; this side falls short of a strategy threshold.")
        for row in candidates.itertuples()
    ]
    st.dataframe(show.round(5), hide_index=True, width="stretch")
    st.caption("Passing sides rank by expected log growth, which weighs the upside and downside at the suggested stake. A larger edge alone can still rank lower. Stakes on screened-out rows show the sizing calculation only.")
    csv_download(show.assign(ticker=candidates.ticker, target_date=snap.target.date(), source=snap.mode, decision_utc=snap.decision.isoformat()), "candidate-ranking.csv")
    if allowed:
        if st.button("Generate manual email draft", type="primary"):
            try:
                draft = data.save_draft(snap, strategy, source, PRIVATE)
                st.session_state["draft_preview"] = (snap.decision.isoformat(), draft)
            except DATA_ERRORS as exc:
                st.error(str(exc))
    preview = st.session_state.get("draft_preview")
    if preview and preview[0] == snap.decision.isoformat():
        st.text_area("Prepared draft", preview[1], disabled=True, height=240)
        st.download_button("Download email draft", preview[1], "bet-draft.txt", "text/plain", on_click="ignore")
        st.caption("Check the exact price and attach the screenshot before sending. Record the actual send time in Bet Tracker.")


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
        initial = db.default_target(now) if mode == "Live market" else now - pd.Timedelta(days=2)
        target = st.date_input("Target date (New York)", value=initial.date(), key=f"date-{mode}")
        refresh = st.button("Load forecast", icon=":material/refresh:", type="primary", width="stretch")
    st.html('<div class="kicker">NYC daily high temperature &nbsp;/&nbsp; Kalshi</div>')
    st.title(section)
    strategy, strategy_source = betting.load_strategy()
    db.check_strategy(strategy)
    selection = (target, mode, strategy, model_name)
    if selection != st.session_state.get("selection"):
        st.session_state.selection = selection
        st.session_state.pop("snapshot", None)
        st.session_state.pop("draft_preview", None)
    if refresh:
        st.session_state.pop("snapshot", None)
        st.session_state.pop("draft_preview", None)
        with st.spinner("Loading weather guidance and the market book…"):
            st.session_state.snapshot = data.load_snapshot(target, mode, strategy)
    snap = st.session_state.get("snapshot")
    if section == SECTIONS[0]:
        overview(snap, target, now.date())
    elif section == SECTIONS[1]:
        probabilities(snap, target, mode)
    elif section == SECTIONS[2]:
        market_comparison(snap)
    elif section == SECTIONS[3]:
        recommendations(snap, strategy, strategy_source)
    elif section == SECTIONS[4]:
        tracker(strategy)
    else:
        performance()


try:
    main()
except DATA_ERRORS as exc:
    st.error(f"This view could not complete the request. {exc}")
