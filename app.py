"""Streamlit dashboard: enter an NSE symbol, see daily OB/FVG zones and structure.

Run with:  streamlit run app.py
Data: Yahoo Finance via yfinance, NSE symbols with the .NS suffix (e.g. RELIANCE.NS).
For personal research only. Not investment advice.
"""
import datetime as dt

import pandas as pd
import streamlit as st
import yfinance as yf

import tv_chart
from engine import Params, analyze
from indicators import EMA_LENGTHS, consolidation_zones, ema, squeeze
from inducement import ACTIVE as IDM_ACTIVE
from inducement import MODES, PROFILES, IdmParams

IDM_STATES = ["candidate", "swept", "confirmed", "target reached", "failed",
              "unconfirmed", "expired", "invalidated", "ambiguous"]
from summary import action_plan, active_zones, drop_open_bar, summarize

st.set_page_config(page_title="Smart Money Tracker", layout="wide")


def clean_symbol(text: str) -> str:
    return text.strip().upper().removesuffix(".NS")


@st.cache_data(ttl=3600, show_spinner=False)
def load_ohlcv(symbol: str, years: int) -> pd.DataFrame:
    ticker = f"{symbol}.NS"
    end = dt.date.today() + dt.timedelta(days=1)
    start = end - dt.timedelta(days=365 * years)
    df = yf.download(
        ticker,
        start=start.isoformat(),
        end=end.isoformat(),
        interval="1d",
        auto_adjust=True,   # split/dividend adjusted O/H/L/C
        progress=False,
    )
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return drop_open_bar(df)


st.title("Smart Money Tracker")

with st.sidebar:
    symbol = st.text_input("NSE symbol", value="RELIANCE", help="e.g. RELIANCE, TCS, INFY, HDFCBANK")
    years = st.slider("History (years)", 1, 10, 3)
    st.subheader("Detection settings")
    pivot_len = st.slider("Pivot bars left/right", 1, 5, 2)
    disp = st.slider("Displacement body / ATR", 0.5, 3.0, 1.5, 0.1)
    ob_lb = st.slider("OB lookback (bars)", 1, 10, 5)
    min_fvg = st.slider("Min FVG size (x ATR)", 0.0, 0.5, 0.0, 0.05)
    st.subheader("Show")
    show_active_only = st.checkbox("Active zones only", value=True)
    show_ob = st.checkbox("Order blocks", value=True)
    show_fvg = st.checkbox("Fair value gaps", value=True)
    show_struct = st.checkbox("BOS / CHoCH / sweeps", value=True)
    show_squeeze = st.checkbox("Consolidation (BB 20,2 inside KC 10,2)", value=True,
                               help="Bars where upper BB < upper KC and lower BB > lower KC.")
    show_ema = st.checkbox("EMA 7 / 13 / 21", value=True)

    st.subheader("Inducement (IDM)")
    show_idm = st.checkbox("Show inducement", value=True)
    idm_profile = st.selectbox("Profile", list(PROFILES), format_func=lambda k: f"{k}. {PROFILES[k]}")
    idm_mode = st.selectbox("Sweep confirmation", list(MODES), index=1, format_func=MODES.get)
    idm_states = st.multiselect(
        "States on chart", IDM_STATES, default=["candidate", "swept", "confirmed", "target reached"],
        help="Invalidated, expired and unconfirmed candidates stay in the table for audit.",
    )
    with st.expander("IDM settings"):
        idm_k = st.slider("Confirm within K bars of breach", 0, 10, 3)
        idm_major = st.slider("Dealing-range swing strength (bars)", 3, 10, 5,
                              help="Left/right bars for the major swings that anchor the dealing range.")
        idm_buf = st.slider("Breach buffer (x ATR)", 0.0, 0.5, 0.0, 0.01,
                            help="The larger of this and one 0.05 tick is used.")
        idm_age = st.slider("Max bars waiting for the sweep", 10, 200, 60)
        idm_horizon = st.slider("Bars to reach target after confirmation", 5, 200, 40)
        idm_eq = st.slider("Equal highs/lows tolerance (x ATR)", 0.02, 0.5, 0.1, 0.02,
                           help="Profile C only.")

params = Params(
    pivot_left=pivot_len,
    pivot_right=pivot_len,
    disp_body_atr=disp,
    ob_lookback=ob_lb,
    min_fvg_atr=min_fvg,
)
idm_params = IdmParams(
    profile=idm_profile, mode=idm_mode, confirm_bars=idm_k, major_strength=idm_major,
    buffer_atr=idm_buf, max_age=idm_age, horizon=idm_horizon, eq_tol_atr=idm_eq,
)

raw = load_ohlcv(clean_symbol(symbol), years)
if raw.empty:
    st.error(f"No data for '{symbol}'. Check the NSE symbol, or try again later (Yahoo may rate-limit).")
    st.stop()

try:
    res = analyze(raw, params, idm_params)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

bars = res["bars"]
all_zones = res["zones"]
events = res["events"]
idm = res["idm"]
idm_events = res["idm_events"]
s = summarize(res)

# ---------- Result ----------
TREND = {"up": "▲ Uptrend", "down": "▼ Downtrend", "none": "No trend"}


def zone_text(z):
    if z is None:
        return "None", "no active zone"
    where = "price is inside" if z["inside"] else f"{z['distance_pct']:.1f}% away"
    return f"{z['low']:,.2f} – {z['high']:,.2f}", f"{z['kind']}, {z['status']}, {where}"


st.subheader(f"Result: {clean_symbol(symbol)} · {TREND[s['trend']]} · {s['state']}")
st.markdown(s["text"])

below_val, below_note = zone_text(s["below"])
above_val, above_note = zone_text(s["above"])
if s["trend"] == "none":
    flip_note = "no trend yet"
elif s["flip"] is None:
    flip_note = "no unbroken swing yet"
else:
    flip_note = f"a daily close {'below' if s['trend'] == 'up' else 'above'} this"
cards = [
    ("Last close", f"{s['close']:,.2f}", f"{bars.index[-1]:%d %b %Y}"),
    ("Bullish zone below", below_val, below_note),
    ("Bearish zone above", above_val, above_note),
    ("Trend flips at", f"{s['flip']:,.2f}" if s["flip"] is not None else "None", flip_note),
]
open_idm = idm[idm["status"].isin(IDM_ACTIVE)]
if open_idm.empty:
    cards.append(("Open inducement", "None", f"profile {idm_profile}, nothing open"))
else:
    c = open_idm.iloc[-1]   # the most recently created
    cards.append(("Open inducement", f"{c['level']:,.2f}",
                  f"{c['liquidity_side']} {c['status']}, target {c['target']:,.2f}"))
for col, (label, value, note) in zip(st.columns([2, 3, 3, 2, 2]), cards):
    with col.container(border=True):
        st.caption(label)
        st.markdown(f"#### {value}")
        st.caption(note)

# ---------- Action plan ----------
plan = action_plan(s)
with st.container(border=True):
    st.markdown(f"#### Action plan: {plan['stance']}")
    st.markdown("\n".join(f"{i}. **{label}:** {text}" for i, (label, text) in enumerate(plan["points"], 1)))
    st.caption("Built by fixed rules from the levels above. Not backtested.")

# ---------- Chart ----------
families = [f for f, on in (("OB", show_ob), ("FVG", show_fvg)) if on]
zones = active_zones(all_zones) if show_active_only else all_zones
zones = zones[zones["family"].isin(families)]

idm_on_chart = idm[idm["status"].isin(idm_states)] if show_idm else None
squeezes = consolidation_zones(bars, squeeze(bars, 20, 2.0, 10, 2.0))
emas = {n: ema(bars["Close"], n) for n in EMA_LENGTHS} if show_ema else None
tv_chart.render(bars, zones, events, show_struct, idm_on_chart,
                squeezes if show_squeeze else None, emas, dark=st.context.theme.type == "dark")
if not squeezes.empty and squeezes["status"].iloc[-1] == "active":
    q = squeezes.iloc[-1]
    st.caption(f"In consolidation for {q['bars']} bars (since {q['start']:%d %b %Y}), "
               f"range {q['low']:,.2f} – {q['high']:,.2f}.")

# ---------- Tables ----------
DATE = st.column_config.DateColumn(format="DD MMM YYYY")
PRICE = st.column_config.NumberColumn(format="%.2f")

st.subheader(f"Zones ({len(zones)})")
if zones.empty:
    st.info("No zones match the current filters. Try turning off 'Active zones only' or adjusting settings.")
else:
    st.dataframe(
        zones.sort_values("formed_at", ascending=False).drop(columns=["family", "side"]),
        hide_index=True, width="stretch",
        column_config={"formed_at": DATE, "resolved_at": DATE, "low": PRICE, "high": PRICE},
    )

st.subheader(f"Inducement scanner ({len(idm)}) · profile {idm_profile}, {MODES[idm_mode].lower()}")
if idm.empty:
    st.info("No inducement candidates under this profile. Try another profile or a longer history.")
else:
    last_close = float(bars["Close"].iloc[-1])
    scan = idm.assign(
        to_target_pct=lambda d: ((d["target"] - last_close) / last_close * 100).where(d["status"].isin(IDM_ACTIVE)),
        liquidity=lambda d: d["internal"].map({True: "internal", False: "—"}),
    )
    st.dataframe(
        scan.sort_values("created_at", ascending=False)[[
            "id", "direction", "liquidity_side", "level", "swing_at", "created_at", "liquidity",
            "target", "target_kind", "to_target_pct", "status", "breached_at", "breach_price",
            "confirmed_at", "confirm_by", "resolved_at", "bars_since_created",
        ]],
        hide_index=True, width="stretch",
        column_config={
            "swing_at": DATE, "created_at": DATE, "breached_at": DATE, "confirmed_at": DATE,
            "resolved_at": DATE, "level": PRICE, "target": PRICE, "breach_price": PRICE,
            "to_target_pct": st.column_config.NumberColumn("to target %", format="%.1f%%"),
            "bars_since_created": st.column_config.NumberColumn("age (bars)"),
        },
    )
    with st.container(border=True):
        st.markdown("#### Inducement timeline")
        labels = {
            r.id: f"#{r.id} · {r.created_at:%d %b %Y} · {r.direction} {r.level:,.2f} · {r.status}"
            for r in idm.sort_values("created_at", ascending=False).itertuples()
        }
        pick = st.selectbox("Candidate", list(labels), format_func=labels.get)
        st.dataframe(
            idm_events[idm_events["id"] == pick].drop(columns="id"), hide_index=True, width="stretch",
            column_config={"date": DATE, "price": PRICE},
        )
        st.caption("Each step is dated on the bar where it became knowable. Nothing is backdated.")

st.subheader(f"Consolidation zones ({len(squeezes)})")
if squeezes.empty:
    st.info("No bar in this history had the Bollinger Bands inside the Keltner Channel.")
else:
    st.dataframe(
        squeezes.sort_values("start", ascending=False), hide_index=True, width="stretch",
        column_config={"start": DATE, "end": DATE, "low": PRICE, "high": PRICE},
    )

st.subheader("Latest structure events")
if events.empty:
    st.info("No structure events found in this window.")
else:
    st.dataframe(
        events.sort_values("date", ascending=False).head(40), hide_index=True, width="stretch",
        column_config={"date": DATE, "level": PRICE},
    )
with st.expander("Rules in use"):
    st.markdown(
        """
- **Swing points:** a high/low confirmed only after the set number of bars on each side has closed.
- **BOS / CHoCH:** a close beyond the last unbroken swing. BOS continues the trend; CHoCH is the first break against it. The first break with no prior trend is labeled CHoCH.
- **Sweeps:** a wick through a swing and a close back inside it.
- **Displacement:** body / ATR at or above the threshold, with the close in the outer 25% of the candle.
- **Order block:** the last opposing candle within the lookback before a displacement that also breaks structure. The zone is the full high-low range of that candle.
- **FVG:** three-candle gap, created when candle 3 closes.
- **Status:** OB = fresh / touched / mitigated (full traversal) / invalidated (close beyond far side). FVG = fresh / touched / CE reached / filled.
- **Trend flips at:** the latest unbroken swing on the other side; a daily close beyond it is the next CHoCH.
- **Closed candles only:** today's bar is left out until 16:00 IST.
- ATR is a simple moving average of true range, not Wilder's smoothing.

**Consolidation and EMAs** (TradingView formulas)
- **Bollinger Bands (20, 2):** SMA(20) of close ± 2 × population standard deviation.
- **Keltner Channel (10, 2):** EMA(10) of close ± 2 × ATR(10), ATR smoothed with Wilder's method.
- **Consolidation zone:** consecutive bars where upper BB < upper KC and lower BB > lower KC. The box spans the lowest low to the highest high of those bars. A zone still running on the last bar is "active".
- **EMA 7 / 13 / 21:** exponential moving averages of the close, each seeded with a simple average of its first bars.

**Inducement (IDM)**, after the ICT/SMC Inducement Detection spec. These are price-action proxies; the data cannot show resting orders or intent.
- **Direction:** comes from the last BOS/CHoCH. In a bullish leg, candidates are minor swing lows (sell-side liquidity); in a bearish leg, minor swing highs. With no trend, no candidate is made.
- **Dealing range:** the latest confirmed major swing high and low (strength set in IDM settings).
- **Profile A:** a minor swing strictly inside the dealing range. Target: the range boundary in the trend direction.
- **Profile B:** a minor swing formed after the latest with-trend break (a pullback swing). Target: the pullback's starting extreme.
- **Profile C:** two or more minor swings within the tolerance, still untaken. Level: the cluster's extreme. Target: the range boundary if the cluster is inside the range, else the extreme since the first swing.
- **Creation:** at the swing's confirmation bar. The target is fixed then and never changed. If the target was already taken, no candidate is made. A pool is not counted twice while an earlier candidate on it is open.
- **Breach:** a wick beyond the level by more than the buffer (the larger of one 0.05 tick and the ATR fraction).
- **Confirmation (within K bars of the breach):** wick = the breach itself; reclaim = a close back across the level; displacement = a displacement candle in the expected direction; BOS = a BOS/CHoCH close in the expected direction.
- **States:** candidate → swept → confirmed → target reached / failed (price beyond the sweep extreme) / expired (horizon passed). Ends early as invalidated (target reached before the sweep), expired (not swept in time), unconfirmed (no confirmation in K bars), or ambiguous (level and target taken on one bar).
- **Not built:** evidence scoring, multi-timeframe ranges, session profiles and backtests.
        """
    )

st.caption("Educational research tool. Patterns do not guarantee outcomes. Verify before acting.")
