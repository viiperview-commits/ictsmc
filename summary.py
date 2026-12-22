"""Turns the engine output into one plain-language result. No UI code."""
from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo

import pandas as pd

ACTIVE = ("fresh", "touched", "CE reached")
IST = ZoneInfo("Asia/Kolkata")
BAR_FINAL = dt.time(16, 0)  # NSE closes 15:30; allow time for the closing price


def drop_open_bar(df: pd.DataFrame, now: dt.datetime | None = None) -> pd.DataFrame:
    """Remove today's bar while the session is still running.

    Every rule in the engine assumes closed candles, so a live bar would
    create signals that can vanish by the close.
    """
    now = (now or dt.datetime.now(IST)).astimezone(IST)
    if len(df) and pd.Timestamp(df.index[-1]).date() == now.date() and now.time() < BAR_FINAL:
        return df.iloc[:-1]
    return df


def active_zones(zones: pd.DataFrame) -> pd.DataFrame:
    return zones[zones["status"].isin(ACTIVE)]


def nearest_zone(zones: pd.DataFrame, side: str, close: float) -> dict | None:
    """Closest active zone: bullish zones sit below price, bearish zones above."""
    z = active_zones(zones)
    z = z[z["side"] == side]
    if z.empty:
        return None
    gap = (close - z["high"]) if side == "bull" else (z["low"] - close)
    gap = gap.clip(lower=0)
    row = z.loc[gap.idxmin()].to_dict()
    row["distance_pct"] = float(gap.min() / close * 100)
    # Strict: a new FVG's edge is its own third candle's extreme, so a close
    # exactly on the edge has not entered the zone.
    row["inside"] = bool(row["low"] < close < row["high"])
    return row


def summarize(res: dict) -> dict:
    close = float(res["bars"]["Close"].iloc[-1])
    trend = res["trend"]
    below = nearest_zone(res["zones"], "bull", close)
    above = nearest_zone(res["zones"], "bear", close)

    with_trend = {"up": below, "down": above}.get(trend)
    against = {"up": above, "down": below}.get(trend)
    side = {"up": "bullish", "down": "bearish"}.get(trend)
    other = {"up": "bearish", "down": "bullish"}.get(trend)

    if trend == "none":
        state, text = "No trend", "No swing has been broken in this history, so there is no trend to read."
    elif with_trend and with_trend["inside"] and against and against["inside"]:
        state, text = "Conflict", "Price is inside a bullish zone and a bearish zone at the same time."
    elif with_trend and with_trend["inside"]:
        state, text = "At zone, with trend", f"Price is inside a {side} zone that agrees with the {trend}trend."
    elif against and against["inside"]:
        state, text = "At zone, against trend", f"Price is inside a {other} zone that goes against the {trend}trend."
    elif with_trend:
        where = "below" if trend == "up" else "above"
        state = "Between zones"
        text = f"The nearest {side} zone is {with_trend['distance_pct']:.1f}% {where} the last close."
    else:
        state, text = "Between zones", f"There is no active {side} zone to watch."

    # The opposite unbroken swing: a daily close beyond it is the next CHoCH.
    flip = {"up": res["swing_low"], "down": res["swing_high"]}.get(trend)
    return {
        "close": close, "trend": trend, "state": state, "text": text,
        "below": below, "above": above, "flip": flip,
    }

MIN_RR = 2.0  # common rule of thumb, not derived from a backtest


def action_plan(s: dict) -> dict:
    """Five conditional points built only from the levels in summarize()."""
    trend, close, flip = s["trend"], s["close"], s["flip"]
    if trend == "none":
        return {"stance": "Stand aside", "points": [
            ("Now", "There is no trend yet, so there is nothing to act on."),
            ("Next", "Check again after a daily close breaks a swing high or low."),
        ]}

    up = trend == "up"
    zone, barrier = (s["below"], s["above"]) if up else (s["above"], s["below"])
    side, other = ("bullish", "bearish") if up else ("bearish", "bullish")
    beyond, against = ("above", "below") if up else ("below", "above")
    blocked = bool(barrier and barrier["inside"])

    entry = stop = target = rr = None
    if zone:
        near, stop = (zone["high"], zone["low"]) if up else (zone["low"], zone["high"])
        entry = close if zone["inside"] else near
        if barrier and not blocked:
            target = barrier["low"] if up else barrier["high"]
            rr = max(0.0, (target - entry) if up else (entry - target)) / abs(entry - stop)
    flips_first = bool(zone and flip is not None and (flip >= entry if up else flip <= entry))

    # 1) What to do now
    if blocked:
        stance, now = "Wait", f"Price is inside a {other} zone, which works against the {trend}trend."
    elif not zone:
        stance, now = "Wait", f"There is no active {side} zone to plan around."
    elif flips_first:
        stance, now = "Wait", f"The trend would flip before price reaches the {side} zone."
    elif rr is not None and rr < MIN_RR:
        stance, now = "Wait", "The possible reward is too small for the risk at these levels."
    elif zone["inside"]:
        stance, now = "Look for confirmation", f"Price is inside a {side} zone that agrees with the {trend}trend."
    else:
        stance, now = f"Wait for price to reach the {side} zone", f"It is {zone['distance_pct']:.1f}% away. Avoid chasing."
    if not up:
        now += " Avoid fresh buying while the trend is down."
    points = [("Now", now)]

    # 2) Where, and what confirms it
    if blocked:
        far = barrier["high"] if up else barrier["low"]
        points.append(("Wait for", f"A daily close {beyond} {far:,.2f}, which clears the {other} zone."))
    elif zone:
        points.append(("Wait for", f"Price in {zone['low']:,.2f} – {zone['high']:,.2f}, then a daily candle "
                                   f"closing back {beyond} {near:,.2f}."))
    else:
        points.append(("Wait for", f"A new {side} zone to form."))

    # 3) What proves the idea wrong
    points.append(("Wrong if", f"A daily close {against} {stop:,.2f}, the far side of the {side} zone."
                   if zone else "No level yet, because there is no zone."))

    # 4) Reward against risk
    if rr is not None:
        verdict = "meets" if rr >= MIN_RR else "is below"
        room = (f"First obstacle is {target:,.2f}. Reward is {rr:.1f}x the risk from {entry:,.2f}, "
                f"which {verdict} the {MIN_RR:.0f}x rule of thumb.")
    elif blocked:
        room = f"None to measure until price leaves the {other} zone."
    elif zone:
        room = f"No active {other} zone ahead, so there is no target to measure."
    else:
        room = "Nothing to measure without a zone."
    points.append(("Reward vs risk", room))

    # 5) What cancels the whole plan
    points.append(("Cancel the plan", f"A daily close {against} {flip:,.2f} flips the trend."
                   if flip is not None else "No flip level yet. Check again after the next swing forms."))
    return {"stance": stance, "points": points}
