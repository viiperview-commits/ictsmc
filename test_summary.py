"""Run with:  pytest -q"""
import datetime as dt

import pandas as pd

from summary import IST, action_plan, drop_open_bar, nearest_zone, summarize


def zones(*rows):
    return pd.DataFrame(rows, columns=["side", "low", "high", "status", "kind"])


def result(close, trend, z, swing_high=None, swing_low=None):
    return {"bars": pd.DataFrame({"Close": [close]}), "trend": trend, "zones": z,
            "swing_high": swing_high, "swing_low": swing_low}


def test_live_bar_dropped_only_before_close():
    df = pd.DataFrame({"Close": [1, 2]}, index=pd.to_datetime(["2026-12-17", "2026-12-18"]))
    assert len(drop_open_bar(df, dt.datetime(2026, 12, 18, 11, 0, tzinfo=IST))) == 1
    assert len(drop_open_bar(df, dt.datetime(2026, 12, 18, 16, 5, tzinfo=IST))) == 2
    assert len(drop_open_bar(df, dt.datetime(2026, 12, 19, 11, 0, tzinfo=IST))) == 2


def test_nearest_zone_ignores_finished_zones():
    z = zones(("bull", 95, 99, "filled", "bullish FVG"), ("bull", 80, 90, "fresh", "bullish OB"))
    n = nearest_zone(z, "bull", 100)
    assert n["high"] == 90 and n["distance_pct"] == 10 and not n["inside"]
    assert nearest_zone(z, "bear", 100) is None


def test_close_on_zone_edge_is_not_inside():
    n = nearest_zone(zones(("bear", 100, 105, "fresh", "bearish FVG")), "bear", 100)
    assert not n["inside"] and n["distance_pct"] == 0


def test_states_and_flip_level():
    bull = ("bull", 95, 101, "touched", "bullish OB")
    bear = ("bear", 99, 105, "fresh", "bearish FVG")
    assert summarize(result(100, "up", zones(bull), 110, 90))["state"] == "At zone, with trend"
    assert summarize(result(100, "down", zones(bull), 110, 90))["state"] == "At zone, against trend"
    assert summarize(result(100, "up", zones(bull, bear)))["state"] == "Conflict"
    assert summarize(result(100, "up", zones(bull), 110, 90))["flip"] == 90
    assert summarize(result(100, "down", zones(bull), 110, 90))["flip"] == 110
    assert summarize(result(100, "none", zones()))["state"] == "No trend"


def plan(close, trend, z, high=None, low=None):
    p = action_plan(summarize(result(close, trend, z, high, low)))
    return p["stance"], dict(p["points"])


def test_plan_uptrend_levels_and_reward():
    z = zones(("bull", 90, 95, "fresh", "bullish OB"), ("bear", 110, 115, "fresh", "bearish OB"))
    stance, pts = plan(100, "up", z, 112, 85)
    assert stance == "Wait for price to reach the bullish zone"
    assert "below 90.00" in pts["Wrong if"] and "3.0x" in pts["Reward vs risk"]
    assert "below 85.00" in pts["Cancel the plan"] and len(pts) == 5


def test_plan_downtrend_mirrors_uptrend():
    z = zones(("bear", 105, 110, "fresh", "bearish OB"), ("bull", 85, 90, "fresh", "bullish OB"))
    stance, pts = plan(100, "down", z, 115, 88)
    assert stance == "Wait for price to reach the bearish zone"
    assert "above 110.00" in pts["Wrong if"] and "3.0x" in pts["Reward vs risk"]
    assert "above 115.00" in pts["Cancel the plan"]


def test_plan_waits_when_setup_is_poor():
    bull, near_bear = ("bull", 90, 95, "fresh", "b"), ("bear", 101, 105, "fresh", "b")
    assert plan(100, "up", zones(bull, near_bear), low=85)[0] == "Wait"               # low reward
    assert plan(100, "up", zones(bull), low=97)[0] == "Wait"                          # flips first
    assert plan(100, "up", zones(bull, ("bear", 99, 105, "fresh", "b")))[0] == "Wait"  # blocked
    assert plan(100, "up", zones())[0] == "Wait"                                      # no zone
    assert plan(100, "none", zones())[0] == "Stand aside"
    assert plan(94, "up", zones(bull), low=85)[0] == "Look for confirmation"
