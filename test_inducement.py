"""Inducement tests, following section 14.1 of the IDM spec. Run with:  pytest -q"""
import numpy as np
import pandas as pd

from engine import Params, atr, detect_structure, prepare
from inducement import (IdmParams, breached_buy_side, breached_sell_side, detect, level_buffer,
                        reclaim_buy_side, reclaim_sell_side, track)


def make(rows):
    idx = pd.date_range("2025-01-01", periods=len(rows), freq="D")
    return prepare(pd.DataFrame(rows, index=idx, columns=["Open", "High", "Low", "Close"]))


def run_track(rows, ip, level=100.0, target=120.0, direction="bullish"):
    """Track a hand-made candidate created on bar 0 over the given bars."""
    df = make(rows)
    O, H, L, C = (df[c].to_numpy() for c in ("Open", "High", "Low", "Close"))
    A = atr(df, 14).to_numpy()
    c = {"direction": direction, "level": level, "buffer": 0.05, "target": target,
         "created_idx": 0, "events": []}
    return track(c, O, H, L, C, A, {}, ip, Params())


BASE = (105, 106, 104, 105)   # a quiet bar well inside the level and target


def test_buffer_uses_the_larger_of_tick_and_atr():
    assert level_buffer(0.05, 1) == 0.05
    assert level_buffer(0.05, 2, atr_value=10, atr_fraction=0.1) == 1.0
    assert level_buffer(0.05, 4, atr_value=1, atr_fraction=0.01) == 0.2


def test_sweep_directions_are_not_inverted():
    assert breached_sell_side(low=99.9, level=100, buffer=0.05)
    assert not breached_sell_side(low=99.97, level=100, buffer=0.05)   # inside the buffer
    assert breached_buy_side(high=100.1, level=100, buffer=0.05)
    assert not breached_buy_side(high=99, level=100, buffer=0.05)
    assert reclaim_sell_side(close=100.5, level=100) and not reclaim_sell_side(close=99.5, level=100)
    assert reclaim_buy_side(close=99.5, level=100) and not reclaim_buy_side(close=100.5, level=100)


def test_same_bar_reclaim_confirms_on_the_breach_bar():
    c = run_track([BASE, (101, 102, 98, 101)], IdmParams(mode="reclaim", confirm_bars=0))
    assert c["status"] == "confirmed"
    assert c["breached_idx"] == 1 and c["confirmed_idx"] == 1


def test_later_bar_reclaim_needs_k_bars():
    rows = [BASE, (101, 102, 98, 99), (99, 101.5, 98.5, 101)]   # breach, then reclaim a bar later
    assert run_track(rows, IdmParams(mode="reclaim", confirm_bars=1))["confirmed_idx"] == 2
    c = run_track(rows, IdmParams(mode="reclaim", confirm_bars=0))
    assert c["status"] == "unconfirmed" and c["confirmed_idx"] is None


def test_target_reached_before_sweep_invalidates():
    c = run_track([BASE, (105, 121, 104, 120)], IdmParams())
    assert c["status"] == "invalidated" and c["breached_idx"] is None


def test_expired_candidate_cannot_confirm_later():
    rows = [BASE, BASE, BASE, BASE, (101, 102, 98, 101)]
    c = run_track(rows, IdmParams(mode="reclaim", max_age=2))
    assert c["status"] == "expired"
    assert c["resolved_idx"] == 2 and c["confirmed_idx"] is None


def test_confirmed_candidate_fails_beyond_sweep_extreme():
    rows = [BASE, (101, 102, 98, 101), (101, 102, 97, 97.5)]
    c = run_track(rows, IdmParams(mode="reclaim"))
    assert c["status"] == "failed" and c["resolved_idx"] == 2


def test_bearish_candidate_mirrors_bullish():
    rows = [(95, 96, 94, 95), (99, 102, 98, 99)]   # wick above 100, close back below
    c = run_track(rows, IdmParams(mode="reclaim", confirm_bars=0), level=100, target=80, direction="bearish")
    assert c["status"] == "confirmed" and c["breach_price"] == 102


# A bullish CHoCH at bar 6, a pullback low at bar 10 (confirmed at bar 12),
# a sweep-and-reclaim on bar 13, and a run above the pullback high on bar 15.
PULLBACK = [
    (10, 11, 9, 10), (10, 12, 10, 11), (11, 13, 11, 12), (12, 12.5, 10.5, 11),
    (11, 12, 10, 10.5), (10.5, 12.8, 10.4, 12.5), (12.5, 14, 12.4, 13.8), (13.8, 15, 13.5, 14.8),
    (14.8, 15.5, 14, 14.2), (14.2, 14.5, 13, 13.2), (13.2, 13.5, 12.5, 12.8), (12.8, 13.8, 12.8, 13.6),
    (13.6, 14.2, 13.2, 14.0), (14.0, 14.1, 12.2, 12.9), (12.9, 14.5, 12.8, 14.4), (14.4, 15.8, 14.3, 15.6),
]


def detect_on(rows, ip):
    df, p = make(rows), Params()
    events = detect_structure(df, p)[0]
    return df, detect(df, events, p, ip)


def test_profile_b_full_lifecycle_without_backdating():
    df, (cands, ledger) = detect_on(PULLBACK, IdmParams(profile="B", mode="reclaim"))
    assert len(cands) == 1
    c = cands.iloc[0]
    d = df.index
    assert c["direction"] == "bullish" and c["level"] == 12.5
    assert c["swing_at"] == d[10]
    assert c["created_at"] == d[12]          # pivot + 2 right bars, not the pivot bar
    assert c["target"] == 15.5               # the pullback high known at creation
    assert c["breached_at"] == d[13] and c["confirmed_at"] == d[13]
    assert c["status"] == "target reached" and c["resolved_at"] == d[15]
    assert list(ledger["event"]) == ["SWING_CONFIRMED", "CANDIDATE_CREATED", "TARGET_SELECTED",
                                     "LEVEL_BREACHED", "RECLAIM_CONFIRMED", "TARGET_REACHED"]
    assert ledger["date"].is_monotonic_increasing


def test_target_is_frozen_at_creation():
    # Same bars, but the last bar runs far higher: the target must not move with it.
    rows = PULLBACK[:-1] + [(14.4, 30, 14.3, 29)]
    _, (cands, _) = detect_on(rows, IdmParams(profile="B", mode="reclaim"))
    assert cands.iloc[0]["target"] == 15.5


def test_repeated_processing_gives_identical_results():
    _, (a, ea) = detect_on(PULLBACK, IdmParams(profile="B"))
    _, (b, eb) = detect_on(PULLBACK, IdmParams(profile="B"))
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(ea, eb)


def test_no_candidate_without_structural_bias():
    rows = [(10, 11, 9, 10)] * 3 + [(10, 10.5, 8, 9), (9, 10.5, 9, 10), (10, 11, 9.5, 10.5)] * 4
    _, (cands, _) = detect_on(rows, IdmParams(profile="B"))
    assert cands.empty


def test_no_lookahead_truncating_future_does_not_change_the_past():
    rng = np.random.default_rng(7)
    n = 300
    c = 1000 + np.cumsum(rng.normal(0, 10, n))
    o = np.r_[c[0], c[:-1]]
    rows = list(zip(o, np.maximum(o, c) + 5, np.minimum(o, c) - 5, c))
    for profile in "ABC":
        ip = IdmParams(profile=profile)
        _, (full, _) = detect_on(rows, ip)
        _, (cut, _) = detect_on(rows[:200], ip)
        early = full[full["created_at"] <= cut["created_at"].max()] if not cut.empty else full.iloc[:0]
        # Every candidate known by bar 199 exists, with the same level and target, in both runs.
        key = ["swing_at", "created_at", "level", "target", "direction"]
        assert early[key].reset_index(drop=True).equals(cut[key].reset_index(drop=True))
