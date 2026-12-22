"""Run with:  pytest -q"""
import pandas as pd

from engine import Params, _fvg_lifecycle, find_fvgs, find_pivots, prepare


def make(rows):
    idx = pd.date_range("2025-01-01", periods=len(rows), freq="D")
    return pd.DataFrame(rows, index=idx, columns=["Open", "High", "Low", "Close"])


def test_bullish_fvg_detected_with_correct_bounds():
    df = make([
        (9, 10, 9, 10),
        (10, 11, 10, 11),
        (12, 14, 12, 13.5),   # low 12 is above high 10 of candle 1
    ])
    fvgs = find_fvgs(prepare(df), Params())
    bulls = [f for f in fvgs if f["side"] == "bull"]
    assert len(bulls) == 1
    assert bulls[0]["low"] == 10 and bulls[0]["high"] == 12
    assert not [f for f in fvgs if f["side"] == "bear"]


def test_no_fvg_when_candles_overlap():
    df = make([
        (9, 10, 9, 10),
        (10, 11, 9.5, 11),
        (9.8, 10.5, 9.2, 10),  # low 9.2 does not clear high 10 of candle 1
    ])
    assert find_fvgs(prepare(df), Params()) == []


def test_pivot_confirmed_only_after_right_bars():
    highs = [1, 2, 3, 9, 3, 2, 1]
    rows = [(h - 0.5, h, h - 1, h - 0.5) for h in highs]
    pivots = find_pivots(prepare(make(rows)), left=2, right=2)
    peaks = [p for p in pivots if p["kind"] == "high"]
    assert len(peaks) == 1
    assert peaks[0]["idx"] == 3
    assert peaks[0]["confirm"] == 5  # not usable before bar 5 closes


def test_bullish_fvg_becomes_filled_when_price_returns_to_far_edge():
    df = prepare(make([
        (9, 10, 9, 10),
        (10, 11, 10, 11),
        (12, 14, 12, 13.5),    # gap 10..12, created at bar 2
        (13, 13.5, 11.5, 12),  # trades into gap (touched only)
        (12, 12.5, 9.5, 10),   # trades down to 10, the far edge (filled)
    ]))
    H, L, C = df["High"].to_numpy(), df["Low"].to_numpy(), df["Close"].to_numpy()
    gap = [g for g in find_fvgs(df, Params()) if g["side"] == "bull"][0]
    status, touches, end = _fvg_lifecycle(gap, H, L, C)
    assert status == "filled"
    assert touches == 2
    assert end == 4


def test_price_noise_does_not_create_a_gap():
    df = make([(9, 10, 9, 10), (10, 11, 10, 11), (11, 12, 10.0003, 11.5)])
    assert find_fvgs(prepare(df), Params()) == []
