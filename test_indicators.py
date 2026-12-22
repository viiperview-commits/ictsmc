"""Run with:  pytest -q"""
import numpy as np
import pandas as pd

from indicators import bollinger, consolidation_zones, ema, keltner, rma_atr, squeeze


def frame(closes, spread=1.0):
    idx = pd.date_range("2025-01-01", periods=len(closes), freq="D")
    c = pd.Series(closes, index=idx, dtype=float)
    return pd.DataFrame({"Open": c, "High": c + spread, "Low": c - spread, "Close": c})


def test_ema_is_seeded_with_sma_then_recursive():
    s = pd.Series([1, 2, 3, 4, 5, 6], dtype=float)
    e = ema(s, 3)
    assert e.iloc[:2].isna().all()
    assert e.iloc[2] == 2.0                       # SMA of 1, 2, 3
    assert e.iloc[3] == 0.5 * 4 + 0.5 * 2.0       # alpha = 2 / (3 + 1)
    assert np.isclose(e.iloc[5], 0.5 * 6 + 0.5 * (0.5 * 5 + 0.5 * 3.0))


def test_bollinger_uses_population_standard_deviation():
    s = pd.Series([1, 2, 3, 4], dtype=float)
    up, mid, lo = bollinger(s, 4, 2.0)
    sd = np.std([1, 2, 3, 4])                     # ddof = 0, as TradingView
    assert np.isclose(mid.iloc[-1], 2.5)
    assert np.isclose(up.iloc[-1], 2.5 + 2 * sd) and np.isclose(lo.iloc[-1], 2.5 - 2 * sd)


def test_wilder_atr_on_constant_range():
    df = frame([100.0] * 15, spread=1.0)          # true range is 2 on every bar
    assert np.isclose(rma_atr(df, 10).iloc[-1], 2.0)
    up, mid, lo = keltner(df, 10, 2.0)
    assert np.isclose(up.iloc[-1], 104.0) and np.isclose(lo.iloc[-1], 96.0)


def test_squeeze_needs_bb_inside_kc_on_both_sides():
    rng = np.random.default_rng(3)
    trend = np.r_[np.linspace(100, 160, 40), 160 + rng.normal(0, 0.05, 40)]
    df = frame(trend, spread=2.0)                 # wide candles, then a flat close series
    on = squeeze(df)
    assert not on.iloc[:19].any()                 # bands not defined before bar 20
    assert not on.iloc[39]                        # trending: closes spread out, BB wider than KC
    assert on.iloc[-1]                            # flat closes with wide candles: BB inside KC
    bb_up, _, bb_lo = bollinger(df["Close"])
    kc_up, _, kc_lo = keltner(df)
    expected = (bb_up < kc_up) & (bb_lo > kc_lo)
    assert (on == expected.fillna(False)).all()


def test_zones_group_consecutive_bars_and_flag_active():
    df = frame([10, 11, 12, 13, 14, 15, 16])
    on = pd.Series([False, True, True, False, False, True, True], index=df.index)
    z = consolidation_zones(df, on)
    assert len(z) == 2
    first, last = z.iloc[0], z.iloc[1]
    assert first["start"] == df.index[1] and first["end"] == df.index[2] and first["bars"] == 2
    assert first["low"] == 10 and first["high"] == 13 and first["status"] == "ended"
    assert last["status"] == "active" and last["bars"] == 2
