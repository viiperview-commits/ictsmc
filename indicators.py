"""Chart indicators: EMAs, Bollinger Bands, Keltner Channels and consolidation zones.

Formulas follow TradingView's built-ins so values match its charts:
- EMA: alpha = 2 / (n + 1), seeded with the SMA of the first n closes.
- Bollinger Bands: SMA(close, n) +/- k * population standard deviation.
- Keltner Channels: EMA(close, n) +/- k * ATR(n), ATR smoothed with Wilder's RMA.

Consolidation (a "squeeze"): upper BB < upper KC and lower BB > lower KC on a closed bar.
A zone is a run of consecutive squeeze bars, boxed from the lowest low to the highest high
of those bars. Each bar uses only data up to its own close, so nothing repaints.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EMA_LENGTHS = (7, 13, 21)
ZONE_COLUMNS = ["start", "end", "bars", "low", "high", "status"]


def _seeded(x: pd.Series, n: int, alpha: float) -> pd.Series:
    """Recursive average seeded with the SMA of the first n valid values (Pine's ema/rma)."""
    v = x.to_numpy(dtype=float)
    out = np.full(len(v), np.nan)
    valid = np.flatnonzero(~np.isnan(v))
    if len(valid) < n:
        return pd.Series(out, index=x.index)
    start = valid[0] + n - 1
    out[start] = v[valid[0] : start + 1].mean()
    for i in range(start + 1, len(v)):
        out[i] = alpha * v[i] + (1 - alpha) * out[i - 1]
    return pd.Series(out, index=x.index)


def ema(close: pd.Series, n: int) -> pd.Series:
    return _seeded(close, n, 2 / (n + 1))


def rma_atr(df: pd.DataFrame, n: int) -> pd.Series:
    prev = df["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - prev).abs(), (df["Low"] - prev).abs()], axis=1).max(axis=1)
    tr.iloc[0] = df["High"].iloc[0] - df["Low"].iloc[0]
    return _seeded(tr, n, 1 / n)


def bollinger(close: pd.Series, n: int = 20, k: float = 2.0):
    mid = close.rolling(n).mean()
    sd = close.rolling(n).std(ddof=0)
    return mid + k * sd, mid, mid - k * sd


def keltner(df: pd.DataFrame, n: int = 10, k: float = 2.0):
    mid = ema(df["Close"], n)
    rng = rma_atr(df, n)
    return mid + k * rng, mid, mid - k * rng


def squeeze(df: pd.DataFrame, bb_len=20, bb_k=2.0, kc_len=10, kc_k=2.0) -> pd.Series:
    """True on bars where the Bollinger Bands sit inside the Keltner Channel."""
    bb_up, _, bb_lo = bollinger(df["Close"], bb_len, bb_k)
    kc_up, _, kc_lo = keltner(df, kc_len, kc_k)
    return ((bb_up < kc_up) & (bb_lo > kc_lo)).fillna(False)


def consolidation_zones(df: pd.DataFrame, on: pd.Series) -> pd.DataFrame:
    """Runs of consecutive squeeze bars. The last run is 'active' if it reaches the last bar."""
    flags = on.to_numpy()
    rows, i, n = [], 0, len(flags)
    while i < n:
        if not flags[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and flags[j + 1]:
            j += 1
        rows.append({
            "start": df.index[i], "end": df.index[j], "bars": j - i + 1,
            "low": float(df["Low"].iloc[i : j + 1].min()), "high": float(df["High"].iloc[i : j + 1].max()),
            "status": "active" if j == n - 1 else "ended",
        })
        i = j + 1
    return pd.DataFrame(rows, columns=ZONE_COLUMNS)
