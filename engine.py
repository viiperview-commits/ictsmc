"""Rules-based daily SMC/ICT engine (MVP).

Design notes (from the development spec):
- Non-repainting: a pivot is used only after its right-side bars have closed.
- Definitions are simple, configurable baselines, not universal ICT rules.
- Detection is kept separate from lifecycle tracking.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

OHLC = ["Open", "High", "Low", "Close"]


@dataclass
class Params:
    pivot_left: int = 2
    pivot_right: int = 2
    atr_len: int = 14
    disp_body_atr: float = 1.5     # body / ATR needed for displacement
    disp_close_pct: float = 0.25   # close in the top/bottom 25% of the candle range
    ob_lookback: int = 5           # bars searched back for the opposing candle
    min_fvg_atr: float = 0.0       # 0 keeps every gap; e.g. 0.1 hides tiny gaps


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in OHLC if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    # Round to the paisa: adjusted prices carry tiny noise that differs between
    # downloads and would otherwise create or remove microscopic gaps.
    out = df[OHLC].astype(float).dropna().round(2)
    out.index = pd.to_datetime(out.index)
    return out.sort_index()


def atr(df: pd.DataFrame, n: int) -> pd.Series:
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n, min_periods=1).mean()


def find_pivots(df: pd.DataFrame, left: int, right: int) -> list[dict]:
    """Swing highs/lows. A pivot at bar i is only 'confirmed' at bar i+right."""
    H = df["High"].to_numpy()
    L = df["Low"].to_numpy()
    pivots = []
    for i in range(left, len(df) - right):
        wh = H[i - left : i + right + 1]
        wl = L[i - left : i + right + 1]
        if H[i] == wh.max() and np.sum(wh == H[i]) == 1:
            pivots.append({"kind": "high", "idx": i, "price": H[i], "confirm": i + right, "swept": False})
        if L[i] == wl.min() and np.sum(wl == L[i]) == 1:
            pivots.append({"kind": "low", "idx": i, "price": L[i], "confirm": i + right, "swept": False})
    return pivots


def _ev(idx: int, kind: str, direction: str, level: float) -> dict:
    return {"idx": idx, "kind": kind, "dir": direction, "level": float(level)}


def _find_ob(O, H, L, C, j: int, side: str, lookback: int) -> dict | None:
    """Last opposing candle searched backwards from the displacement bar j."""
    for k in range(j - 1, max(-1, j - lookback - 1), -1):
        opposing = C[k] < O[k] if side == "bull" else C[k] > O[k]
        if opposing:
            return {
                "family": "OB",
                "kind": "bullish OB" if side == "bull" else "bearish OB",
                "side": side,
                "start_idx": k,
                "confirm_idx": j,
                "low": float(L[k]),
                "high": float(H[k]),
            }
    return None


def detect_structure(df: pd.DataFrame, p: Params):
    """Structure events, liquidity sweeps and order blocks, bar by bar."""
    O, H, L, C = (df[c].to_numpy() for c in OHLC)
    A = atr(df, p.atr_len).to_numpy()

    by_confirm: dict[int, list[dict]] = {}
    for pv in find_pivots(df, p.pivot_left, p.pivot_right):
        by_confirm.setdefault(pv["confirm"], []).append(pv)

    events: list[dict] = []
    obs: list[dict] = []
    last_high = None  # most recent unbroken confirmed swing high
    last_low = None   # most recent unbroken confirmed swing low
    trend = None

    for j in range(len(df)):
        # 1) Use only pivots confirmed on earlier bars (no look-ahead).
        bull_struct = bear_struct = False

        if last_low is not None and not last_low["swept"] and L[j] < last_low["price"] and C[j] > last_low["price"]:
            last_low["swept"] = True
            events.append(_ev(j, "SSL sweep", "bullish", last_low["price"]))

        if last_high is not None and not last_high["swept"] and H[j] > last_high["price"] and C[j] < last_high["price"]:
            last_high["swept"] = True
            events.append(_ev(j, "BSL sweep", "bearish", last_high["price"]))

        if last_high is not None and C[j] > last_high["price"]:
            kind = "BOS" if trend == "up" else "CHoCH"
            events.append(_ev(j, kind, "bullish", last_high["price"]))
            trend = "up"
            bull_struct = True
            last_high = None

        if last_low is not None and C[j] < last_low["price"]:
            kind = "BOS" if trend == "down" else "CHoCH"
            events.append(_ev(j, kind, "bearish", last_low["price"]))
            trend = "down"
            bear_struct = True
            last_low = None

        # 2) Displacement (body/ATR filter, close near the extreme of the candle).
        rng = H[j] - L[j]
        a = A[j]
        if a > 0 and rng > 0 and abs(C[j] - O[j]) / a >= p.disp_body_atr:
            loc = (C[j] - L[j]) / rng
            if C[j] > O[j] and loc >= 1 - p.disp_close_pct and bull_struct:
                ob = _find_ob(O, H, L, C, j, "bull", p.ob_lookback)
                if ob:
                    obs.append(ob)
            elif C[j] < O[j] and loc <= p.disp_close_pct and bear_struct:
                ob = _find_ob(O, H, L, C, j, "bear", p.ob_lookback)
                if ob:
                    obs.append(ob)

        # 3) Register pivots confirmed on this bar, for use from the next bar on.
        for pv in by_confirm.get(j, []):
            if pv["kind"] == "high":
                last_high = pv
            else:
                last_low = pv

    return events, obs, trend, last_high, last_low


def find_fvgs(df: pd.DataFrame, p: Params) -> list[dict]:
    """Three-candle fair value gaps. Created only after candle 3 closes."""
    H, L = df["High"].to_numpy(), df["Low"].to_numpy()
    A = atr(df, p.atr_len).to_numpy()
    out = []
    for k in range(2, len(df)):
        min_size = p.min_fvg_atr * A[k]
        # Bullish: low of candle 3 above high of candle 1.
        lo, hi = H[k - 2], L[k]
        if hi > lo and (hi - lo) >= min_size:
            out.append({
                "family": "FVG", "kind": "bullish FVG", "side": "bull",
                "start_idx": k - 2, "confirm_idx": k,
                "low": float(lo), "high": float(hi),
            })
        # Bearish: high of candle 3 below low of candle 1.
        lo, hi = H[k], L[k - 2]
        if hi > lo and (hi - lo) >= min_size:
            out.append({
                "family": "FVG", "kind": "bearish FVG", "side": "bear",
                "start_idx": k - 2, "confirm_idx": k,
                "low": float(lo), "high": float(hi),
            })
    return out


def _ob_lifecycle(z: dict, H, L, C):
    """Returns (status, touches, end_index). Terminal states end the zone."""
    bull = z["side"] == "bull"
    lo, hi = z["low"], z["high"]
    status, touches = "fresh", 0
    for k in range(z["confirm_idx"] + 1, len(C)):
        overlaps = L[k] <= hi and H[k] >= lo
        if overlaps:
            touches += 1
        broke = C[k] < lo if bull else C[k] > hi            # close beyond far side
        mitigated = L[k] <= lo if bull else H[k] >= hi      # fully traversed
        if broke:
            return "invalidated", touches, k
        if mitigated:
            return "mitigated", touches, k
        if overlaps:
            status = "touched"
    return status, touches, None


def _fvg_lifecycle(z: dict, H, L, C):
    bull = z["side"] == "bull"
    lo, hi = z["low"], z["high"]
    mid = (lo + hi) / 2
    status, touches = "fresh", 0
    for k in range(z["confirm_idx"] + 1, len(C)):
        if bull:
            touch, ce, full = L[k] <= hi, L[k] <= mid, L[k] <= lo
        else:
            touch, ce, full = H[k] >= lo, H[k] >= mid, H[k] >= hi
        if touch:
            touches += 1
            status = "touched"
        if ce:
            status = "CE reached"
        if full:
            return "filled", touches, k
    return status, touches, None


def _zone_row(z: dict, status, touches, end_idx, index) -> dict:
    return {
        "family": z["family"],
        "kind": z["kind"],
        "side": z["side"],
        "formed_at": index[z["start_idx"]],
        "low": z["low"],
        "high": z["high"],
        "status": status,
        "touches": int(touches),
        "resolved_at": index[end_idx] if end_idx is not None else pd.NaT,
    }


def analyze(df: pd.DataFrame, params: Params | None = None, idm_params=None) -> dict:
    import inducement  # local import: inducement builds on this module

    p = params or Params()
    ip = idm_params or inducement.IdmParams()
    df = prepare(df)
    min_bars = max(p.atr_len, 3) + p.pivot_left + p.pivot_right + 5
    if len(df) < min_bars:
        raise ValueError(f"need at least {min_bars} daily bars, got {len(df)}")

    H, L, C = df["High"].to_numpy(), df["Low"].to_numpy(), df["Close"].to_numpy()
    index = df.index

    events, obs, trend, last_high, last_low = detect_structure(df, p)

    zones = []
    for ob in obs:
        status, touches, end = _ob_lifecycle(ob, H, L, C)
        zones.append(_zone_row(ob, status, touches, end, index))
    for g in find_fvgs(df, p):
        status, touches, end = _fvg_lifecycle(g, H, L, C)
        zones.append(_zone_row(g, status, touches, end, index))

    event_rows = [
        {"date": index[e["idx"]], "kind": e["kind"], "dir": e["dir"], "level": e["level"]}
        for e in events
    ]
    events_df = pd.DataFrame(event_rows, columns=["date", "kind", "dir", "level"])
    zones_df = pd.DataFrame(
        zones,
        columns=["family", "kind", "side", "formed_at", "low", "high", "status", "touches", "resolved_at"],
    )
    idm_df, idm_events = inducement.detect(df, events, p, ip)
    return {
        "idm": idm_df,
        "idm_events": idm_events,
        "idm_params": asdict(ip),
        "bars": df,
        "events": events_df,
        "zones": zones_df,
        "trend": trend or "none",
        # Most recent unbroken swings: a close beyond one is the next BOS / CHoCH.
        "swing_high": float(last_high["price"]) if last_high else None,
        "swing_low": float(last_low["price"]) if last_low else None,
        "params": asdict(p),
    }
