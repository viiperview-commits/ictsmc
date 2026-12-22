"""Inducement (IDM) detection, following the ICT/SMC Inducement Detection coding spec.

Scope for this daily, single-timeframe dashboard:
- Profiles A (internal swing before external target), B (pullback swing before
  continuation) and C (equal highs / equal lows).
- Sweep confirmation modes: wick, wick + reclaim, sweep + displacement, sweep + BOS/CHoCH.
- A lifecycle per candidate with an append-only event ledger.

Rules the spec insists on, and how they are kept here:
- A candidate is created only at its swing's confirmation bar (pivot + right bars).
- The target is chosen at creation from what is known then, and never changed.
- A target already taken before creation means no candidate.
- Nothing is backdated: every event carries the bar on which it became knowable.
- No direction is forced: with no structural bias, no candidate is made.

Not built: evidence scoring, multi-timeframe ranges, session profiles, backtests.
OHLCV cannot show resting orders or intent; these are price-action proxies only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from engine import Params, atr, find_pivots

PROFILES = {
    "A": "Internal swing before external target",
    "B": "Pullback swing before continuation",
    "C": "Equal highs / equal lows",
}
MODES = {
    "wick": "Wick breach",
    "reclaim": "Wick + reclaim close",
    "displacement": "Sweep + displacement",
    "bos": "Sweep + BOS / CHoCH",
}
ACTIVE = ("candidate", "swept", "confirmed")
COLUMNS = [
    "id", "profile", "direction", "liquidity_side", "level", "buffer", "swing_at", "created_at",
    "range_low", "range_high", "internal", "target", "target_kind", "status", "breached_at",
    "breach_price", "confirmed_at", "confirm_by", "resolved_at", "bars_since_created",
]
EVENT_COLUMNS = ["id", "date", "event", "price", "note"]


@dataclass
class IdmParams:
    profile: str = "A"
    mode: str = "reclaim"
    confirm_bars: int = 3        # K: bars after the breach allowed for confirmation
    major_strength: int = 5      # left/right bars of the swings that anchor the dealing range
    max_age: int = 60            # bars a candidate may wait for its sweep
    horizon: int = 40            # bars after confirmation allowed to reach the target
    tick: float = 0.05           # NSE price step
    buffer_ticks: int = 1
    buffer_atr: float = 0.0      # breach buffer as a fraction of ATR (the larger buffer wins)
    eq_tol_atr: float = 0.1      # profile C: equal-level tolerance, x ATR
    eq_lookback: int = 60        # profile C: bars searched back for equal swings


# ---------- primitives (spec 6.4) ----------
def breached_sell_side(low: float, level: float, buffer: float) -> bool:
    return low < level - buffer


def breached_buy_side(high: float, level: float, buffer: float) -> bool:
    return high > level + buffer


def reclaim_sell_side(close: float, level: float) -> bool:
    return close > level


def reclaim_buy_side(close: float, level: float) -> bool:
    return close < level


def level_buffer(tick: float, ticks: int = 1, atr_value: float | None = None, atr_fraction: float = 0.0) -> float:
    tick_buffer = tick * ticks
    atr_buffer = 0.0 if atr_value is None else atr_value * atr_fraction
    return max(tick_buffer, atr_buffer)


def is_displacement(O, H, L, C, A, k: int, bull: bool, p: Params) -> bool:
    rng, a = H[k] - L[k], A[k]
    if a <= 0 or rng <= 0 or abs(C[k] - O[k]) / a < p.disp_body_atr:
        return False
    loc = (C[k] - L[k]) / rng
    return (C[k] > O[k] and loc >= 1 - p.disp_close_pct) if bull else (C[k] < O[k] and loc <= p.disp_close_pct)


# ---------- context ----------
def structural_bias(n: int, struct_events: list[dict]):
    """Bias at each bar from confirmed BOS/CHoCH, and the bar of the break that set it."""
    by_idx: dict[int, list[dict]] = {}
    for e in struct_events:
        if e["kind"] in ("BOS", "CHoCH"):
            by_idx.setdefault(e["idx"], []).append(e)
    bias, since = [None] * n, [None] * n
    cur = cur_idx = None
    for j in range(n):
        for e in by_idx.get(j, []):
            cur, cur_idx = e["dir"], j
        bias[j], since[j] = cur, cur_idx
    return bias, since


# ---------- lifecycle (spec 6.2 and 7) ----------
def track(c: dict, O, H, L, C, A, struct_dirs: dict[int, set], ip: IdmParams, p: Params) -> dict:
    """Walk forward from the bar after creation. Returns the candidate with its state and events."""
    bull = c["direction"] == "bullish"
    lv, buf, tgt, j0 = c["level"], c["buffer"], c["target"], c["created_idx"]
    n = len(C)
    state, extreme = "candidate", None
    out = {"status": "candidate", "breached_idx": None, "breach_price": None,
           "confirmed_idx": None, "confirm_by": None, "resolved_idx": None}
    ev = c["events"]

    def end(status, k, event, price, note):
        out["status"], out["resolved_idx"] = status, k
        ev.append((k, event, price, note))

    for k in range(j0 + 1, n):
        hit_target = H[k] >= tgt if bull else L[k] <= tgt
        if state == "candidate":
            breached = breached_sell_side(L[k], lv, buf) if bull else breached_buy_side(H[k], lv, buf)
            if breached and hit_target:
                end("ambiguous", k, "AMBIGUOUS", float(C[k]), "level and target taken on the same bar")
                break
            if hit_target:
                end("invalidated", k, "INVALIDATED", tgt, "target reached before the level was swept")
                break
            if not breached:
                if k - j0 >= ip.max_age:
                    end("expired", k, "EXPIRED", lv, f"not swept within {ip.max_age} bars")
                    break
                continue
            state, extreme = "swept", (L[k] if bull else H[k])
            out["status"], out["breached_idx"], out["breach_price"] = "swept", k, float(extreme)
            ev.append((k, "LEVEL_BREACHED", float(extreme), f"{'low' if bull else 'high'} beyond {lv:,.2f} + buffer"))

        if state == "swept":
            extreme = min(extreme, L[k]) if bull else max(extreme, H[k])
            out["breach_price"] = float(extreme)
            if ip.mode == "wick":
                ok, event, note = True, "SWEEP_CONFIRMED", "wick breach"
            elif ip.mode == "reclaim":
                ok = reclaim_sell_side(C[k], lv) if bull else reclaim_buy_side(C[k], lv)
                event, note = "RECLAIM_CONFIRMED", f"close back {'above' if bull else 'below'} {lv:,.2f}"
            elif ip.mode == "displacement":
                ok = is_displacement(O, H, L, C, A, k, bull, p)
                event, note = "DISPLACEMENT_CONFIRMED", f"{'bullish' if bull else 'bearish'} displacement candle"
            else:
                ok = c["direction"] in struct_dirs.get(k, set())
                event, note = "BOS_CONFIRMED", f"{c['direction']} BOS/CHoCH close"
            if ok:
                state = "confirmed"
                out.update(status="confirmed", confirmed_idx=k, confirm_by=MODES[ip.mode])
                ev.append((k, event, float(C[k]), note))
                continue
            if k - out["breached_idx"] >= ip.confirm_bars:
                end("unconfirmed", k, "UNCONFIRMED_EXPIRED", float(C[k]),
                    f"no confirmation within {ip.confirm_bars} bars of the breach")
                break
            continue

        if state == "confirmed":
            failed = L[k] < extreme if bull else H[k] > extreme
            if failed:
                end("failed", k, "FAILED", float(extreme), "price went beyond the sweep extreme")
                break
            if hit_target:
                end("target reached", k, "TARGET_REACHED", tgt, "")
                break
            if k - out["confirmed_idx"] >= ip.horizon:
                end("expired", k, "EXPIRED", float(C[k]), f"target not reached within {ip.horizon} bars")
                break
    c.update(out)
    return c


# ---------- candidate creation (spec 5 and 6.1) ----------
def _range_context(rh, rl, level):
    if rh is None or rl is None or rh["price"] <= rl["price"]:
        return None, None, False
    return float(rl["price"]), float(rh["price"]), bool(rl["price"] < level < rh["price"])


def _untaken(H, L, start: int, j: int, target: float, bull: bool) -> bool:
    """True if the target has not been traded through between start (exclusive) and j."""
    if start + 1 > j:
        return True
    return H[start + 1 : j + 1].max() < target if bull else L[start + 1 : j + 1].min() > target


def detect(df: pd.DataFrame, struct_events: list[dict], p: Params, ip: IdmParams):
    """Inducement candidates and their event ledger for the prepared bars in df."""
    O, H, L, C = (df[c].to_numpy() for c in ("Open", "High", "Low", "Close"))
    A = atr(df, p.atr_len).to_numpy()
    n, index = len(df), df.index

    bias, since = structural_bias(n, struct_events)
    struct_dirs: dict[int, set] = {}
    for e in struct_events:
        if e["kind"] in ("BOS", "CHoCH"):
            struct_dirs.setdefault(e["idx"], set()).add(e["dir"])

    minor_by_confirm: dict[int, list[dict]] = {}
    minors = find_pivots(df, p.pivot_left, p.pivot_right)
    for pv in minors:
        minor_by_confirm.setdefault(pv["confirm"], []).append(pv)
    major_by_confirm: dict[int, list[dict]] = {}
    for pv in find_pivots(df, ip.major_strength, ip.major_strength):
        major_by_confirm.setdefault(pv["confirm"], []).append(pv)

    cands: list[dict] = []
    major_high = major_low = None
    for j in range(n):
        # Swings confirmed at this bar's close are known from here on.
        for pv in major_by_confirm.get(j, []):
            if pv["kind"] == "high":
                major_high = pv
            else:
                major_low = pv

        b = bias[j]
        if b is None:   # neutral: do not force a direction
            continue
        bull = b == "bullish"
        for pv in minor_by_confirm.get(j, []):
            if pv["kind"] != ("low" if bull else "high"):
                continue   # candidates sit against the bias: sell-side lows in a bullish leg
            level = float(pv["price"])
            rl, rh, inside = _range_context(major_high, major_low, level)
            src = pv["idx"]

            if ip.profile == "A":
                if not inside:
                    continue
                tgt_pv = major_high if bull else major_low
                target, kind = float(tgt_pv["price"]), f"range {'high' if bull else 'low'} (major swing)"
                if not _untaken(H, L, tgt_pv["idx"], j, target, bull):
                    continue
            elif ip.profile == "B":
                e = since[j]
                if e is None or src <= e:
                    continue   # must form after the break, i.e. during the pullback
                target = float(H[e : j + 1].max() if bull else L[e : j + 1].min())
                kind = f"pullback {'high' if bull else 'low'}"
            else:  # C: equal highs / lows
                tol = max(ip.tick * ip.buffer_ticks, A[j] * ip.eq_tol_atr)
                peers = [q for q in minors if q["kind"] == pv["kind"] and q is not pv and q["confirm"] <= j
                         and q["idx"] >= j - ip.eq_lookback and abs(q["price"] - level) <= tol]
                if not peers:
                    continue
                cluster = peers + [pv]
                level = float(min(q["price"] for q in cluster) if bull else max(q["price"] for q in cluster))
                src = min(q["idx"] for q in cluster)
                after = slice(src + 1, j + 1)
                if (L[after].min() < level) if bull else (H[after].max() > level):
                    continue   # the pool was already taken
                rl, rh, inside = _range_context(major_high, major_low, level)
                tgt_pv = major_high if bull else major_low
                if inside and _untaken(H, L, tgt_pv["idx"], j, tgt_pv["price"], bull):
                    target, kind = float(tgt_pv["price"]), f"range {'high' if bull else 'low'} (major swing)"
                else:
                    target = float(H[src : j + 1].max() if bull else L[src : j + 1].min())
                    kind = f"{'high' if bull else 'low'} since first equal swing"
            if (target <= level) if bull else (target >= level):
                continue

            buf = level_buffer(ip.tick, ip.buffer_ticks, A[j], ip.buffer_atr)
            # The same pool is not counted twice while an earlier candidate on it is still open.
            dup = any(c["direction"] == b and abs(c["level"] - level) <= max(buf, ip.tick)
                      and (c["resolved_idx"] is None or c["resolved_idx"] > j) for c in cands)
            if dup:
                continue

            c = {
                "id": len(cands) + 1, "profile": ip.profile, "direction": b,
                "liquidity_side": "sell-side" if bull else "buy-side",
                "level": level, "buffer": float(buf), "swing_idx": src, "created_idx": j,
                "range_low": rl, "range_high": rh, "internal": inside,
                "target": target, "target_kind": kind, "events": [],
            }
            c["events"] += [
                (j, "SWING_CONFIRMED", level, f"swing {'low' if bull else 'high'} of {index[src]:%d %b %Y}"),
                (j, "CANDIDATE_CREATED", level, f"profile {ip.profile}, {b} bias, "
                                                f"{'internal' if inside else 'not inside a dealing range'}"),
                (j, "TARGET_SELECTED", target, kind),
            ]
            cands.append(track(c, O, H, L, C, A, struct_dirs, ip, p))

    def day(i):
        return index[i] if i is not None else pd.NaT

    rows, events = [], []
    for c in cands:
        rows.append({
            "id": c["id"], "profile": c["profile"], "direction": c["direction"],
            "liquidity_side": c["liquidity_side"], "level": c["level"], "buffer": c["buffer"],
            "swing_at": index[c["swing_idx"]], "created_at": index[c["created_idx"]],
            "range_low": c["range_low"], "range_high": c["range_high"], "internal": c["internal"],
            "target": c["target"], "target_kind": c["target_kind"], "status": c["status"],
            "breached_at": day(c["breached_idx"]), "breach_price": c["breach_price"],
            "confirmed_at": day(c["confirmed_idx"]), "confirm_by": c["confirm_by"],
            "resolved_at": day(c["resolved_idx"]), "bars_since_created": n - 1 - c["created_idx"],
        })
        events += [{"id": c["id"], "date": index[k], "event": e, "price": float(pr), "note": note}
                   for k, e, pr, note in c["events"]]
    return pd.DataFrame(rows, columns=COLUMNS), pd.DataFrame(events, columns=EVENT_COLUMNS)
