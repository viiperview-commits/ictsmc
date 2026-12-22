"""TradingView Lightweight Charts rendering for the dashboard.

Uses the open-source lightweight-charts library (Apache 2.0) from a CDN, embedded
with st.iframe. Zones are drawn by a small series primitive (rectangles behind the
candles); structure events are price-anchored markers. Inducement levels and
targets are drawn by a second primitive, with details on hover.
"""
import json

import pandas as pd
import streamlit as st

LWC_URL = "https://unpkg.com/lightweight-charts@5.0.8/dist/lightweight-charts.standalone.production.js"

BULL, BEAR = "#2a78d6", "#e34948"
IDM = "#d98c1f"   # inducement level and sweep marker
SQUEEZE = "#7c6a9e"   # consolidation (BB inside KC) boxes
EMA_COLORS = {7: "#0e9f8f", 13: "#8e44ad", 21: "#c0392b"}
EVENT_SHAPES = {"BOS": "circle", "CHoCH": "square", "SSL sweep": "arrowUp", "BSL sweep": "arrowDown"}


def _day(ts) -> str:
    return pd.Timestamp(ts).strftime("%Y-%m-%d")


def _payload(bars: pd.DataFrame, zones: pd.DataFrame, events: pd.DataFrame, show_struct: bool,
             idm: pd.DataFrame | None = None, squeezes: pd.DataFrame | None = None,
             emas: dict[int, pd.Series] | None = None) -> dict:
    candles = [
        {"time": _day(t), "open": float(o), "high": float(h), "low": float(l), "close": float(c)}
        for t, o, h, l, c in zip(bars.index, bars["Open"], bars["High"], bars["Low"], bars["Close"])
    ]
    last = _day(bars.index[-1])
    # Consolidation boxes first, so OB/FVG zones draw on top of them.
    rects = [
        {"from": _day(q.start), "to": _day(q.end), "open": q.status == "active",
         "low": q.low, "high": q.high, "color": SQUEEZE, "alpha": 0.12, "stroke": True, "dash": [4, 3]}
        for q in (squeezes.itertuples() if squeezes is not None else [])
    ]
    rects += [
        {
            "from": _day(z.formed_at),
            "to": _day(z.resolved_at) if pd.notna(z.resolved_at) else last,
            "open": bool(pd.isna(z.resolved_at)),
            "low": float(z.low), "high": float(z.high),
            "color": BULL if z.side == "bull" else BEAR,
            "alpha": 0.35 if z.family == "OB" else 0.15, "stroke": z.family == "OB", "dash": [],
        }
        for z in zones.itertuples()
    ]
    ema_lines = [
        {"n": n, "color": EMA_COLORS.get(n, "#888"),
         "data": [{"time": _day(t), "value": round(float(v), 2)} for t, v in s.dropna().items()]}
        for n, s in (emas or {}).items()
    ]
    markers = []
    if show_struct and not events.empty:
        for e in events.sort_values("date").itertuples():
            if e.kind not in EVENT_SHAPES:
                continue
            markers.append({
                "time": _day(e.date), "position": "atPriceMiddle", "price": float(e.level),
                "shape": EVENT_SHAPES[e.kind], "color": BULL if e.dir == "bullish" else BEAR,
                "size": 1,
            })
    struct_shown = bool(markers)
    lines = []
    for c in (idm.itertuples() if idm is not None else []):
        bull = c.direction == "bullish"
        # The level matters until it is swept; the target until the candidate resolves.
        level_end = c.breached_at if pd.notna(c.breached_at) else c.resolved_at
        tip = (f"IDM #{c.id} · profile {c.profile} · {c.direction} · {c.status}<br>"
               f"{c.liquidity_side} level {c.level:,.2f} (swing {c.swing_at:%d %b %Y}, created {c.created_at:%d %b %Y})"
               f" · target {c.target:,.2f} ({c.target_kind})")
        if pd.notna(c.breached_at):
            tip += f"<br>breached {c.breached_at:%d %b %Y} at {c.breach_price:,.2f}"
        if pd.notna(c.confirmed_at):
            tip += f" · confirmed {c.confirmed_at:%d %b %Y} by {c.confirm_by.lower()}"
        if pd.notna(c.resolved_at):
            tip += f" · {c.status} {c.resolved_at:%d %b %Y}"
        lines.append({
            "from": _day(c.swing_at), "to": _day(level_end) if pd.notna(level_end) else last,
            "tFrom": _day(c.created_at), "tTo": _day(c.resolved_at) if pd.notna(c.resolved_at) else last,
            "level": float(c.level), "target": float(c.target), "label": f"IDM {c.profile}",
            "color": BULL if bull else BEAR, "tip": tip,
        })
        if pd.notna(c.breached_at):
            markers.append({
                "time": _day(c.breached_at), "position": "belowBar" if bull else "aboveBar",
                "shape": "arrowUp" if bull else "arrowDown", "color": IDM, "text": "IDM", "size": 1,
            })
    markers.sort(key=lambda m: m["time"])
    families = sorted(set(zones["family"])) if not zones.empty else []
    return {"candles": candles, "zones": rects, "markers": markers, "families": families,
            "showStruct": struct_shown, "idm": lines, "emas": ema_lines,
            "squeeze": squeezes is not None and not squeezes.empty}


_TEMPLATE = """<!DOCTYPE html>
<html><head><meta charset="utf-8">
<script src="__LWC__"></script>
<style>
  html, body { margin: 0; padding: 0; background: transparent;
    font-family: "Source Sans Pro", -apple-system, "Segoe UI", sans-serif; }
  #legend { display: flex; flex-wrap: wrap; gap: 14px; font-size: 13px; padding: 2px 4px 8px;
    color: __TEXT__; }
  #legend span { display: inline-flex; align-items: center; gap: 6px; }
  #legend i { width: 12px; height: 12px; display: inline-block; border-radius: 2px; }
  #ohlc { font-size: 12px; color: __TEXT__; padding: 0 4px 4px; min-height: 16px;
    font-variant-numeric: tabular-nums; }
  #wrap { position: relative; }
  #chart { width: 100%; height: __CHART_H__px; }
  #idmtip { display: none; position: absolute; left: 8px; top: 8px; z-index: 5; max-width: 70%;
    font-size: 12px; line-height: 1.45; padding: 6px 8px; border-radius: 4px; pointer-events: none;
    color: __TEXT__; background: __TIPBG__; border: 1px solid __IDM__; }
  #err { color: #e34948; font-size: 14px; padding: 8px; }
</style></head>
<body>
<div id="legend"></div>
<div id="ohlc"></div>
<div id="wrap"><div id="chart"></div><div id="idmtip"></div></div>
<script>
const DATA = __DATA__;
const DARK = __DARK__;
const BULL = "__BULL__", BEAR = "__BEAR__", IDM = "__IDM__", SQUEEZE = "__SQUEEZE__";

if (typeof LightweightCharts === "undefined") {
  document.getElementById("chart").innerHTML =
    '<div id="err">Could not load TradingView Lightweight Charts (needs internet access to unpkg.com).</div>';
} else {
  const L = LightweightCharts;
  const text = DARK ? "#d1d4dc" : "#3a3a38";
  const grid = DARK ? "rgba(255,255,255,0.06)" : "rgba(0,0,0,0.06)";
  const ink = DARK ? "#b2b5be" : "#7a7a78";

  // ---------- legend ----------
  const legend = document.getElementById("legend");
  const item = (label, color, alpha) =>
    `<span><i style="background:${color};opacity:${alpha}"></i>${label}</span>`;
  let html = "";
  if (DATA.families.includes("OB"))
    html += item("Bullish order block", BULL, 0.6) + item("Bearish order block", BEAR, 0.6);
  if (DATA.families.includes("FVG"))
    html += item("Bullish FVG", BULL, 0.25) + item("Bearish FVG", BEAR, 0.25);
  if (DATA.squeeze)
    html += `<span><i style="background:${SQUEEZE};opacity:0.35;outline:1px dashed ${SQUEEZE}"></i>` +
            `Consolidation (BB inside KC)</span>`;
  for (const e of DATA.emas)
    html += `<span><i style="height:0;border-top:2px solid ${e.color};border-radius:0"></i>EMA ${e.n}</span>`;
  if (DATA.showStruct)
    html += "<span>● BOS</span><span>■ CHoCH</span><span>▲ SSL sweep</span><span>▼ BSL sweep</span>";
  if (DATA.idm.length)
    html += `<span><i style="height:0;border-top:2px dashed ${IDM};border-radius:0"></i>IDM level</span>` +
            `<span><i style="height:0;border-top:2px dotted ${text};border-radius:0"></i>IDM target</span>` +
            `<span style="color:${IDM}">▲▼ IDM sweep</span>`;
  legend.innerHTML = html;

  // ---------- chart ----------
  const el = document.getElementById("chart");
  const chart = L.createChart(el, {
    autoSize: true,
    layout: { background: { type: "solid", color: "transparent" }, textColor: text,
              attributionLogo: true },
    grid: { vertLines: { visible: false }, horzLines: { color: grid } },
    rightPriceScale: { borderVisible: false, scaleMargins: { top: 0.08, bottom: 0.08 } },
    timeScale: { borderVisible: false, rightOffset: 3, barSpacing: 6 },
    crosshair: { mode: L.CrosshairMode.Normal },
    localization: {
      priceFormatter: p => p.toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 }),
    },
  });

  const series = chart.addSeries(L.CandlestickSeries, {
    upColor: "rgba(0,0,0,0)", downColor: ink,
    borderUpColor: ink, borderDownColor: ink,
    wickUpColor: ink, wickDownColor: ink,
    priceLineVisible: false,
  });
  series.setData(DATA.candles);

  // ---------- EMAs ----------
  for (const e of DATA.emas) {
    const line = chart.addSeries(L.LineSeries, {
      color: e.color, lineWidth: 1, priceLineVisible: false, lastValueVisible: false,
      crosshairMarkerVisible: false, title: "",
    });
    line.setData(e.data);
  }

  // ---------- zone rectangles (series primitive, drawn behind candles) ----------
  class ZonesRenderer {
    constructor(rects) { this.rects = rects; }
    draw(target) {
      target.useBitmapCoordinateSpace(scope => {
        const ctx = scope.context, hr = scope.horizontalPixelRatio, vr = scope.verticalPixelRatio;
        for (const r of this.rects) {
          const x = Math.round(Math.min(r.x1, r.x2) * hr), w = Math.round(Math.abs(r.x2 - r.x1) * hr);
          const y = Math.round(Math.min(r.y1, r.y2) * vr), h = Math.max(1, Math.round(Math.abs(r.y2 - r.y1) * vr));
          ctx.globalAlpha = r.alpha;
          ctx.fillStyle = r.color;
          ctx.fillRect(x, y, w, h);
          if (r.stroke) {
            ctx.globalAlpha = 0.9;
            ctx.strokeStyle = r.color;
            ctx.lineWidth = Math.max(1, Math.round(1.5 * hr));
            ctx.setLineDash(r.dash.map(d => d * hr));
            ctx.strokeRect(x, y, w, h);
            ctx.setLineDash([]);
          }
        }
        ctx.globalAlpha = 1;
      });
    }
  }
  class ZonesView {
    constructor(src) { this.src = src; this.rects = []; }
    update() {
      const { chart, series, zones } = this.src;
      if (!chart) return;
      const ts = chart.timeScale();
      const half = ts.options().barSpacing / 2;
      this.rects = [];
      for (const z of zones) {
        const x1 = ts.timeToCoordinate(z.from), x2 = ts.timeToCoordinate(z.to);
        const y1 = series.priceToCoordinate(z.high), y2 = series.priceToCoordinate(z.low);
        if (x1 === null || x2 === null || y1 === null || y2 === null) continue;
        this.rects.push({ x1: x1 - half, x2: x2 + (z.open ? half * 3 : half), y1, y2,
                          color: z.color, alpha: z.alpha, stroke: z.stroke, dash: z.dash });
      }
    }
    renderer() { return new ZonesRenderer(this.rects); }
    zOrder() { return "bottom"; }
  }
  class ZonesPrimitive {
    constructor(zones) { this.zones = zones; this.view = new ZonesView(this); }
    attached(p) { this.chart = p.chart; this.series = p.series; p.requestUpdate(); }
    detached() { this.chart = null; this.series = null; }
    updateAllViews() { this.view.update(); }
    paneViews() { return [this.view]; }
  }
  series.attachPrimitive(new ZonesPrimitive(DATA.zones));

  // ---------- inducement: dashed level, dotted target, label ----------
  const xy = (chartRef, seriesRef, t1, t2, price) => {
    const ts = chartRef.timeScale();
    const x1 = ts.timeToCoordinate(t1), x2 = ts.timeToCoordinate(t2), y = seriesRef.priceToCoordinate(price);
    return (x1 === null || x2 === null || y === null) ? null : { x1, x2, y };
  };
  class IdmRenderer {
    constructor(segs) { this.segs = segs; }
    draw(target) {
      target.useBitmapCoordinateSpace(scope => {
        const ctx = scope.context, hr = scope.horizontalPixelRatio, vr = scope.verticalPixelRatio;
        ctx.lineWidth = Math.max(1, Math.round(1.5 * hr));
        for (const s of this.segs) {
          ctx.strokeStyle = s.color;
          ctx.setLineDash(s.dash.map(d => d * hr));
          const y = Math.round(s.y * vr) + 0.5;
          ctx.beginPath(); ctx.moveTo(s.x1 * hr, y); ctx.lineTo(s.x2 * hr, y); ctx.stroke();
          if (s.label) {
            ctx.setLineDash([]);
            ctx.fillStyle = s.color;
            ctx.font = `${Math.round(11 * vr)}px sans-serif`;
            ctx.fillText(s.label, s.x1 * hr + 2 * hr, y - 3 * vr);
          }
        }
        ctx.setLineDash([]);
      });
    }
  }
  class IdmView {
    constructor(src) { this.src = src; this.segs = []; }
    update() {
      const { chart, series } = this.src;
      if (!chart) return;
      this.segs = [];
      for (const c of DATA.idm) {
        const lv = xy(chart, series, c.from, c.to, c.level);
        if (lv) this.segs.push({ ...lv, color: IDM, dash: [5, 3], label: c.label });
        const tg = xy(chart, series, c.tFrom, c.tTo, c.target);
        if (tg) this.segs.push({ ...tg, color: text, dash: [1, 3], label: "" });
      }
    }
    renderer() { return new IdmRenderer(this.segs); }
    zOrder() { return "top"; }
  }
  class IdmPrimitive {
    constructor() { this.view = new IdmView(this); }
    attached(p) { this.chart = p.chart; this.series = p.series; p.requestUpdate(); }
    detached() { this.chart = null; this.series = null; }
    updateAllViews() { this.view.update(); }
    paneViews() { return [this.view]; }
  }
  if (DATA.idm.length) series.attachPrimitive(new IdmPrimitive());

  // ---------- structure markers ----------
  if (DATA.markers.length) L.createSeriesMarkers(series, DATA.markers);

  // ---------- OHLC readout on hover ----------
  const ohlc = document.getElementById("ohlc");
  const fmt = v => v.toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  const show = b => {
    if (!b) return;
    const chg = b.close - b.open, col = chg >= 0 ? BULL : BEAR;
    ohlc.innerHTML = `${b.time} &nbsp; O ${fmt(b.open)} &nbsp; H ${fmt(b.high)} &nbsp; L ${fmt(b.low)} &nbsp; ` +
      `C <b style="color:${col}">${fmt(b.close)}</b>`;
  };
  const lastBar = DATA.candles[DATA.candles.length - 1];
  show(lastBar);
  const tipEl = document.getElementById("idmtip");
  const idmAt = p => {
    if (!p || !p.point || p.logical === undefined) return null;
    const bar = DATA.candles[Math.round(p.logical)];
    if (!bar) return null;
    for (const c of DATA.idm) {
      const near = (price, a, b) => {
        const y = series.priceToCoordinate(price);
        return y !== null && bar.time >= a && bar.time <= b && Math.abs(y - p.point.y) <= 6;
      };
      if (near(c.level, c.from, c.to) || near(c.target, c.tFrom, c.tTo)) return c;
    }
    return null;
  };
  chart.subscribeCrosshairMove(p => {
    show(p && p.time ? p.seriesData.get(series) : lastBar);
    const c = idmAt(p);
    tipEl.innerHTML = c ? c.tip : "";
    tipEl.style.display = c ? "block" : "none";
  });

  // Open on the last ~6 months; pan/zoom for the rest.
  const n = DATA.candles.length;
  chart.timeScale().setVisibleLogicalRange({ from: Math.max(0, n - 125), to: n + 2 });
}
</script></body></html>
"""


def render(bars: pd.DataFrame, zones: pd.DataFrame, events: pd.DataFrame,
           show_struct: bool, idm: pd.DataFrame | None = None, squeezes: pd.DataFrame | None = None,
           emas: dict[int, pd.Series] | None = None, dark: bool = False, height: int = 600) -> None:
    data = json.dumps(_payload(bars, zones, events, show_struct, idm, squeezes, emas)).replace("</", "<\\/")
    html = (
        _TEMPLATE.replace("__LWC__", LWC_URL)
        .replace("__DATA__", data)
        .replace("__DARK__", "true" if dark else "false")
        .replace("__BULL__", BULL).replace("__BEAR__", BEAR).replace("__IDM__", IDM).replace("__SQUEEZE__", SQUEEZE)
        .replace("__TIPBG__", "rgba(30,32,38,0.95)" if dark else "rgba(255,255,255,0.95)")
        .replace("__TEXT__", "#d1d4dc" if dark else "#3a3a38")
        .replace("__CHART_H__", str(height))
    )
    # The page is built only from this app's own data, never from user-supplied HTML.
    # Extra room for the legend, which wraps to two or three lines on narrower screens.
    st.iframe(html, height=height + 110)
