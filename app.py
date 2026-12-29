"""Stock Scanner — Streamlit UI.

Run locally:  streamlit run app.py
"""
from __future__ import annotations

import io
import json
import re
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from plotly.subplots import make_subplots

from scanner import load_config, load_file, run_scans
from scanner.filters import SHOW_OPTIONS, apply_ema_filters, tickers_csv
from scanner.indicators import (add_indicators, avg_volume_columns, default_rvol_baseline,
                                volume_color_basis)

ROOT = Path(__file__).parent
SCANS_PATH = ROOT / "config" / "scans.yaml"

st.set_page_config(page_title="Stock Scanner", page_icon="📈", layout="wide")


# ---------- helpers ----------
@st.cache_data(show_spinner=False)

def _copy_button(text: str, count: int) -> None:
    """One button that copies the tickers to the clipboard without showing them."""
    payload = json.dumps(text)
    components.html(f"""
<button id="b" style="font:600 16px sans-serif;padding:10px 18px;border:0;border-radius:8px;
  background:#ff4b4b;color:#fff;cursor:pointer">📋 Copy {count} tickers (NSE:)</button>
<span id="m" style="font:14px sans-serif;margin-left:10px;color:#2e7d32"></span>
<script>
const t = {payload}, b = document.getElementById("b"), m = document.getElementById("m");
function fallback() {{
  const a = document.createElement("textarea"); a.value = t; document.body.appendChild(a);
  a.select(); const ok = document.execCommand("copy"); a.remove(); return ok;
}}
b.onclick = async () => {{
  let ok = false;
  try {{ await navigator.clipboard.writeText(t); ok = true; }} catch (e) {{ ok = fallback(); }}
  m.textContent = ok ? "✓ Copied" : "Copy blocked by browser";
  m.style.color = ok ? "#2e7d32" : "#c62828";
}};
</script>""", height=56)

def _load(file_bytes: bytes, filename: str, sheet):
    return load_file(io.BytesIO(file_bytes), filename=filename, sheet=sheet)


def _excel_bytes(sheets: dict) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name[:31], index=False)
    return buf.getvalue()


def _price_chart(hist: pd.DataFrame, symbol: str, params: dict) -> go.Figure:
    g = add_indicators(hist[hist["symbol"] == symbol].sort_values("date"), params)
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.6, 0.2, 0.2],
                        vertical_spacing=0.03)
    if {"open", "high", "low"}.issubset(g.columns):
        fig.add_trace(go.Candlestick(x=g["date"], open=g["open"], high=g["high"], low=g["low"],
                                     close=g["close"], name="Price"), row=1, col=1)
    else:
        fig.add_trace(go.Scatter(x=g["date"], y=g["close"], name="Close"), row=1, col=1)
    for n in (10, 20, 25):
        fig.add_trace(go.Scatter(x=g["date"], y=g[f"ema_{n}"], name=f"EMA {n}",
                                 line=dict(width=1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=g["date"], y=g["sma_200"], name="SMA 200",
                             line=dict(width=1, dash="dot")), row=1, col=1)
    if "volume" in g:
        fig.add_trace(go.Bar(x=g["date"], y=g["volume"], name="Volume", marker_color="#888"),
                      row=2, col=1)
    fig.add_trace(go.Scatter(x=g["date"], y=g["rsi_14"], name="RSI 14"), row=3, col=1)
    for lvl in (30, 70):
        fig.add_hline(y=lvl, line_dash="dot", line_color="gray", row=3, col=1)
    fig.update_layout(height=650, xaxis_rangeslider_visible=False, margin=dict(t=30, b=10),
                      legend=dict(orientation="h", y=1.05))
    return fig


# ---------- sidebar ----------
st.sidebar.title("📈 Stock Scanner")
uploaded = st.sidebar.file_uploader("Upload Excel / CSV", type=["xlsx", "xls", "csv"])

sheet = 0
if uploaded is not None and not uploaded.name.lower().endswith(".csv"):
    sheets = pd.ExcelFile(io.BytesIO(uploaded.getvalue())).sheet_names
    if len(sheets) > 1:
        sheet = st.sidebar.selectbox("Sheet", sheets)

try:
    all_scans, params = load_config(SCANS_PATH)
except Exception as e:  # bad YAML should not kill the app
    st.error(f"Could not read {SCANS_PATH.name}: {e}")
    st.stop()

TEMPLATE = pd.DataFrame({
    "Symbol": ["RELIANCE", "TCS"], "Close": [1432.80, 3418.60],
    "EMA 10": [1428.10, 3390.20], "EMA 20": [1426.95, 3402.75], "EMA 25": [1426.40, 3409.10],
    "Change %": [0.52, -0.31], "Volume": [8452310, 2105330], "Avg Volume 20": [7100000, 2450000],
    "Sector": ["Energy", "IT"],
})

# ---------- main ----------
if uploaded is None:
    st.title("Stock Scanner")
    st.markdown(
        """
Upload an Excel or CSV file in the sidebar to start.

### 🎯 EMA Collision Scanner — one row per stock (recommended)
| Column | Required | Notes |
|---|---|---|
| **Symbol** | ✅ | `RELIANCE`, `NSE:RELIANCE` or `RELIANCE.NS` all work |
| **Close** | ✅ | Latest close / LTP |
| **EMA 10, EMA 20, EMA 25** | ✅ | Daily EMAs of close for the same day |
| **Change %** | for "Today's change" | Or give **Prev Close** and it is calculated |
| **Relative Volume, 1 day** | for "Relative Volume" | Used as-is (recommended). Fallback: Volume + Avg Volume column |
| Sector | optional | Enables the sector filter |

**TradingView Stock Screener export works as-is** — add columns *EMA (10, 20, 25)*,
*Price change % 1D*, *Relative Volume 1D* and export (after market close).
Rows with a missing EMA are shown as blank signals rather than guessed.
"""
    )
    st.download_button("⬇️ Download Excel template", _excel_bytes({"Stocks": TEMPLATE}),
                       file_name="ema_collision_template.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    st.markdown(
        """
---
**Alternative:** price history (one row per stock per day: `Symbol, Date, Close, Volume`,
200+ days) — the app calculates the EMAs itself.

**Supported layouts**
- **Price history** — one row per stock per day: `Symbol, Date, Open, High, Low, Close, Volume`
  → technical scans (RSI, moving averages, MACD, breakouts, volume spikes)
- **Snapshot** — one row per stock: `Symbol, Close, PE, PB, ROE, Debt_to_Equity, ...`
  → fundamental scans (value, quality, debt, dividends)

Column names are matched flexibly (e.g. `Ticker`, `LTP`, `Vol` all work).
Scan rules live in `config/scans.yaml`.
"""
    )
    st.stop()

try:
    loaded = _load(uploaded.getvalue(), uploaded.name, sheet)
except Exception as e:
    st.error(f"Could not read file: {e}")
    st.stop()

applicable = [s for s in all_scans if s.applies_to(loaded.mode)]
_tf = f" · EMAs `{loaded.ema_timeframe}`" if loaded.ema_timeframe else ""
st.sidebar.markdown(f"**Detected:** `{loaded.mode}` · {loaded.df['symbol'].nunique()} symbols{_tf}")


def _tf_label(tf: str) -> str:
    """'1 day'/'' -> 'Daily', '15 minutes' -> '15 min', anything else as-is."""
    if tf in ("", "1 day", "1 d", "1d"):
        return "Daily"
    return re.sub(r"^(\d+) ?(?:minutes?|mins?|m)$", r"\1 min", tf)


tf_presets = params.pop("timeframes", None) or {"Daily": {}, "15 min": {}}
file_tf = _tf_label(loaded.ema_timeframe.split(",")[0].strip())
tf_options = list(tf_presets) + ([file_tf] if file_tf not in tf_presets else [])
timeframe = st.sidebar.radio(
    "Timeframe", tf_options, index=tf_options.index(file_tf), horizontal=True,
    key=f"tf_{uploaded.name}",
    help="Auto-selected from the file's EMA columns. Each timeframe remembers its own gap and "
         "min relative volume.")
if loaded.mode == "snapshot" and timeframe != file_tf:
    st.sidebar.warning(f"This file has **{file_tf}** EMAs. Upload a {timeframe} export "
                       f"to scan {timeframe}.")
params.update(tf_presets.get(timeframe) or {})
params["collision_threshold"] = st.sidebar.number_input(
    "EMA Collision Gap (%)", min_value=0.0, value=float(params.get("collision_threshold", 0.30)),
    step=0.05, format="%.2f", key=f"gap_{timeframe}")
rvol_supplied = loaded.mode == "snapshot" and "relative_volume" in loaded.df.columns
rvol_cols = avg_volume_columns(loaded.df) if loaded.mode == "snapshot" and not rvol_supplied else []
if rvol_supplied:
    st.sidebar.caption("✅ Relative volume taken from your file's Relative Volume column.")
if rvol_cols:
    default_base = default_rvol_baseline(loaded.df)
    params["rvol_baseline"] = st.sidebar.selectbox(
        "Relative volume baseline", rvol_cols, index=rvol_cols.index(default_base),
        format_func=lambda c: f"Avg volume {c.rsplit('_', 1)[1]} days",
        help="Pine script uses a 20-day average. If your file has no 20-day column, the closest "
             "available period is used — values will differ slightly from TradingView's plot.")
    if params["rvol_baseline"] != "avg_volume_20":
        st.sidebar.caption("ℹ️ Pine uses 20 days; using "
                           f"{params['rvol_baseline'].rsplit('_', 1)[1]} days from your file.")
def _opt(v):
    return None if v in (None, "") else float(v)


min_rv = st.sidebar.number_input(
    "Min relative volume", value=_opt(params.get("min_relative_volume")), min_value=0.0,
    step=0.5, format="%.2f", placeholder="no filter", key=f"min_rv_{timeframe}",
    help="Hides every stock with relative volume below this number. Leave blank for no filter.")
vc_basis = volume_color_basis(loaded.df) if loaded.mode == "snapshot" else (
    "open" if "open" in loaded.df else "prev_close")
exclude_red = st.sidebar.checkbox(
    "Exclude red volume", value=bool(params.get("exclude_red_volume", True)), key="exclude_red",
    help="Red = close below open (TradingView Volume default). Without an Open column the app "
         "uses today's change % below 0 instead.")
if exclude_red and vc_basis == "open" and loaded.open_timeframe:
    st.sidebar.caption(f"Red = Price < Open, {loaded.open_timeframe}.")
if exclude_red and vc_basis == "prev_close":
    st.sidebar.caption("ℹ️ No Open column in file — red = today's change % < 0. "
                       "Add **Open, 1 day** to your export for TradingView's rule.")
elif exclude_red and vc_basis is None:
    st.sidebar.caption("⚠️ No Open or Change % column — volume colour unknown, all stocks hidden.")
chosen = st.sidebar.multiselect("Scans to run", [s.name for s in applicable],
                                default=[s.name for s in applicable if s.enabled])
scans = [s for s in applicable if s.name in chosen]

if loaded.mode == "history" and "sector" not in loaded.df.columns:
    sectors = []
else:
    sectors = sorted(loaded.df["sector"].dropna().unique()) if "sector" in loaded.df else []
sector_filter = st.sidebar.multiselect("Sector filter", sectors) if sectors else []

report = run_scans(loaded, scans, params)
results = report.results
if sector_filter and "sector" in results:
    results = results[results["sector"].isin(sector_filter)]

st.title("Scan Results")
for w in loaded.warnings + report.notes:
    st.warning(w)
if report.skipped:
    with st.expander(f"⚠️ {len(report.skipped)} scan(s) skipped — required columns missing"):
        for name, cols in report.skipped.items():
            st.write(f"- **{name}**: needs {', '.join(cols)}")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Symbols", len(results))
c2.metric("Bullish bias", int((results["bias"] == "Bullish").sum()))
c3.metric("Bearish bias", int((results["bias"] == "Bearish").sum()))
c4.metric("Scans run", len(report.hits))

tab_ema, tab_rank, tab_scan, tab_chart, tab_data = st.tabs(
    ["🎯 EMA Collision", "🏆 Ranking", "🔍 By Scan", "📊 Chart", "🗂 Data"])

with tab_ema:
    if "ema_spread_pct" not in report.metrics:
        st.info("EMA Collision needs either **EMA 10 / EMA 20 / EMA 25 + Close columns** (one row per stock) "
                "or price history (Symbol, Date, Close, Volume). Download the template from the start page.")
    else:
        m = report.metrics
        cols = ["symbol", "description", "date", "close", "collision", "price_above_cluster", "change_pct",
                "day_change_pct",
                "relative_volume", "green_volume", "ema_spread_pct", "ema_10", "ema_20", "ema_25"]
        if "sector" in m:
            cols.append("sector")
        ema_view = m[[c for c in cols if c in m.columns]].copy()
        if sector_filter and "sector" in ema_view:
            ema_view = ema_view[ema_view["sector"].isin(sector_filter)]

        f1, f2 = st.columns([2, 1])
        mode_sel = f1.radio("Show", SHOW_OPTIONS, horizontal=True)
        min_chg = f2.number_input("Min today's change %", value=None, step=0.5, format="%.2f",
                                  placeholder="no filter")
        day_col = "day_change_pct" if "day_change_pct" in ema_view else "change_pct"
        if loaded.ema_timeframe not in ("", "1 day") and day_col == "change_pct":
            f2.caption(f"⚠️ No 'Price change %, 1 day' column; using {loaded.ema_timeframe} change.")
        ema_view = apply_ema_filters(ema_view, mode_sel, min_chg, min_rv, exclude_red, change_col=day_col)

        sort_cols = [c for c in ("collision", "price_above_cluster", "relative_volume") if c in ema_view]
        ema_view = ema_view.sort_values(sort_cols, ascending=False, na_position="last")
        rv_note = ""
        if rvol_supplied:
            rv_note = " · relative volume from file"
        elif params.get("rvol_baseline"):
            rv_note = f" · relative volume vs {params['rvol_baseline'].rsplit('_', 1)[1]}-day avg"
        elif loaded.mode == "history":
            rv_note = " · relative volume vs 20-day avg"
        rv_range = f" · rel vol ≥ {min_rv:.2f}" if min_rv is not None else ""
        if exclude_red:
            rv_range += " · red volume excluded"
        tf_note = f" · {loaded.ema_timeframe} EMAs" if loaded.ema_timeframe else ""
        st.caption(f"{len(ema_view)} stock(s){tf_note} · gap ≤ {params['collision_threshold']:.2f}%{rv_range}{rv_note}")
        if len(ema_view):
            _copy_button(tickers_csv(ema_view, "NSE:"), len(ema_view))
        if "green_volume" in ema_view and not exclude_red:
            ema_view = ema_view.assign(volume_color=ema_view["green_volume"].map({1.0: "🟢", 0.0: "🔴"}))
        display_cols = [c for c in ("symbol", "description", day_col, "relative_volume", "volume_color")
                        if c in ema_view.columns]
        with st.expander("Show list", expanded=False):
            st.dataframe(
                ema_view[display_cols], width="stretch", hide_index=True,
                column_config={
                    "symbol": st.column_config.TextColumn("Symbol"),
                    "description": st.column_config.TextColumn("Company"),
                    day_col: st.column_config.NumberColumn("Today's Change %", format="%.2f"),
                    "relative_volume": st.column_config.NumberColumn("Relative Volume", format="%.2f"),
                    "volume_color": st.column_config.TextColumn("Volume"),
                },
            )

with tab_rank:
    only_hits = st.toggle("Only show stocks with at least one match", value=True)
    view = results[results["matches"] > 0] if only_hits else results
    st.dataframe(
        view, width="stretch", hide_index=True,
        column_config={
            "score": st.column_config.NumberColumn("Score", format="%.1f"),
            "change_pct": st.column_config.NumberColumn("Chg %", format="%.2f"),
            "rsi_14": st.column_config.NumberColumn("RSI", format="%.1f"),
            "volume_ratio": st.column_config.NumberColumn("Vol × avg", format="%.2f"),
            "pct_from_52w_high": st.column_config.NumberColumn("% from 52W high", format="%.1f"),
            "return_1m_pct": st.column_config.NumberColumn("1M %", format="%.1f"),
            "close": st.column_config.NumberColumn("Close", format="%.2f"),
        },
    )

with tab_scan:
    scan_lookup = {s.name: s for s in scans}
    for name, syms in report.hits.items():
        s = scan_lookup[name]
        icon = {"bullish": "🟢", "bearish": "🔴"}.get(s.signal, "⚪")
        with st.expander(f"{icon} {name} — {len(syms)} match(es)", expanded=bool(syms)):
            joiner = " **AND** " if s.logic == "all" else " **OR** "
            st.caption(s.description + "  \n" + joiner.join(c.describe(params) for c in s.conditions))
            st.write(", ".join(syms) if syms else "_No matches_")

with tab_chart:
    if loaded.mode != "history":
        st.info("Charts need price-history data (Symbol + Date + Close).")
    else:
        default = results.loc[results["matches"] > 0, "symbol"].tolist() or results["symbol"].tolist()
        sym = st.selectbox("Symbol", default + [s for s in results["symbol"] if s not in default])
        st.plotly_chart(_price_chart(loaded.df, sym, params))

with tab_data:
    st.caption("All computed metrics (latest bar per symbol).")
    st.dataframe(report.metrics, width="stretch", hide_index=True)
    with st.expander("Column mapping applied"):
        st.json(loaded.renamed or {"(none)": "all columns already canonical"})

hits_long = pd.DataFrame([(n, s) for n, syms in report.hits.items() for s in syms],
                         columns=["scan", "symbol"])
st.sidebar.download_button(
    "⬇️ Download results (Excel)",
    _excel_bytes({"Ranking": results, "Scan Hits": hits_long, "Metrics": report.metrics}),
    file_name="scan_results.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)
