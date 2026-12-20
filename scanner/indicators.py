"""Technical indicators implemented in plain pandas (no TA-Lib dependency)."""
from __future__ import annotations

import re
from typing import List, Optional

import numpy as np
import pandas as pd


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = gain / loss.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    return out.where(loss != 0, 100.0).where(gain.notna())


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    line = ema(close, fast) - ema(close, slow)
    sig = line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return line, sig, line - sig


def atr(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series:
    prev = close.shift()
    tr = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def add_ema_collision(g: pd.DataFrame, threshold: float = 0.30) -> pd.DataFrame:
    """Port of the 'EMA Collision Scanner' Pine script (v6).

    collision           = EMA10/20/25 spread <= threshold %  (1/0)
    price_above_cluster = close >= highest of the three EMAs  (1/0)
    change_pct          = (close / close[1] - 1) * 100
    relative_volume     = volume / SMA(volume, 20)  (NaN if avg is 0)
    """
    _collision_core(g, threshold)
    add_volume_color(g)
    if "volume" in g:
        avg = sma(g["volume"], 20)
        g["relative_volume"] = (g["volume"] / avg).where(avg > 0)
    return g


SNAPSHOT_EMA_COLS = ("ema_10", "ema_20", "ema_25")


def has_supplied_emas(df: pd.DataFrame) -> bool:
    return all(c in df.columns for c in SNAPSHOT_EMA_COLS) and "close" in df.columns


def avg_volume_columns(df: pd.DataFrame) -> List[str]:
    """Supplied average-volume columns, sorted by period: ['avg_volume_10', 'avg_volume_30', ...]."""
    cols = [c for c in df.columns if re.fullmatch(r"avg_volume_\d+", str(c))]
    return sorted(cols, key=lambda c: int(c.rsplit("_", 1)[1]))


def default_rvol_baseline(df: pd.DataFrame) -> Optional[str]:
    """Prefer the Pine script's 20-day average; else the shortest available period."""
    cols = avg_volume_columns(df)
    if "avg_volume_20" in cols:
        return "avg_volume_20"
    return cols[0] if cols else None


def add_snapshot_ema_collision(df: pd.DataFrame, threshold: float = 0.30,
                               rvol_baseline: Optional[str] = None) -> pd.DataFrame:
    """Same Pine logic, but using EMA10/20/25 values supplied in the file (one row per stock).

    change_pct      : supplied column, else computed from prev_close
    relative_volume : supplied column (e.g. TradingView "Relative Volume, 1 day") always wins;
                      otherwise volume / chosen avg-volume column (default 20-day, else shortest)
    """
    g = df.copy()
    _collision_core(g, threshold)
    if "change_pct" not in g and "prev_close" in g:
        g["change_pct"] = (g["close"] / g["prev_close"].where(g["prev_close"] > 0) - 1) * 100
    add_volume_color(g)
    if "relative_volume" in g:
        return g
    base = rvol_baseline if rvol_baseline in g.columns else default_rvol_baseline(g)
    if base and "volume" in g:
        g["relative_volume"] = (g["volume"] / g[base]).where(g[base] > 0)
    return g


def add_volume_color(g: pd.DataFrame) -> None:
    """green_volume = 1 (green) / 0 (red) / NaN (unknown), in place.

    TradingView Volume default: green if close >= open, red if close < open.
    Fallback when there is no open price: today's change % >= 0 (close vs previous close).
    """
    if "open" in g and g["open"].notna().any():
        known = g["open"].notna() & g["close"].notna()
        g["green_volume"] = (g["close"] >= g["open"]).astype(float).where(known)
    elif "change_pct" in g:
        g["green_volume"] = (g["change_pct"] >= 0).astype(float).where(g["change_pct"].notna())


def volume_color_basis(df: pd.DataFrame) -> Optional[str]:
    if "open" in df and df["open"].notna().any():
        return "open"
    if "change_pct" in df:
        return "prev_close"
    return None


def _collision_core(g: pd.DataFrame, threshold: float) -> None:
    """Spread / collision / price-above-cluster from ema_10/20/25 + close (in place)."""
    c = g["close"]
    e10, e20, e25 = g["ema_10"], g["ema_20"], g["ema_25"]
    hi = pd.concat([e10, e20, e25], axis=1).max(axis=1, skipna=False)
    lo = pd.concat([e10, e20, e25], axis=1).min(axis=1, skipna=False)
    g["ema_cluster_high"] = hi
    g["ema_cluster_low"] = lo
    g["ema_spread_pct"] = (hi - lo) / ((e10 + e20 + e25) / 3) * 100
    valid = g["ema_spread_pct"].notna()
    g["collision"] = (g["ema_spread_pct"] <= threshold).astype(float).where(valid)
    g["price_above_cluster"] = (c >= hi).astype(float).where(valid)
    g["collision_setup"] = (g["collision"] * g["price_above_cluster"]).where(valid)


def add_indicators(g: pd.DataFrame, params: Optional[dict] = None) -> pd.DataFrame:
    """Add indicator columns to a single symbol's history (sorted by date)."""
    params = params or {}
    g = g.copy()
    c = g["close"]
    for n in (20, 50, 200):
        g[f"sma_{n}"] = sma(c, n)
    for n in (9, 10, 20, 21, 25):
        g[f"ema_{n}"] = ema(c, n)
    g["rsi_14"] = rsi(c, 14)
    g["macd"], g["macd_signal"], g["macd_hist"] = macd(c)
    g["change_pct"] = c.pct_change() * 100
    g["return_1m_pct"] = c.pct_change(21) * 100
    g["return_3m_pct"] = c.pct_change(63) * 100

    window = min(252, len(g))
    hi_src = g["high"] if "high" in g else c
    lo_src = g["low"] if "low" in g else c
    g["high_52w"] = hi_src.rolling(window, min_periods=1).max()
    g["low_52w"] = lo_src.rolling(window, min_periods=1).min()
    g["pct_from_52w_high"] = (c / g["high_52w"] - 1) * 100
    g["high_20d_prev"] = hi_src.shift(1).rolling(20, min_periods=20).max()

    if "volume" in g:
        g["avg_volume_20"] = sma(g["volume"], 20)
        g["volume_ratio"] = g["volume"] / g["avg_volume_20"]
    if {"high", "low"}.issubset(g.columns):
        g["atr_14"] = atr(g["high"], g["low"], c, 14)
    return add_ema_collision(g, float(params.get("collision_threshold", 0.30)))


def latest_with_prev(df: pd.DataFrame, params: Optional[dict] = None) -> pd.DataFrame:
    """Compute indicators per symbol and return one row per symbol (latest bar).

    Previous-bar values are added with a ``__prev`` suffix so rules can detect crossovers.
    """
    rows = []
    for sym, g in df.groupby("symbol", sort=False):
        g = add_indicators(g.sort_values("date"), params)
        last = g.iloc[-1].copy()
        if len(g) > 1:
            prev = g.iloc[-2]
            for col in g.columns:
                if col not in ("symbol", "date"):
                    last[f"{col}__prev"] = prev[col]
        last["bars"] = len(g)
        rows.append(last)
    return pd.DataFrame(rows).reset_index(drop=True)
