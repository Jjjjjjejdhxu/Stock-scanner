"""Result filters for the EMA Collision view."""
from __future__ import annotations

from typing import Optional

import pandas as pd

SHOW_OPTIONS = ["Collision + Above cluster", "Collision only", "All stocks"]


def apply_ema_filters(df: pd.DataFrame, show: str = SHOW_OPTIONS[0],
                      min_change: Optional[float] = None,
                      min_rvol: Optional[float] = None,
                      exclude_red: bool = False,
                      change_col: str = "change_pct") -> pd.DataFrame:
    """Filter EMA-collision metrics. ``None`` means "no filter".

    ``min_rvol`` hides every stock with relative volume below it (inclusive: 2.0 keeps 2.0);
    stocks without a relative-volume value are hidden too, since they can't be confirmed.
    ``min_change`` applies to ``change_col`` (the app passes day_change_pct = 1-day change).
    ``exclude_red`` keeps only green-volume stocks (unknown colour is hidden too).
    """
    out = df
    if show == "Collision + Above cluster":
        out = out[(out["collision"] == 1) & (out["price_above_cluster"] == 1)]
    elif show == "Collision only":
        out = out[out["collision"] == 1]
    if min_change is not None and change_col in out:
        out = out[out[change_col] >= min_change]
    if min_rvol is not None and "relative_volume" in out:
        out = out[out["relative_volume"] >= min_rvol]
    if exclude_red and "green_volume" in out:
        out = out[out["green_volume"] == 1]
    return out


def tickers_csv(df: pd.DataFrame, prefix: str = "") -> str:
    """Comma-separated tickers in display order, e.g. 'NFL,CEMPRO' or 'NSE:NFL,NSE:CEMPRO'."""
    if df.empty or "symbol" not in df:
        return ""
    return ",".join(f"{prefix}{s}" for s in df["symbol"].astype(str))
