"""Result filters for the EMA Collision view."""
from __future__ import annotations

from typing import Optional

import pandas as pd

SHOW_OPTIONS = ["Collision + Above cluster", "Collision only", "All stocks"]


def apply_ema_filters(df: pd.DataFrame, show: str = SHOW_OPTIONS[0],
                      min_change: Optional[float] = None,
                      min_rvol: Optional[float] = None) -> pd.DataFrame:
    """Filter EMA-collision metrics. ``None`` means "no filter".

    ``min_rvol`` hides every stock with relative volume below it (inclusive: 2.0 keeps 2.0);
    stocks without a relative-volume value are hidden too, since they can't be confirmed.
    """
    out = df
    if show == "Collision + Above cluster":
        out = out[(out["collision"] == 1) & (out["price_above_cluster"] == 1)]
    elif show == "Collision only":
        out = out[out["collision"] == 1]
    if min_change is not None and "change_pct" in out:
        out = out[out["change_pct"] >= min_change]
    if min_rvol is not None and "relative_volume" in out:
        out = out[out["relative_volume"] >= min_rvol]
    return out


def tickers_csv(df: pd.DataFrame, prefix: str = "") -> str:
    """Comma-separated tickers in display order, e.g. 'NFL,CEMPRO' or 'NSE:NFL,NSE:CEMPRO'."""
    if df.empty or "symbol" not in df:
        return ""
    return ",".join(f"{prefix}{s}" for s in df["symbol"].astype(str))
