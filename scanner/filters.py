"""Result filters for the EMA Collision view."""
from __future__ import annotations

from typing import Optional

import pandas as pd

SHOW_OPTIONS = ["Collision + Above cluster", "Collision only", "All stocks"]


def apply_ema_filters(df: pd.DataFrame, show: str = SHOW_OPTIONS[0],
                      min_change: Optional[float] = None,
                      min_rvol: Optional[float] = None,
                      max_rvol: Optional[float] = None) -> pd.DataFrame:
    """Filter EMA-collision metrics. ``None`` means "no limit".

    When a relative-volume limit is set, stocks without a relative-volume value are excluded
    (they can't be confirmed to be inside the range).
    """
    out = df
    if show == "Collision + Above cluster":
        out = out[(out["collision"] == 1) & (out["price_above_cluster"] == 1)]
    elif show == "Collision only":
        out = out[out["collision"] == 1]
    if min_change is not None and "change_pct" in out:
        out = out[out["change_pct"] >= min_change]
    if (min_rvol is not None or max_rvol is not None) and "relative_volume" in out:
        rv = out["relative_volume"]
        keep = rv.notna()
        if min_rvol is not None:
            keep &= rv >= min_rvol
        if max_rvol is not None:
            keep &= rv <= max_rvol
        out = out[keep]
    return out
