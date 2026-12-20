"""Run scans against loaded data and produce a ranked result table."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

from .indicators import add_snapshot_ema_collision, has_supplied_emas, latest_with_prev
from .loader import LoadResult
from .rules import Scan

SIGNAL_SIGN = {"bullish": 1, "bearish": -1, "neutral": 0}


@dataclass
class ScanReport:
    results: pd.DataFrame          # one row per symbol, with matched scans + score
    metrics: pd.DataFrame          # full metric table (latest row per symbol)
    hits: Dict[str, List[str]]     # scan name -> matching symbols
    skipped: Dict[str, List[str]]  # scan name -> missing columns
    mode: str = ""
    notes: List[str] = field(default_factory=list)


def build_metrics(loaded: LoadResult, params: Optional[dict] = None) -> pd.DataFrame:
    if loaded.mode == "history":
        return latest_with_prev(loaded.df, params)
    if has_supplied_emas(loaded.df):
        params = params or {}
        return add_snapshot_ema_collision(loaded.df, float(params.get("collision_threshold", 0.30)),
                                          params.get("rvol_baseline"))
    return loaded.df.copy()


def run_scans(loaded: LoadResult, scans: List[Scan], params: Optional[dict] = None) -> ScanReport:
    metrics = build_metrics(loaded, params)
    hits: Dict[str, List[str]] = {}
    skipped: Dict[str, List[str]] = {}
    matched_cols = {}

    for scan in scans:
        if not scan.applies_to(loaded.mode):
            continue
        missing = scan.missing_columns(metrics)
        if missing:
            skipped[scan.name] = missing
            continue
        mask = scan.evaluate(metrics, params)
        matched_cols[scan.name] = mask
        hits[scan.name] = metrics.loc[mask, "symbol"].tolist()

    by_scan = pd.DataFrame(matched_cols, index=metrics.index) if matched_cols else pd.DataFrame(index=metrics.index)
    weights = {s.name: s.weight * (SIGNAL_SIGN.get(s.signal, 0) or 1) for s in scans if s.name in by_scan}
    bull = {s.name for s in scans if s.signal == "bullish" and s.name in by_scan}
    bear = {s.name for s in scans if s.signal == "bearish" and s.name in by_scan}

    results = pd.DataFrame({"symbol": metrics["symbol"]})
    results["matched_scans"] = by_scan.apply(lambda r: ", ".join(r.index[r]), axis=1) if len(by_scan.columns) else ""
    results["matches"] = by_scan.sum(axis=1).astype(int) if len(by_scan.columns) else 0
    results["bullish"] = by_scan[list(bull)].sum(axis=1).astype(int) if bull else 0
    results["bearish"] = by_scan[list(bear)].sum(axis=1).astype(int) if bear else 0
    results["score"] = sum(by_scan[n].astype(float) * w for n, w in weights.items()) if weights else 0.0
    results["bias"] = pd.cut(results["score"], [-1e9, -0.5, 0.5, 1e9],
                             labels=["Bearish", "Neutral", "Bullish"]).astype(str)

    key_cols = [c for c in ("close", "change_pct", "relative_volume", "ema_spread_pct", "collision",
                            "price_above_cluster", "rsi_14", "pct_from_52w_high",
                            "return_1m_pct", "pe", "roe", "debt_to_equity", "market_cap", "sector")
                if c in metrics.columns]
    results = pd.concat([results, metrics[key_cols]], axis=1)
    results = results.sort_values(["score", "matches"], ascending=False).reset_index(drop=True)

    notes = []
    if loaded.mode == "history":
        short = metrics.loc[metrics["bars"] < 200, "symbol"].tolist()
        if short:
            notes.append(f"{len(short)} symbol(s) have <200 bars; 200-day indicators are blank for them.")

    clean_metrics = metrics[[c for c in metrics.columns if not c.endswith("__prev")]]
    return ScanReport(results=results, metrics=clean_metrics, hits=hits,
                      skipped=skipped, mode=loaded.mode, notes=notes)
