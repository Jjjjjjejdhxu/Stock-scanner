"""Load an uploaded Excel/CSV file and normalise it into a standard DataFrame.

Two data shapes are supported:
  * history  - one row per symbol per date (OHLCV)  -> technical scans
  * snapshot - one row per symbol (fundamentals/quotes) -> fundamental scans
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import IO, List, Union

import pandas as pd

# Map of canonical column name -> accepted aliases (compared after normalising).
COLUMN_ALIASES = {
    "symbol": ["symbol", "ticker", "stock", "scrip", "name", "stock_name", "company", "tradingsymbol"],
    "date": ["date", "timestamp", "datetime", "trade_date", "day"],
    "open": ["open", "open_price", "o"],
    "high": ["high", "high_price", "h"],
    "low": ["low", "low_price", "l"],
    "close": ["close", "close_price", "ltp", "last", "last_price", "price", "c", "adj_close"],
    "volume": ["volume", "vol", "qty", "traded_qty", "total_traded_quantity", "v"],
    "pe": ["pe", "p_e", "pe_ratio", "price_to_earnings"],
    "pb": ["pb", "p_b", "pb_ratio", "price_to_book"],
    "roe": ["roe", "roe_pct", "return_on_equity"],
    "roce": ["roce", "roce_pct", "return_on_capital_employed"],
    "debt_to_equity": ["debt_to_equity", "de", "d_e", "debt_equity"],
    "market_cap": ["market_cap", "mcap", "market_capitalization", "marketcap"],
    "dividend_yield": ["dividend_yield", "div_yield", "dy"],
    "eps": ["eps", "earnings_per_share"],
    "sector": ["sector", "industry"],
    "high_52w": ["high_52w", "52w_high", "52_week_high", "fifty_two_week_high"],
    "low_52w": ["low_52w", "52w_low", "52_week_low", "fifty_two_week_low"],
}


@dataclass
class LoadResult:
    df: pd.DataFrame
    mode: str  # "history" | "snapshot"
    sheet: str
    renamed: dict = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def normalise_columns(df: pd.DataFrame) -> tuple:
    """Rename columns to canonical names. Unknown columns are kept (normalised)."""
    lookup = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        for a in aliases:
            lookup[_norm(a)] = canonical

    renamed, new_cols, used = {}, [], set()
    for col in df.columns:
        n = _norm(col)
        target = lookup.get(n, n)
        if target in used:  # avoid duplicate canonical names
            target = n
        used.add(target)
        new_cols.append(target)
        if target != col:
            renamed[col] = target
    out = df.copy()
    out.columns = new_cols
    return out, renamed


def detect_mode(df: pd.DataFrame) -> str:
    if "date" in df.columns and "close" in df.columns and "symbol" in df.columns:
        if df.groupby("symbol").size().max() > 1:
            return "history"
    return "snapshot"


def load_file(file: Union[str, IO], filename: str = "", sheet: Union[str, int, None] = 0) -> LoadResult:
    name = (filename or getattr(file, "name", "") or str(file)).lower()
    if name.endswith(".csv"):
        raw, sheet_name = pd.read_csv(file), "csv"
    else:
        raw = pd.read_excel(file, sheet_name=sheet)
        sheet_name = str(sheet)

    raw = raw.dropna(how="all").dropna(axis=1, how="all")
    df, renamed = normalise_columns(raw)
    warnings: List[str] = []

    if "symbol" not in df.columns:
        raise ValueError(
            "Could not find a symbol/ticker column. Expected one of: "
            + ", ".join(COLUMN_ALIASES["symbol"])
        )
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce", dayfirst=True)
        bad = df["date"].isna().sum()
        if bad:
            warnings.append(f"{bad} rows had unparseable dates and were dropped.")
            df = df.dropna(subset=["date"])

    # Coerce everything except text columns to numeric.
    for col in df.columns:
        if col in ("symbol", "date", "sector"):
            continue
        if df[col].dtype == object:
            cleaned = df[col].astype(str).str.replace(r"[,%₹$\s]", "", regex=True)
            converted = pd.to_numeric(cleaned, errors="coerce")
            if converted.notna().mean() > 0.8:  # mostly numeric -> treat as number
                df[col] = converted

    mode = detect_mode(df)
    if mode == "history":
        df = df.sort_values(["symbol", "date"]).drop_duplicates(["symbol", "date"], keep="last")
        missing = [c for c in ("open", "high", "low", "volume") if c not in df.columns]
        if missing:
            warnings.append(f"Missing columns {missing}: scans using them will be skipped.")
    else:
        dups = df["symbol"].duplicated().sum()
        if dups:
            warnings.append(f"{dups} duplicate symbols found; keeping the last row for each.")
            df = df.drop_duplicates("symbol", keep="last")

    return LoadResult(df=df.reset_index(drop=True), mode=mode, sheet=sheet_name,
                      renamed=renamed, warnings=warnings)
