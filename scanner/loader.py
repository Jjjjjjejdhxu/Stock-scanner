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
    "ema_10": ["ema_10", "ema10", "10_ema", "ema_10_d", "ema_10_1d", "exponential_moving_average_10"],
    "ema_20": ["ema_20", "ema20", "20_ema", "ema_20_d", "ema_20_1d", "exponential_moving_average_20"],
    "ema_25": ["ema_25", "ema25", "25_ema", "ema_25_d", "ema_25_1d", "exponential_moving_average_25"],
    "change_pct": ["change_pct", "chg_pct", "pct_change", "pct_chg", "change_pct_1d", "price_change_pct",
                   "todays_change_pct", "today_change_pct", "day_change_pct", "net_change_pct"],
    "prev_close": ["prev_close", "previous_close", "prev_close_price", "pclose", "prev_day_close", "yesterday_close"],
    "avg_volume_20": ["avg_volume_20", "avg_volume", "average_volume", "avg_vol", "avg_vol_20", "avg_volume_20d",
                      "average_volume_20", "average_volume_20_day", "average_volume_20d", "volume_sma_20",
                      "sma_volume_20", "volume_avg_20", "20d_avg_volume", "20_day_avg_volume"],
    "relative_volume": ["relative_volume", "rvol", "rel_volume", "rel_vol", "relative_vol", "relative_volume_20"],
    "high_52w": ["high_52w", "52w_high", "52_week_high", "fifty_two_week_high"],
    "low_52w": ["low_52w", "52w_low", "52_week_low", "fifty_two_week_low"],
}


# Optional timeframe suffix on indicator headers, after _norm():
#   1_day, 1d, 15_minutes, 15_min, 15m, 1_hour, 4h, 1_week ...
_TF = r"\d+_?(?:minutes?|mins?|m|hours?|h|days?|d|weeks?|w|months?)"
_TF_RE = re.compile(r"^(?:exponential_moving_average|ema)_\d+_(" + _TF + ")$")

# TradingView screener export headers, after _norm():
#   "Exponential moving average, 10, 15 minutes" -> ..._10_15_minutes -> ema_10
#   "Exponential moving average, 10, 1 day" -> exponential_moving_average_10_1_day -> ema_10
#   "Average volume, 10 days"               -> average_volume_10_days              -> avg_volume_10
#   "Price change %, 1 day"                 -> price_change_pct_1_day              -> change_pct
PATTERN_ALIASES = [
    (re.compile(r"^(?:exponential_moving_average|ema)_(\d+)(?:_" + _TF + ")?$"), "ema_{0}"),
    (re.compile(r"^(?:simple_moving_average|sma)_(\d+)(?:_1_?d(?:ay)?)?$"), "sma_{0}"),
    (re.compile(r"^(?:average_volume|avg_volume|avg_vol|volume_sma|sma_volume)_(\d+)(?:_?d(?:ays?)?)?$"),
     "avg_volume_{0}"),
    (re.compile(r"^(?:price_)?change_pct_" + _TF + "$"), "change_pct"),
    (re.compile(r"^volume_" + _TF + "$"), "volume"),
    (re.compile(r"^price_" + _TF + "$"), "close"),
    (re.compile(r"^open(?:_price)?(?:_" + _TF + ")?$"), "open"),
    (re.compile(r"^relative_volume(?:_" + _TF + ")?$"), "relative_volume"),
]


@dataclass
class LoadResult:
    df: pd.DataFrame
    mode: str  # "history" | "snapshot"
    sheet: str
    renamed: dict = field(default_factory=dict)
    ema_timeframe: str = ""  # e.g. "1 day", "15 minutes"; "" if not stated in headers
    open_timeframe: str = ""  # timeframe of the Open column used for red volume
    warnings: List[str] = field(default_factory=list)


def _norm(name: str) -> str:
    n = str(name).strip().lower().replace("%", " pct ").replace("'", "")
    return re.sub(r"[^a-z0-9]+", "_", n).strip("_")


def normalise_columns(df: pd.DataFrame) -> tuple:
    """Rename columns to canonical names. Unknown columns are kept (normalised)."""
    lookup = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        for a in aliases:
            lookup[_norm(a)] = canonical

    renamed, new_cols, used = {}, [], set()
    for col in df.columns:
        n = _norm(col)
        target = lookup.get(n)
        if target is None:
            target = n
            for pat, fmt in PATTERN_ALIASES:
                m = pat.match(n)
                if m:
                    target = fmt.format(*m.groups())
                    break
        if target in used:  # avoid duplicate canonical names
            target = n
        used.add(target)
        new_cols.append(target)
        if target != col:
            renamed[col] = target
    out = df.copy()
    out.columns = new_cols
    return out, renamed


# Canonical column -> header prefix (after _norm) of its timeframe-tagged TradingView variants.
_TF_COLS = {"open": r"open(?:_price)?", "close": r"price", "change_pct": r"(?:price_)?change_pct",
            "volume": r"volume", "relative_volume": r"relative_volume"}


def _col_timeframe(col: str) -> str:
    """'Open, 15 minutes' -> '15 minutes'; 'Open, 1 day' -> '1 day'; 'Open' -> ''."""
    m = re.search(r"_(" + _TF + r")$", _norm(col))
    return m.group(1).replace("_", " ") if m else ""


def _prefer_timeframe(raw: pd.DataFrame, df: pd.DataFrame, renamed: dict, tf: str) -> tuple:
    """When a file has e.g. both 'Open, 1 day' and 'Open, 15 minutes', use the one that
    matches the EMA timeframe as the canonical column (the other keeps its long name)."""
    cols = list(df.columns)
    tf_norm = _norm(tf)
    for canon, prefix in _TF_COLS.items():
        want = re.compile(rf"^{prefix}_{tf_norm}$")
        match = [i for i, c in enumerate(raw.columns) if want.match(_norm(c))]
        cur = [i for i, c in enumerate(cols) if c == canon]
        if not match or (cur and cur[0] == match[0]):
            continue
        if cur:  # demote the other-timeframe column to its long name
            cols[cur[0]] = _norm(raw.columns[cur[0]])
            renamed.pop(raw.columns[cur[0]], None)
        cols[match[0]] = canon
        renamed[raw.columns[match[0]]] = canon
    out = df.copy()
    out.columns = cols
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
    return prepare_dataframe(raw, source=sheet_name)


def prepare_dataframe(raw: pd.DataFrame, source: str = "data") -> LoadResult:
    """Normalise any raw DataFrame (Excel, CSV or live feed) into a LoadResult."""
    raw = raw.dropna(how="all").dropna(axis=1, how="all")
    df, renamed = normalise_columns(raw)
    warnings: List[str] = []

    tfs = sorted({m.group(1).replace("_", " ") for c in raw.columns
                  if (m := _TF_RE.match(_norm(c))) and renamed.get(c, "").startswith("ema_")})
    if len(tfs) > 1:
        warnings.append(f"EMA columns use mixed timeframes {tfs}; only the first of each length is used.")
    if tfs:
        df, renamed = _prefer_timeframe(raw, df, renamed, tfs[0])
    open_src = next((c for c in raw.columns if renamed.get(c, c) == "open"), None)

    # day_change_pct = today's (1-day) change %, kept separate so a 15-min file can carry both
    # "Price change %, 15 minutes" (-> change_pct) and "Price change %, 1 day" (-> day_change_pct).
    day_re = re.compile(r"^(?:price_)?change_pct_1_?d(?:ay)?$")
    day_col = next((i for i, c in enumerate(raw.columns) if day_re.match(_norm(c))), None)
    chg_src = next((c for c in raw.columns if renamed.get(c, c) == "change_pct"), None)
    if day_col is not None:
        df["day_change_pct"] = df.iloc[:, day_col]
    elif chg_src is not None and _col_timeframe(chg_src) in ("", "1 day", "1 d", "1d"):
        df["day_change_pct"] = df["change_pct"]

    if "symbol" not in df.columns:
        raise ValueError(
            "Could not find a symbol/ticker column. Expected one of: "
            + ", ".join(COLUMN_ALIASES["symbol"])
        )
    # "NSE:RELIANCE" / "RELIANCE.NS" -> "RELIANCE"
    df["symbol"] = (df["symbol"].astype(str).str.strip().str.upper()
                    .str.split(":").str[-1].str.replace(r"\.(NS|BO)$", "", regex=True))
    df = df[~df["symbol"].isin(["", "NAN", "NONE"])]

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

    open_tf = _col_timeframe(open_src) if open_src else ""
    if tfs and open_tf and open_tf != tfs[0] and mode == "snapshot":
        warnings.append(f"EMAs are {tfs[0]} but red volume uses Open, {open_tf}. "
                        f"Add 'Open, {tfs[0]}' to the export to check the {tfs[0]} candle.")

    return LoadResult(df=df.reset_index(drop=True), mode=mode, sheet=source, renamed=renamed,
                      ema_timeframe=", ".join(tfs), open_timeframe=open_tf, warnings=warnings)
