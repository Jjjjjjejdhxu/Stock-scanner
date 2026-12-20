"""Generate synthetic sample files in sample_data/ for trying the app.

    python scripts/make_sample.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "sample_data"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(42)

SYMBOLS = {
    "RELIANCE": ("Energy", 2900, 0.0004), "TCS": ("IT", 4100, 0.0003),
    "INFY": ("IT", 1850, -0.0002), "HDFCBANK": ("Banking", 1650, 0.0006),
    "ICICIBANK": ("Banking", 1250, 0.0008), "SBIN": ("Banking", 820, 0.0005),
    "ITC": ("FMCG", 470, 0.0001), "HINDUNILVR": ("FMCG", 2450, -0.0004),
    "TATAMOTORS": ("Auto", 950, -0.0009), "MARUTI": ("Auto", 12500, 0.0007),
    "SUNPHARMA": ("Pharma", 1750, 0.0010), "LT": ("Infra", 3600, 0.0002),
}

# ---- price history: ~300 trading days ----
dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=300)
rows = []
for sym, (_, start, drift) in SYMBOLS.items():
    rets = rng.normal(drift, 0.017, len(dates))
    close = start * np.exp(np.cumsum(rets))
    if sym == "ICICIBANK":  # force a breakout on the last bar
        close[-1] = close[-21:-1].max() * 1.03
    if sym in ("ITC", "LT"):  # tight sideways base -> EMA10/20/25 collide; close just above cluster
        close[-60:] = close[-61] * (1 + rng.normal(0, 0.0008, 60))
        close[-1] = close[-2] * 1.006
    open_ = close * (1 + rng.normal(0, 0.005, len(dates)))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.006, len(dates))))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.006, len(dates))))
    vol = rng.integers(1_000_000, 5_000_000, len(dates)).astype(float)
    if sym in ("ICICIBANK", "LT"):
        vol[-1] *= 3
    for d, o, h, l, c, v in zip(dates, open_, high, low, close, vol):
        rows.append([sym, d.date(), round(o, 2), round(h, 2), round(l, 2), round(c, 2), int(v)])

hist = pd.DataFrame(rows, columns=["Symbol", "Date", "Open", "High", "Low", "Close", "Volume"])
hist.to_excel(OUT / "sample_price_history.xlsx", index=False)

# ---- fundamentals snapshot ----
snap = pd.DataFrame([
    {"Ticker": s, "Sector": sec, "LTP": round(hist[hist.Symbol == s].Close.iloc[-1], 2),
     "PE": round(rng.uniform(8, 60), 1), "PB": round(rng.uniform(0.8, 12), 2),
     "ROE %": round(rng.uniform(5, 35), 1), "Debt to Equity": round(rng.uniform(0, 2.8), 2),
     "Dividend Yield": round(rng.uniform(0, 5), 2),
     "Market Cap": int(rng.uniform(50_000, 2_000_000))}
    for s, (sec, _, _) in SYMBOLS.items()
])
snap.to_excel(OUT / "sample_fundamentals.xlsx", index=False)
print(f"Wrote {OUT/'sample_price_history.xlsx'} ({len(hist)} rows)")
print(f"Wrote {OUT/'sample_fundamentals.xlsx'} ({len(snap)} rows)")
