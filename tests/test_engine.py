import io

import numpy as np
import pandas as pd
import pytest

from scanner import load_file, parse_scans, run_scans
from scanner.indicators import rsi


def _xlsx(df: pd.DataFrame) -> io.BytesIO:
    buf = io.BytesIO()
    df.to_excel(buf, index=False)
    buf.seek(0)
    return buf


def _history(n=260):
    dates = pd.bdate_range("2025-01-01", periods=n)
    up = np.linspace(100, 200, n)
    down = np.linspace(200, 100, n)
    df = pd.concat([
        pd.DataFrame({"Ticker": "UP", "Date": dates, "Close": up, "Vol": 1000}),
        pd.DataFrame({"Ticker": "DOWN", "Date": dates, "Close": down, "Vol": 1000}),
    ])
    return df


def test_history_detection_and_aliases():
    res = load_file(_xlsx(_history()), filename="x.xlsx")
    assert res.mode == "history"
    assert {"symbol", "date", "close", "volume"}.issubset(res.df.columns)


def test_snapshot_detection_and_numeric_cleanup():
    df = pd.DataFrame({"Stock": ["a", "b"], "LTP": ["1,200", "300"], "ROE %": ["18%", "9%"]})
    res = load_file(_xlsx(df), filename="x.xlsx")
    assert res.mode == "snapshot"
    assert res.df.loc[0, "close"] == 1200
    assert res.df["roe"].tolist() == [18, 9]


def test_rule_engine_trend_scans():
    res = load_file(_xlsx(_history()), filename="x.xlsx")
    scans = parse_scans([
        {"name": "Above 200", "mode": "history", "signal": "bullish",
         "conditions": [{"field": "close", "op": ">", "ref": "sma_200"}]},
        {"name": "Below 200", "mode": "history", "signal": "bearish",
         "conditions": [{"field": "close", "op": "<", "ref": "sma_200"}]},
        {"name": "Needs PE", "conditions": [{"field": "pe", "op": "<", "value": 10}]},
    ])
    rep = run_scans(res, scans)
    assert rep.hits["Above 200"] == ["UP"]
    assert rep.hits["Below 200"] == ["DOWN"]
    assert "Needs PE" in rep.skipped
    top = rep.results.iloc[0]
    assert top["symbol"] == "UP" and top["bias"] == "Bullish"


def test_crossover():
    dates = pd.bdate_range("2025-01-01", periods=3)
    df = pd.DataFrame({"symbol": "X", "date": dates, "close": [1, 1, 1],
                       "fast": [1, 1, 3], "slow": [2, 2, 2]})
    res = load_file(_xlsx(df), filename="x.xlsx")
    scans = parse_scans([{"name": "X up", "conditions": [{"field": "fast", "op": "crosses_above", "ref": "slow"}]}])
    assert run_scans(res, scans).hits["X up"] == ["X"]


def test_rsi_bounds():
    s = pd.Series(np.random.default_rng(0).normal(0, 1, 200).cumsum() + 100)
    r = rsi(s).dropna()
    assert ((r >= 0) & (r <= 100)).all()


def test_bad_op_rejected():
    with pytest.raises(ValueError):
        parse_scans([{"name": "bad", "conditions": [{"field": "close", "op": "~", "value": 1}]}])


# ---------- EMA Collision (Pine port) ----------
def _pine_reference(close, volume, threshold=0.30):
    """Bar-by-bar reimplementation of the Pine v6 script for cross-checking."""
    def ema(src, n):
        a, out, prev = 2 / (n + 1), [], None
        for x in src:
            prev = x if prev is None else a * x + (1 - a) * prev
            out.append(prev)
        return out
    e10, e20, e25 = ema(close, 10), ema(close, 20), ema(close, 25)
    i = len(close) - 1
    hi, lo = max(e10[i], e20[i], e25[i]), min(e10[i], e20[i], e25[i])
    spread = (hi - lo) / ((e10[i] + e20[i] + e25[i]) / 3) * 100
    avg_vol = sum(volume[-20:]) / 20
    return {
        "spread": spread,
        "collision": 1 if spread <= threshold else 0,
        "above": 1 if close[i] >= hi else 0,
        "change": (close[i] / close[i - 1] - 1) * 100,
        "rvol": volume[i] / avg_vol if avg_vol > 0 else None,
    }


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_ema_collision_matches_pine_reference(seed):
    rng = np.random.default_rng(seed)
    n = 250
    close = list(100 * np.exp(np.cumsum(rng.normal(0, 0.01, n))))
    volume = list(rng.integers(1000, 5000, n).astype(float))
    df = pd.DataFrame({"symbol": "S", "date": pd.bdate_range("2025-01-01", periods=n),
                       "close": close, "volume": volume})
    res = load_file(_xlsx(df), filename="x.xlsx")
    for thr in (0.30, 1.0, 5.0):
        m = run_scans(res, [], {"collision_threshold": thr}).metrics.iloc[0]
        ref = _pine_reference(close, volume, thr)
        assert m["ema_spread_pct"] == pytest.approx(ref["spread"], rel=1e-9)
        assert m["collision"] == ref["collision"]
        assert m["price_above_cluster"] == ref["above"]
        assert m["change_pct"] == pytest.approx(ref["change"], rel=1e-9)
        assert m["relative_volume"] == pytest.approx(ref["rvol"], rel=1e-9)


def test_collision_scan_fires_on_flat_base_with_param():
    n = 120
    close = [500.0] * (n - 1) + [503.0]
    df = pd.DataFrame({"symbol": "FLAT", "date": pd.bdate_range("2025-01-01", periods=n),
                       "close": close, "volume": [1000] * n})
    res = load_file(_xlsx(df), filename="x.xlsx")
    from scanner import load_config
    scans, params = load_config("config/scans.yaml")
    rep = run_scans(res, [s for s in scans if s.enabled], params)
    assert rep.hits["EMA Collision + Price Above Cluster"] == ["FLAT"]
    assert rep.hits["EMA Collision"] == ["FLAT"]
    # tighter gap than the actual spread -> no collision
    rep2 = run_scans(res, [s for s in scans if s.enabled], {"collision_threshold": 0.01})
    assert rep2.hits["EMA Collision"] == []


def test_relative_volume_zero_average_is_nan():
    n = 30
    df = pd.DataFrame({"symbol": "Z", "date": pd.bdate_range("2025-01-01", periods=n),
                       "close": np.linspace(10, 11, n), "volume": [0] * n})
    m = run_scans(load_file(_xlsx(df), filename="x.xlsx"), []).metrics.iloc[0]
    assert pd.isna(m["relative_volume"])


# ---------- Supplied-EMA snapshot mode (one row per stock) ----------
def _scan_snapshot(df, thr=0.30):
    from scanner import load_config
    scans, params = load_config("config/scans.yaml")
    params["collision_threshold"] = thr
    return run_scans(load_file(_xlsx(df), filename="x.xlsx"), [s for s in scans if s.enabled], params)


def test_snapshot_supplied_emas_tradingview_style_headers():
    df = pd.DataFrame({
        "Symbol": ["NSE:AAA", "BBB.NS", "CCC", "DDD"],
        "Price": [101.0, 99.0, 100.0, 100.0],
        "EMA 10": [100.2, 100.2, 100.0, 100.0],
        "EMA(20)": [100.1, 100.1, 104.0, None],   # CCC: wide spread, DDD: missing EMA
        "EMA25": [100.0, 100.0, 108.0, 100.0],
        "Change %": [1.5, -0.4, 0.1, 0.0],
        "Volume": [3000, 1000, 1000, 1000], "Avg Volume (20)": [1000, 2000, 0, 1000],
    })
    rep = _scan_snapshot(df)
    m = rep.metrics.set_index("symbol")
    assert rep.mode == "snapshot"
    assert m.loc["AAA", "ema_spread_pct"] == pytest.approx(0.2 / 100.1 * 100)
    assert (m.loc["AAA", "collision"], m.loc["AAA", "price_above_cluster"]) == (1, 1)
    assert (m.loc["BBB", "collision"], m.loc["BBB", "price_above_cluster"]) == (1, 0)
    assert m.loc["CCC", "collision"] == 0
    assert pd.isna(m.loc["DDD", "collision"])              # missing EMA -> no signal
    assert m.loc["AAA", "relative_volume"] == pytest.approx(3.0)
    assert pd.isna(m.loc["CCC", "relative_volume"])        # avg volume 0 -> NaN (Pine: na)
    assert m.loc["AAA", "change_pct"] == 1.5
    assert rep.hits["EMA Collision + Price Above Cluster"] == ["AAA"]
    assert sorted(rep.hits["EMA Collision"]) == ["AAA", "BBB"]


def test_snapshot_change_from_prev_close_and_direct_rvol():
    df = pd.DataFrame({"Ticker": ["X"], "LTP": [102.0], "Prev Close": [100.0],
                       "EMA10": [101.0], "EMA20": [101.0], "EMA25": [101.0], "RVOL": [2.4]})
    m = _scan_snapshot(df).metrics.iloc[0]
    assert m["change_pct"] == pytest.approx(2.0)
    assert m["relative_volume"] == 2.4


def test_snapshot_1200_stocks_fast():
    import time
    rng = np.random.default_rng(7)
    n = 1200
    base = rng.uniform(50, 5000, n)
    df = pd.DataFrame({
        "Symbol": [f"STK{i:04d}" for i in range(n)], "Close": base * rng.uniform(0.98, 1.02, n),
        "EMA 10": base * rng.uniform(0.995, 1.005, n), "EMA 20": base * rng.uniform(0.995, 1.005, n),
        "EMA 25": base * rng.uniform(0.995, 1.005, n), "Change %": rng.normal(0, 2, n),
        "Volume": rng.integers(1e4, 1e7, n), "Avg Volume 20": rng.integers(1e4, 1e7, n),
    })
    t = time.perf_counter()
    rep = _scan_snapshot(df)
    elapsed = time.perf_counter() - t
    assert len(rep.metrics) == n and rep.metrics["collision"].notna().all()
    assert elapsed < 5, elapsed
    print(f"\n1200-stock scan incl. Excel read: {elapsed:.2f}s, "
          f"{len(rep.hits['EMA Collision + Price Above Cluster'])} setups")


def test_tradingview_screener_export_headers_and_rvol_baseline():
    df = pd.DataFrame({
        "Symbol": ["AAA", "BBB"], "Description": ["Aaa Ltd", "Bbb Ltd"], "Price": [101.0, 90.0],
        "Price - Currency": ["INR", "INR"],
        "Exponential moving average, 10, 1 day": [100.2, 95.0],
        "Exponential moving average, 20, 1 day": [100.1, 97.0],
        "Exponential moving average, 25, 1 day": [100.0, 99.0],
        "Price change %, 1 day": [2.0, -1.0], "Volume, 1 day": [3000, 1000],
        "Average volume, 10 days": [1000, 500], "Average volume, 30 days": [1500, 2000],
        "Sector": ["Finance", "Technology services"],
    })
    rep = _scan_snapshot(df)
    m = rep.metrics.set_index("symbol")
    assert m.loc["AAA", "relative_volume"] == pytest.approx(3.0)      # default: shortest (10d)
    assert rep.hits["EMA Collision + Price Above Cluster"] == ["AAA"]
    assert m.loc["AAA", "change_pct"] == 2.0 and m.loc["AAA", "description"] == "Aaa Ltd"
    from scanner import load_config
    scans, params = load_config("config/scans.yaml")
    params["rvol_baseline"] = "avg_volume_30"
    m30 = run_scans(load_file(_xlsx(df), filename="x.xlsx"), scans, params).metrics.set_index("symbol")
    assert m30.loc["AAA", "relative_volume"] == pytest.approx(2.0)


def test_supplied_relative_volume_wins_over_average():
    df = pd.DataFrame({
        "Symbol": ["NFLX"], "Price": [65.72],
        "Exponential moving average, 10, 1 day": [63.23], "Exponential moving average, 20, 1 day": [63.26],
        "Exponential moving average, 25, 1 day": [63.27], "Price change %, 1 day": [7.44],
        "Volume, 1 day": [66477117], "Average volume, 10 days": [7270217],
        "Relative Volume, 1 day": [99.54],
    })
    m = _scan_snapshot(df).metrics.iloc[0]
    assert m["relative_volume"] == 99.54
    # without the avg column it is still used
    m2 = _scan_snapshot(df.drop(columns=["Average volume, 10 days", "Volume, 1 day"])).metrics.iloc[0]
    assert m2["relative_volume"] == 99.54 and m2["collision"] == 1


def test_min_relative_volume_filter():
    from scanner.filters import apply_ema_filters
    df = pd.DataFrame({"symbol": list("ABCDE"), "collision": [1, 1, 1, 1, 0],
                       "price_above_cluster": [1, 1, 1, 1, 1], "change_pct": [1, 2, 3, 4, 5],
                       "relative_volume": [0.8, 2.0, 9.1, np.nan, 50]})
    f = lambda **k: apply_ema_filters(df, **k)["symbol"].tolist()
    assert f() == ["A", "B", "C", "D"]                     # blank: no filter, NaN kept
    assert f(min_rvol=2) == ["B", "C"]                     # below 2 hidden; 2.0 kept; NaN hidden
    assert f(min_rvol=10) == []
    assert f(show="All stocks", min_rvol=10) == ["E"]
    assert f(min_change=3, show="All stocks") == ["C", "D", "E"]


def test_tickers_csv():
    from scanner.filters import tickers_csv
    df = pd.DataFrame({"symbol": ["NFL", "CEMPRO", "M&M"]})
    assert tickers_csv(df) == "NFL,CEMPRO,M&M"
    assert tickers_csv(df, "NSE:") == "NSE:NFL,NSE:CEMPRO,NSE:M&M"
    assert tickers_csv(df.iloc[0:0]) == ""


# ---------- Volume colour (red / green) ----------
def _ema_row(sym, close, open_=None, change=1.0):
    r = {"Symbol": sym, "Price": close, "Exponential moving average, 10, 1 day": close - 1,
         "Exponential moving average, 20, 1 day": close - 1, "Exponential moving average, 25, 1 day": close - 1,
         "Price change %, 1 day": change, "Relative Volume, 1 day": 3.0}
    if open_ is not None:
        r["Open, 1 day"] = open_
    return r


def test_volume_colour_uses_open_tradingview_rule():
    from scanner.filters import apply_ema_filters
    df = pd.DataFrame([
        _ema_row("GREEN", 100, open_=95, change=5),     # close > open
        _ema_row("GAPFADE", 100, open_=108, change=6),  # up vs yesterday but closed below open -> RED
        _ema_row("FLAT", 100, open_=100, change=0.5),   # close == open -> green (TV: close >= open)
        _ema_row("DOWN", 100, open_=102, change=-2),
    ])
    m = _scan_snapshot(df).metrics.set_index("symbol")
    assert m["green_volume"].to_dict() == {"GREEN": 1, "GAPFADE": 0, "FLAT": 1, "DOWN": 0}
    kept = apply_ema_filters(m.reset_index(), exclude_red=True)["symbol"].tolist()
    assert kept == ["GREEN", "FLAT"]
    assert len(apply_ema_filters(m.reset_index(), exclude_red=False)) == 4


def test_volume_colour_fallback_to_change_pct_without_open():
    from scanner.indicators import volume_color_basis
    df = pd.DataFrame([_ema_row("UP", 100, change=2), _ema_row("DN", 100, change=-0.1)])
    rep = _scan_snapshot(df)
    assert rep.metrics.set_index("symbol")["green_volume"].to_dict() == {"UP": 1, "DN": 0}
    assert volume_color_basis(rep.metrics) == "prev_close"


def test_volume_colour_history_mode():
    n = 60
    dates = pd.bdate_range("2025-01-01", periods=n)
    close = np.linspace(100, 110, n)
    df = pd.DataFrame({"symbol": "H", "date": dates, "open": close + 0.5, "close": close, "volume": 1000})
    m = run_scans(load_file(_xlsx(df), filename="x.xlsx"), []).metrics.iloc[0]
    assert m["green_volume"] == 0      # closed below open on the last bar


@pytest.mark.parametrize("tf", ["15 minutes", "1 hour", "1 day"])
def test_tradingview_ema_any_timeframe(tf):
    from scanner.loader import prepare_dataframe
    raw = pd.DataFrame({
        "Symbol": ["AAA"], "Price": [100.3], "Open, 1 day": [99.0],
        f"Exponential moving average, 10, {tf}": [100.2],
        f"Exponential moving average, 20, {tf}": [100.1],
        f"Exponential moving average, 25, {tf}": [100.0],
        "Price change %, 1 day": [1.0], "Relative volume, 1 day": [2.0],
    })
    r = prepare_dataframe(raw)
    assert {"ema_10", "ema_20", "ema_25", "open", "close"} <= set(r.df.columns)
    assert r.ema_timeframe == tf


def test_tradingview_all_15min_columns():
    from scanner.loader import prepare_dataframe
    raw = pd.DataFrame({
        "Symbol": ["AAA"], "Price": [100.3], "Open, 1 day": [99.0],
        "Exponential moving average, 10, 15 minutes": [100.2],
        "Exponential moving average, 20, 15 minutes": [100.1],
        "Exponential moving average, 25, 15 minutes": [100.0],
        "Price change %, 15 minutes": [0.2], "Volume, 15 minutes": [500],
        "Relative volume, 15 minutes": [1.5],
    })
    df = prepare_dataframe(raw).df
    assert {"change_pct", "volume", "relative_volume", "open"} <= set(df.columns)
    assert df.loc[0, "relative_volume"] == 1.5


@pytest.mark.parametrize("order", ["day_first", "15m_first"])
def test_open_matching_ema_timeframe_is_used(order):
    from scanner.loader import prepare_dataframe
    opens = {"Open, 1 day": [90.0], "Open, 15 minutes": [101.0]}
    if order == "15m_first":
        opens = dict(reversed(list(opens.items())))
    raw = pd.DataFrame({
        "Symbol": ["AAA"], "Price": [100.3], **opens,
        "Exponential moving average, 10, 15 minutes": [100.2],
        "Exponential moving average, 20, 15 minutes": [100.1],
        "Exponential moving average, 25, 15 minutes": [100.0],
        "Relative volume, 15 minutes": [1.5],
    })
    r = prepare_dataframe(raw)
    assert r.df.loc[0, "open"] == 101.0  # 15-min candle open, so this bar is red
    assert r.open_timeframe == "15 minutes" and not r.warnings


def test_warns_when_only_daily_open_with_intraday_emas():
    from scanner.loader import prepare_dataframe
    raw = pd.DataFrame({
        "Symbol": ["AAA"], "Price": [100.3], "Open, 1 day": [90.0],
        "Exponential moving average, 10, 15 minutes": [100.2],
        "Exponential moving average, 20, 15 minutes": [100.1],
        "Exponential moving average, 25, 15 minutes": [100.0],
    })
    r = prepare_dataframe(raw)
    assert r.df.loc[0, "open"] == 90.0 and r.open_timeframe == "1 day"
    assert any("Open, 15 minutes" in w for w in r.warnings)


def test_daily_file_unchanged():
    from scanner.loader import prepare_dataframe
    raw = pd.DataFrame({
        "Symbol": ["AAA"], "Price": [100.3], "Open, 1 day": [99.0],
        "Exponential moving average, 10, 1 day": [100.2],
        "Exponential moving average, 20, 1 day": [100.1],
        "Exponential moving average, 25, 1 day": [100.0],
    })
    r = prepare_dataframe(raw)
    assert r.df.loc[0, "open"] == 99.0 and not r.warnings and r.ema_timeframe == "1 day"


def test_day_change_pct_from_1day_column_in_15min_file():
    from scanner.loader import prepare_dataframe
    from scanner.filters import apply_ema_filters
    raw = pd.DataFrame({
        "Symbol": ["AAA", "BBB"], "Price": [100.3, 100.3], "Open, 1 day": [99.0, 99.0],
        "Exponential moving average, 10, 15 minutes": [100.2, 100.2],
        "Exponential moving average, 20, 15 minutes": [100.1, 100.1],
        "Exponential moving average, 25, 15 minutes": [100.0, 100.0],
        "Price change %, 15 minutes": [0.1, 0.9], "Price change %, 1 day": [2.5, 0.4],
    })
    df = prepare_dataframe(raw).df
    assert df["change_pct"].tolist() == [0.1, 0.9]
    assert df["day_change_pct"].tolist() == [2.5, 0.4]
    df = df.assign(collision=1.0, price_above_cluster=1.0)
    assert apply_ema_filters(df, min_change=1.0, change_col="day_change_pct")["symbol"].tolist() == ["AAA"]


def test_day_change_pct_mirrors_change_pct_in_daily_file():
    from scanner.loader import prepare_dataframe
    raw = pd.DataFrame({"Symbol": ["AAA"], "Price": [10.0], "Price change %, 1 day": [1.5]})
    assert prepare_dataframe(raw).df.loc[0, "day_change_pct"] == 1.5
