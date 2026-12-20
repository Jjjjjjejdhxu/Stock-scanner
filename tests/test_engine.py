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
