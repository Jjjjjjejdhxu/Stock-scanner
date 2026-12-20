# Stock Scanner (MVP)

Upload an Excel/CSV of stocks → get scan results (ranking, per-scan hits, charts, Excel export).

## Run locally
    ./run.sh            # creates .venv on first run, opens http://localhost:8501

## Structure
    app.py               Streamlit UI
    scanner/loader.py    Excel/CSV parsing, column alias mapping, history vs snapshot detection
    scanner/indicators.py SMA/EMA/RSI/MACD/ATR/52W metrics (pure pandas)
    scanner/rules.py     YAML-driven rule engine (AND/OR, compare to value or column, crossovers)
    scanner/engine.py    Runs scans, scores and ranks symbols
    config/scans.yaml    Scan definitions — edit to add/change scans
    sample_data/         Synthetic test files (python scripts/make_sample.py)

## Tests
    .venv/bin/python -m pytest -q

## Deploy
Streamlit Community Cloud → New app → this repo, branch `main`, file `app.py`.
Settings → Sharing → restrict viewers to your email.
