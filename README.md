# Smart Money Tracker

Personal research dashboard for NSE stocks on daily bars. It detects order blocks, fair value gaps, BOS/CHoCH, and liquidity sweeps, then tracks each zone's status.

Not investment advice.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the tests

```bash
pytest -q
```

## Run the dashboard

On Windows, after setup, double-click `run_dashboard.bat`. Or:

```bash
streamlit run app.py
```

Type an NSE symbol such as `RELIANCE`, `TCS`, or `INFY`. The app fetches data from Yahoo Finance using the `.NS` suffix.

## Files

- `engine.py`: detection and lifecycle logic. No UI code.
- `indicators.py`: EMA 7/13/21, Bollinger Bands (20,2), Keltner Channel (10,2) and consolidation zones (BB inside KC), using TradingView's formulas.
- `inducement.py`: inducement (IDM) candidates, sweeps and their event ledger, following `ICT_SMC_Inducement_Detection_Coding_Specification.pdf`. Profiles A–C and four sweep-confirmation modes; no scoring yet.
- `summary.py`: turns the engine output into the plain-language result and action plan; drops today's unfinished bar.
- `app.py`: Streamlit interface.
- `tv_chart.py`: the price chart, drawn with TradingView Lightweight Charts (open source, loaded from unpkg.com, so it needs internet access).
- `test_engine.py`: unit tests for the FVG rules, pivot confirmation, and FVG lifecycle.
- `test_summary.py`: unit tests for the result summary.
- `test_indicators.py`: unit tests for the indicator maths and consolidation zones.
- `test_inducement.py`: unit tests for inducement detection (spec section 14.1).

## Known limits

- Yahoo Finance data comes from an unofficial library and can be rate-limited or change without notice.
- The NSE MCP data is end-of-day only and is not wired in yet.
- Rules are simple baselines. Inverted FVGs, breakers, scoring, and backtesting are not implemented. Inducement has no evidence score, multi-timeframe ranges or session profiles.
- Symbol lookup is by ticker, not company name.
