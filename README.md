# Cluade-Trading

Scans the S&P 500 and Nasdaq-100 for buy setups, backtests each one, and shows entry, stop loss,
take profit and a historical outcome range on a dashboard. Includes fake-money paper trading.

## Run

```
pip install pandas yfinance lxml requests tzdata
python server.py
```

Open http://localhost:8765. The server rescans after every market close, and during market hours it
checks paper positions every 30 seconds, closing them at their stop, target, or after 20 trading days.

`python scanner.py` alone builds `dashboard.html` without the server (no paper trading).

Not financial advice. Backtests show past results only; paper fills are simulated at Yahoo Finance prices.
