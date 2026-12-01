"""
Always-on dashboard server with paper trading.

    python server.py        then open http://localhost:8765

- Serves dashboard.html and re-runs scanner.py after every market close, so the
  setups are always for the latest trading day.
- Paper trading: a fake-money account (paper_account.json). Buys and sells fill at
  the latest Yahoo Finance price. Every 30 seconds during market hours open
  positions are checked and closed automatically at their stop, target, or after
  the max holding period.
Fills are simulated: no real orders are ever sent anywhere.
"""
import datetime as dt
import json
import os
import re
import subprocess
import sys
import threading
import time
import traceback
import uuid
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = 8765
ACCOUNT_FILE = os.path.join(HERE, "paper_account.json")
SCAN_FILE = os.path.join(HERE, "last_scan.json")
START_CASH = 100_000.0
MAX_HOLD = 20              # trading days, same as scanner.py
CHECK_EVERY = 30           # seconds between stop/target checks
ET = ZoneInfo("America/New_York")
TICKER_RE = re.compile(r"^[A-Z][A-Z.\-]{0,9}$")

lock = threading.Lock()
scan_state = {"running": False, "lastRun": None, "error": None}


# ---------------------------------------------------------------- market clock
def now_et():
    return dt.datetime.now(ET)


def market_open(t=None):
    t = t or now_et()
    return t.weekday() < 5 and dt.time(9, 30) <= t.time() < dt.time(16, 0)


def latest_close_date():
    """The trading day whose close the dashboard should show (ignores holidays)."""
    t = now_et()
    d = t.date()
    if t.weekday() >= 5 or t.time() < dt.time(16, 15):
        d -= dt.timedelta(days=1)
    while d.weekday() >= 5:
        d -= dt.timedelta(days=1)
    return d


# ---------------------------------------------------------------- prices
_quote_cache = {}


def quotes(tickers):
    """Latest price per ticker, cached for 15 seconds."""
    tickers = sorted(set(tickers))
    fresh = {t: p for t, (p, at) in _quote_cache.items() if t in tickers and time.time() - at < 15}
    need = [t for t in tickers if t not in fresh]
    if need:
        for period, interval in (("1d", "1m"), ("5d", "1d")):
            try:
                df = yf.download(need, period=period, interval=interval, progress=False, auto_adjust=False)["Close"]
            except Exception:
                continue
            if isinstance(df, pd.Series):
                df = df.to_frame(need[0])
            last = df.ffill().iloc[-1] if len(df) else pd.Series(dtype=float)
            for t in list(need):
                if t in last and not pd.isna(last[t]):
                    fresh[t] = float(last[t])
                    _quote_cache[t] = (fresh[t], time.time())
                    need.remove(t)
            if not need:
                break
    return fresh


# ---------------------------------------------------------------- account
def load():
    try:
        with open(ACCOUNT_FILE, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return new_account(START_CASH)


def new_account(cash):
    return {"startCash": cash, "cash": cash, "positions": [], "closed": [], "equity": []}


def save(acct):
    tmp = ACCOUNT_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(acct, f, indent=1)
    os.replace(tmp, ACCOUNT_FILE)


def close_position(acct, pos, price, reason):
    acct["positions"].remove(pos)
    acct["cash"] += pos["shares"] * price
    pnl = (price - pos["entry"]) * pos["shares"]
    acct["closed"].insert(0, {**pos, "exit": round(price, 2), "closed": now_et().isoformat(timespec="seconds"),
                              "reason": reason, "pnl": round(pnl, 2)})


def snapshot(acct, prices):
    positions = []
    for p in acct["positions"]:
        last = prices.get(p["ticker"], p["entry"])
        positions.append({**p, "last": round(last, 2), "value": round(last * p["shares"], 2),
                          "pnl": round((last - p["entry"]) * p["shares"], 2)})
    invested = sum(p["value"] for p in positions)
    equity = acct["cash"] + invested
    return {
        "startCash": acct["startCash"], "cash": round(acct["cash"], 2), "equity": round(equity, 2),
        "openPnl": round(sum(p["pnl"] for p in positions), 2),
        "realizedPnl": round(sum(c["pnl"] for c in acct["closed"]), 2),
        "positions": positions, "closed": acct["closed"][:100], "equityHistory": acct["equity"][-500:],
    }


def monitor():
    """Close positions at stop / target / time limit while the market is open."""
    last_equity_log = 0
    while True:
        try:
            if market_open():
                with lock:
                    acct = load()
                    if acct["positions"]:
                        prices = quotes([p["ticker"] for p in acct["positions"]])
                        today = now_et().date()
                        for p in list(acct["positions"]):
                            px = prices.get(p["ticker"])
                            if px is None:
                                continue
                            held = np.busday_count(dt.date.fromisoformat(p["opened"][:10]), today)
                            if p.get("stop") and px <= p["stop"]:
                                close_position(acct, p, px, "Stop loss")
                            elif p.get("target") and px >= p["target"]:
                                close_position(acct, p, px, "Take profit")
                            elif held >= MAX_HOLD:
                                close_position(acct, p, px, f"Time exit ({MAX_HOLD} days)")
                        if time.time() - last_equity_log > 300:
                            snap = snapshot(acct, prices)
                            acct["equity"].append({"t": now_et().isoformat(timespec="minutes"), "v": snap["equity"]})
                            last_equity_log = time.time()
                        save(acct)
        except Exception:
            traceback.print_exc()
        time.sleep(CHECK_EVERY)


# ---------------------------------------------------------------- scanning
def scanned_as_of():
    try:
        with open(SCAN_FILE, encoding="utf-8") as f:
            return dt.date.fromisoformat(json.load(f)["asOf"])
    except (FileNotFoundError, KeyError, ValueError):
        return None


def run_scan():
    if scan_state["running"]:
        return
    scan_state.update(running=True, error=None)
    print(f"[{now_et():%Y-%m-%d %H:%M}] scanning...")
    try:
        r = subprocess.run([sys.executable, "scanner.py"], cwd=HERE, capture_output=True, text=True)
        if r.returncode != 0:
            scan_state["error"] = r.stderr.strip().splitlines()[-1] if r.stderr.strip() else "scan failed"
            print(r.stderr)
    finally:
        scan_state.update(running=False, lastRun=now_et().isoformat(timespec="seconds"))
        print(f"[{now_et():%Y-%m-%d %H:%M}] scan finished, data as of {scanned_as_of()}")


def scheduler():
    """Rescan whenever a newer market close is available (retries at most hourly, e.g. on holidays)."""
    last_try = 0
    while True:
        have = scanned_as_of()
        if (have is None or have < latest_close_date()) and time.time() - last_try > 3600:
            last_try = time.time()
            run_scan()
        time.sleep(300)


# ---------------------------------------------------------------- http
class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=HERE, **kw)

    def log_message(self, *a):
        pass

    def send_json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self.path = "/dashboard.html"
        if self.path == "/api/state":
            with lock:
                acct = load()
                prices = quotes([p["ticker"] for p in acct["positions"]]) if acct["positions"] else {}
                snap = snapshot(acct, prices)
            as_of = scanned_as_of()
            return self.send_json({**snap, "marketOpen": market_open(),
                                   "scan": {**scan_state, "asOf": as_of.isoformat() if as_of else None}})
        if self.path.startswith("/api/quote/"):
            t = self.path.rsplit("/", 1)[1].upper()
            if not TICKER_RE.match(t):
                return self.send_json({"error": "Bad ticker"}, 400)
            px = quotes([t.replace(".", "-")]).get(t.replace(".", "-"))
            return self.send_json({"ticker": t, "price": px} if px else {"error": f"No price for {t}"}, 200 if px else 404)
        # Only serve the dashboard itself, not the account file or source.
        if self.path.split("?")[0] != "/dashboard.html":
            return self.send_error(404)
        return super().do_GET()

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            route = {"/api/buy": self.buy, "/api/close": self.close, "/api/update": self.update,
                     "/api/reset": self.reset, "/api/rescan": self.rescan}.get(self.path)
            if not route:
                return self.send_error(404)
            return route(body)
        except StopIteration:
            return self.send_json({"error": "That position no longer exists"}, 404)
        except (ValueError, KeyError, TypeError) as e:
            return self.send_json({"error": str(e)}, 400)

    def buy(self, b):
        ticker = str(b["ticker"]).upper().replace(".", "-")
        if not TICKER_RE.match(ticker):
            raise ValueError("Bad ticker")
        shares = int(b["shares"])
        if shares <= 0:
            raise ValueError("Shares must be at least 1")
        stop = float(b["stop"]) if b.get("stop") else None
        target = float(b["target"]) if b.get("target") else None
        px = quotes([ticker]).get(ticker)
        if px is None:
            raise ValueError(f"Couldn't get a price for {ticker}")
        if stop and stop >= px:
            raise ValueError(f"Stop {stop:.2f} must be below the current price {px:.2f}")
        if target and target <= px:
            raise ValueError(f"Target {target:.2f} must be above the current price {px:.2f}")
        with lock:
            acct = load()
            cost = shares * px
            if cost > acct["cash"]:
                raise ValueError(f"Not enough cash: need ${cost:,.2f}, have ${acct['cash']:,.2f}")
            acct["cash"] -= cost
            acct["positions"].append({"id": uuid.uuid4().hex[:8], "ticker": ticker, "shares": shares,
                                      "entry": round(px, 2), "stop": stop, "target": target,
                                      "setup": b.get("setup"), "opened": now_et().isoformat(timespec="seconds")})
            save(acct)
        return self.send_json({"ok": True, "price": round(px, 2), "marketOpen": market_open()})

    def close(self, b):
        with lock:
            acct = load()
            pos = next(p for p in acct["positions"] if p["id"] == b["id"])
            px = quotes([pos["ticker"]]).get(pos["ticker"])
            if px is None:
                raise ValueError(f"Couldn't get a price for {pos['ticker']}")
            close_position(acct, pos, px, "Closed by you")
            save(acct)
        return self.send_json({"ok": True, "price": round(px, 2)})

    def update(self, b):
        with lock:
            acct = load()
            pos = next(p for p in acct["positions"] if p["id"] == b["id"])
            pos["stop"] = float(b["stop"]) if b.get("stop") else None
            pos["target"] = float(b["target"]) if b.get("target") else None
            save(acct)
        return self.send_json({"ok": True})

    def reset(self, b):
        cash = float(b.get("cash") or START_CASH)
        if cash <= 0:
            raise ValueError("Starting cash must be positive")
        with lock:
            save(new_account(cash))
        return self.send_json({"ok": True})

    def rescan(self, b):
        threading.Thread(target=run_scan, daemon=True).start()
        return self.send_json({"ok": True})


def main():
    if sys.stdout is None:      # started hidden with pythonw (auto-start): log to a file instead
        sys.stdout = sys.stderr = open(os.path.join(HERE, "server.log"), "a", buffering=1, encoding="utf-8")
    threading.Thread(target=scheduler, daemon=True).start()
    threading.Thread(target=monitor, daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Dashboard running at http://localhost:{PORT}  (Ctrl+C to stop)")
    server.serve_forever()


if __name__ == "__main__":
    main()
