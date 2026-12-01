"""
Always-on dashboard server with paper trading and an auto-trader.

    python server.py        then open http://localhost:8765

- Serves dashboard.html and re-runs scanner.py after every market close, so the
  setups are always for the latest trading day.
- Paper trading: a fake-money account (paper_account.json). Buys and sells fill at
  the latest Yahoo Finance price plus simulated slippage. Every 30 seconds during
  market hours open positions are checked and closed at their stop, target, or
  after the max holding period.
- Auto-trader (off by default): once per trading day, shortly after the open, it
  buys the best-scoring setups from the latest scan, sized so a stop-out loses a
  fixed % of the account, skipping any setup whose price has already run away
  from the planned entry.
Fills are simulated: no real orders are ever sent anywhere.
"""
import csv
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
from urllib.parse import parse_qs, urlparse
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = 8765
ACCOUNT_FILE = os.path.join(HERE, "paper_account.json")
SCAN_FILE = os.path.join(HERE, "last_scan.json")
SIGNALS_FILE = os.path.join(HERE, "signals.csv")
START_CASH = 100_000.0
MAX_HOLD = 20              # trading days, same as scanner.py
CHECK_EVERY = 30           # seconds between stop/target checks
SLIPPAGE = 0.0005          # 0.05% worse fill on every buy and sell
BOT_START = dt.time(9, 45) # let the opening auction settle before the bot buys
ET = ZoneInfo("America/New_York")
TICKER_RE = re.compile(r"^[A-Z][A-Z.\-]{0,9}$")

# yfinance keeps a small SQLite cache; sharing it with a running scanner.py made downloads fail
# with "no such table: _tz_kv". Give the server its own.
os.makedirs(os.path.join(HERE, ".cache", "server"), exist_ok=True)
yf.set_tz_cache_location(os.path.join(HERE, ".cache", "server"))

DEFAULT_BOT = {
    "enabled": False,
    "riskPct": 1.0,          # % of account lost if a trade hits its stop
    "maxPositions": 8,
    "maxPositionPct": 20.0,  # cap on one position's size, % of account
    "minWin": 0.42,          # skip setups whose blended historical win rate is below this
    "minExp": 0.05,          # ...or whose average result (R) is at or below this; covers slippage
    "maxChaseAtr": 0.5,      # skip if price is already this many ATRs above the planned entry
    "onlyUptrend": False,    # no new buys while SPY is below its 200-day average (research.py: didn't help)
    "earningsDays": 10,      # skip stocks reporting earnings within this many calendar days (0 = off)
    "lastRunDay": None,
}

lock = threading.Lock()
scan_state = {"running": False, "lastRun": None, "error": None}


# ---------------------------------------------------------------- market clock
def now_et():
    return dt.datetime.now(ET)


def stamp():
    return now_et().isoformat(timespec="seconds")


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


INTRADAY_PERIOD = {"1m": "2d", "5m": "5d", "15m": "1mo"}
_intraday_cache = {}


def intraday(ticker, interval):
    """Regular-hours candles from Yahoo (about 20 seconds behind), cached 10 seconds.
    Times are New York wall-clock seconds, which is what the dashboard's chart expects."""
    key = (ticker, interval)
    hit = _intraday_cache.get(key)
    if hit and time.time() - hit[1] < 10:
        return hit[0]
    df = yf.download(ticker, period=INTRADAY_PERIOD[interval], interval=interval, progress=False,
                     auto_adjust=False, multi_level_index=False).dropna()
    wall = df.index.tz_convert(ET).tz_localize(None)
    secs = ((wall - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)).tolist()
    bars = [{"time": t, "open": round(o, 2), "high": round(h, 2), "low": round(l, 2), "close": round(c, 2), "volume": int(v)}
            for t, o, h, l, c, v in zip(secs, df.Open, df.High, df.Low, df.Close, df.Volume)]
    _intraday_cache[key] = (bars, time.time())
    return bars


# ---------------------------------------------------------------- account
def new_account(cash, bot=None):
    return {"startCash": cash, "cash": cash, "positions": [], "closed": [], "equity": [],
            "bot": {**DEFAULT_BOT, **(bot or {}), "lastRunDay": None}, "log": []}


def load():
    try:
        with open(ACCOUNT_FILE, encoding="utf-8") as f:
            acct = json.load(f)
    except FileNotFoundError:
        acct = new_account(START_CASH)
    acct["bot"] = {**DEFAULT_BOT, **acct.get("bot", {})}
    acct.setdefault("log", [])
    return acct


def save(acct):
    tmp = ACCOUNT_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(acct, f, indent=1)
    # OneDrive or antivirus can briefly lock the file; retry instead of crashing.
    for attempt in range(10):
        try:
            os.replace(tmp, ACCOUNT_FILE)
            return
        except PermissionError:
            time.sleep(0.2 * (attempt + 1))
    raise PermissionError(f"Couldn't save {ACCOUNT_FILE}")


def log(acct, msg):
    acct["log"].insert(0, {"t": stamp(), "msg": msg})
    del acct["log"][300:]
    print(f"[{now_et():%H:%M:%S}] {msg}")


def open_position(acct, ticker, shares, px, stop, target, setup=None, by="you"):
    fill = round(px * (1 + SLIPPAGE), 2)
    cost = shares * fill
    if cost > acct["cash"]:
        raise ValueError(f"Not enough cash: need ${cost:,.2f}, have ${acct['cash']:,.2f}")
    acct["cash"] -= cost
    pos = {"id": uuid.uuid4().hex[:8], "ticker": ticker, "shares": shares, "entry": fill,
           "stop": stop, "target": target, "setup": setup, "by": by, "opened": stamp()}
    acct["positions"].append(pos)
    log(acct, f"BUY {shares} {ticker} @ ${fill:,.2f}" + (f" (stop ${stop:,.2f}, target ${target:,.2f})" if stop and target else "")
        + f" by {by}")
    return pos


def close_position(acct, pos, px, reason):
    fill = round(px * (1 - SLIPPAGE), 2)
    acct["positions"].remove(pos)
    acct["cash"] += pos["shares"] * fill
    pnl = (fill - pos["entry"]) * pos["shares"]
    risk = (pos["entry"] - pos["stop"]) * pos["shares"] if pos.get("stop") else None
    acct["closed"].insert(0, {**pos, "exit": fill, "closed": stamp(), "reason": reason, "pnl": round(pnl, 2),
                              "r": round(pnl / risk, 2) if risk else None})
    log(acct, f"SELL {pos['shares']} {pos['ticker']} @ ${fill:,.2f}: {reason}, P&L {'+' if pnl >= 0 else '-'}${abs(pnl):,.2f}")
    return fill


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
        "positions": positions, "closed": acct["closed"][:200], "equityHistory": acct["equity"][-2000:],
        "bot": acct["bot"], "log": acct["log"][:100], "stats": stats(acct["closed"]),
        "dayStart": acct.get("dayStart"),
    }


def stats(closed):
    """Live paper results per setup, so the strategy can be judged on its own trades."""
    groups = {}
    for c in closed:
        groups.setdefault(c.get("setup") or "Manual", []).append(c)
    out = []
    for name, cs in groups.items():
        rs = [c["r"] for c in cs if c.get("r") is not None]
        out.append({"setup": name, "trades": len(cs), "win": sum(c["pnl"] > 0 for c in cs) / len(cs),
                    "pnl": round(sum(c["pnl"] for c in cs), 2), "avgR": round(float(np.mean(rs)), 2) if rs else None})
    return sorted(out, key=lambda s: -s["trades"])


# ---------------------------------------------------------------- auto-trader
def read_signals():
    try:
        with open(SIGNALS_FILE, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    except FileNotFoundError:
        return []
    for r in rows:
        for k in ("entry", "stop", "target", "atr", "win", "exp", "score"):
            r[k] = float(r[k])
    return sorted(rows, key=lambda r: -r["score"])


def next_earnings(ticker):
    """Next earnings date from Yahoo, or None if unknown."""
    try:
        dates = yf.Ticker(ticker).calendar.get("Earnings Date") or []
        upcoming = [d for d in dates if d >= now_et().date()]
        return min(upcoming) if upcoming else None
    except Exception:
        return None


def market_up():
    try:
        with open(SCAN_FILE, encoding="utf-8") as f:
            return json.load(f).get("marketUp", True)
    except (FileNotFoundError, ValueError):
        return True


def run_bot(acct):
    """Buy today's best setups once per trading day. Caller holds the lock and saves."""
    bot, today = acct["bot"], now_et().date().isoformat()
    bot["lastRunDay"] = today
    as_of = scanned_as_of()
    if as_of is None or as_of < latest_close_date():
        log(acct, f"Bot: scan is out of date (as of {as_of}), skipping today's entries")
        return
    if bot["onlyUptrend"] and not market_up():
        log(acct, "Bot: S&P 500 is below its 200-day average, no new buys today")
        return
    held = {p["ticker"] for p in acct["positions"]}
    candidates = [s for s in read_signals() if s["ticker"] not in held]
    slots = bot["maxPositions"] - len(acct["positions"])
    if slots <= 0:
        log(acct, "Bot: already at max positions, no new entries")
        return
    if not candidates:
        log(acct, "Bot: no new setups today")
        return
    prices = quotes([s["ticker"] for s in candidates])
    equity = snapshot(acct, quotes(list(held)) if held else {})["equity"]
    bought = 0
    for s in candidates:
        if bought >= slots:
            break
        t, px = s["ticker"], prices.get(s["ticker"])
        why = None
        if s["win"] < bot["minWin"]:
            why = f"win rate {s['win']:.1%} below {bot['minWin']:.1%}"
        elif s["exp"] <= bot["minExp"]:
            why = f"avg result {s['exp']:+.2f}R not above {bot['minExp']:+.2f}R"
        elif px is None:
            why = "no price"
        elif px <= s["stop"]:
            why = f"price ${px:,.2f} already below stop"
        elif px >= s["target"]:
            why = f"price ${px:,.2f} already above target"
        elif px - s["entry"] > bot["maxChaseAtr"] * s["atr"]:
            why = f"price ${px:,.2f} ran {(px - s['entry']) / s['atr']:.1f} ATR past entry ${s['entry']:,.2f}"
        elif bot["earningsDays"] and (e := next_earnings(t)) and (e - now_et().date()).days <= bot["earningsDays"]:
            why = f"earnings on {e:%b %d} could jump past the stop"
        if why:
            log(acct, f"Bot: skip {t}: {why}")
            continue
        risk_per_share = px * (1 + SLIPPAGE) - s["stop"]
        # Cap each position at an equal share of the account so the first few picks can't use up
        # all the cash (1% risk with a ~5% stop is a 20% position, and 8 of those don't fit).
        size_cap = min(bot["maxPositionPct"], 98 / bot["maxPositions"])
        shares = int(min(equity * bot["riskPct"] / 100 / risk_per_share,
                         equity * size_cap / 100 / px,
                         acct["cash"] / (px * (1 + SLIPPAGE))))
        if shares <= 0:
            log(acct, f"Bot: skip {t}: not enough cash")
            continue
        open_position(acct, t, shares, px, s["stop"], s["target"], s["setup"], by="bot")
        bought += 1
    log(acct, f"Bot: done for today, {bought} new position{'s' if bought != 1 else ''}")


# ---------------------------------------------------------------- monitor
def monitor():
    """During market hours: run the bot once a day, then enforce stops / targets / time limits."""
    last_equity_log, warned = 0, {}
    while True:
        try:
            t = now_et()
            if not market_open(t) and t.weekday() < 5 and t.time() >= dt.time(16, 0):
                with lock:
                    acct = load()
                    ds = acct.get("dayStart") or {}
                    if ds.get("day") == t.date().isoformat() and not ds.get("summarized"):
                        prices = quotes([p["ticker"] for p in acct["positions"]]) if acct["positions"] else {}
                        eq = snapshot(acct, prices)["equity"]
                        today = [c for c in acct["closed"] if c["closed"].startswith(ds["day"])]
                        log(acct, f"Day summary: account ${eq:,.2f} ({eq - ds['equity']:+,.2f} today), "
                                  f"{len(today)} trades closed, {len(acct['positions'])} open")
                        ds["summarized"] = True
                        save(acct)
            if market_open():
                with lock:
                    acct = load()
                    bot = acct["bot"]
                    if bot["enabled"] and bot["lastRunDay"] != now_et().date().isoformat() and now_et().time() >= BOT_START:
                        run_bot(acct)
                    prices = quotes([p["ticker"] for p in acct["positions"]]) if acct["positions"] else {}
                    today = now_et().date()
                    for p in list(acct["positions"]):
                        px = prices.get(p["ticker"])
                        if px is None:
                            # A missed price means a missed stop, so say so (at most every 10 minutes).
                            if time.time() - warned.get(p["ticker"], 0) > 600:
                                log(acct, f"Warning: couldn't get a price for {p['ticker']}, stop/target not checked")
                                warned[p["ticker"]] = time.time()
                            continue
                        held = np.busday_count(dt.date.fromisoformat(p["opened"][:10]), today)
                        if p.get("stop") and px <= p["stop"]:
                            close_position(acct, p, px, "Stop loss")
                        elif p.get("target") and px >= p["target"]:
                            close_position(acct, p, px, "Take profit")
                        elif held >= MAX_HOLD:
                            close_position(acct, p, px, f"Time exit ({MAX_HOLD} days)")
                    eq = snapshot(acct, prices)["equity"]
                    if (acct.get("dayStart") or {}).get("day") != today.isoformat():
                        acct["dayStart"] = {"day": today.isoformat(), "equity": eq}
                    if time.time() - last_equity_log > 300:
                        acct["equity"].append({"t": stamp(), "v": eq})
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
        scan_state.update(running=False, lastRun=stamp())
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
        if self.path.startswith("/api/intraday?"):
            q = parse_qs(urlparse(self.path).query)
            t = q.get("t", [""])[0].upper().replace(".", "-")
            iv = q.get("i", ["1m"])[0]
            if not TICKER_RE.match(t) or iv not in INTRADAY_PERIOD:
                return self.send_json({"error": "Bad ticker or interval"}, 400)
            bars = intraday(t, iv)
            return self.send_json({"bars": bars} if bars else {"error": f"No intraday data for {t}"}, 200 if bars else 404)
        # Only serve the dashboard itself, not the account file or source.
        if self.path.split("?")[0] != "/dashboard.html":
            return self.send_error(404)
        return super().do_GET()

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            route = {"/api/buy": self.buy, "/api/close": self.close, "/api/update": self.update,
                     "/api/reset": self.reset, "/api/rescan": self.rescan, "/api/bot": self.bot,
                     "/api/botrun": self.botrun}.get(self.path)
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
            pos = open_position(acct, ticker, shares, px, stop, target, b.get("setup"))
            save(acct)
        return self.send_json({"ok": True, "price": pos["entry"], "marketOpen": market_open()})

    def close(self, b):
        with lock:
            acct = load()
            pos = next(p for p in acct["positions"] if p["id"] == b["id"])
            px = quotes([pos["ticker"]]).get(pos["ticker"])
            if px is None:
                raise ValueError(f"Couldn't get a price for {pos['ticker']}")
            fill = close_position(acct, pos, px, str(b.get("reason") or "Closed by you")[:80])
            save(acct)
        return self.send_json({"ok": True, "price": fill})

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
            bot = load()["bot"]
            acct = new_account(cash, {**bot, "enabled": False})
            log(acct, f"Account reset to ${cash:,.2f}")
            save(acct)
        return self.send_json({"ok": True})

    def rescan(self, b):
        threading.Thread(target=run_scan, daemon=True).start()
        return self.send_json({"ok": True})

    def botrun(self, b):
        """Re-check today's setups now (e.g. after changing settings). Already-held stocks are skipped."""
        if not market_open():
            raise ValueError("The market is closed; the bot runs during market hours")
        with lock:
            acct = load()
            n = len(acct["log"])
            run_bot(acct)
            new = acct["log"][:len(acct["log"]) - n]
            save(acct)
        msg = new[0]["msg"].replace("Bot: ", "") if new else "nothing to do"
        return self.send_json({"ok": True, "summary": msg[:1].upper() + msg[1:] + ". Details are in the log below."})

    def bot(self, b):
        """Change auto-trader settings. Numbers are range-checked so a typo can't bet the account."""
        limits = {"riskPct": (0.1, 5), "maxPositions": (1, 30), "maxPositionPct": (1, 100),
                  "minWin": (0, 1), "minExp": (-1, 2), "maxChaseAtr": (0, 5), "earningsDays": (0, 60)}
        with lock:
            acct = load()
            bot = acct["bot"]
            for k, (lo, hi) in limits.items():
                if k in b and b[k] is not None:
                    v = float(b[k])
                    if not lo <= v <= hi:
                        raise ValueError(f"{k} must be between {lo} and {hi}")
                    bot[k] = int(v) if k in ("maxPositions", "earningsDays") else v
            if "onlyUptrend" in b:
                bot["onlyUptrend"] = bool(b["onlyUptrend"])
            if "enabled" in b and bool(b["enabled"]) != bot["enabled"]:
                bot["enabled"] = bool(b["enabled"])
                log(acct, "Bot turned " + ("ON" if bot["enabled"] else "OFF"))
            save(acct)
        return self.send_json({"ok": True, "bot": bot})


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
