"""
S&P 500 + Nasdaq-100 trade scanner.

Finds stocks where a known setup fired on the latest close, then backtests that
exact setup (with the same stop/target rules) on the stock's own history and on
every stock in the universe. Setups are ranked by measured historical edge, not
by opinion. Nothing here is certain: the numbers are what happened in the past.

The "projection" on each chart is the spread of what prices actually did in the
20 days after every past instance of the same setup, scaled to today's ATR.
It is a range of historical outcomes, not a prediction.

Usage:  python scanner.py            (writes dashboard.html and signals.csv)
"""
import datetime as dt
import io
import json
import os

import numpy as np
import pandas as pd
import requests
import yfinance as yf

YEARS = 5                 # history used for backtests
STOP_ATR = 2.0            # stop = entry - 2 x ATR
TARGET_ATR = 3.0          # target = entry + 3 x ATR
MAX_HOLD = 20             # trading days before a time exit (also the projection length)
RECENT_YEARS = 2          # window for the universe-wide prior (edges have decayed; see research.py)
PRIOR_WEIGHT = 30        # how strongly a stock's small sample is pulled toward the universe-wide rate
MIN_PRICE, MIN_DOLLAR_VOL = 10, 20e6
CHART_BARS = 180          # bars of history shown on each chart
PCTS = [10, 25, 50, 75, 90]

UA = {"User-Agent": "Mozilla/5.0"}

# Own yfinance cache, so a scan never collides with the server's price checks.
_CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache", "scanner")
os.makedirs(_CACHE, exist_ok=True)
yf.set_tz_cache_location(_CACHE)


# ---------------------------------------------------------------- universe
def wiki_table(url, col):
    tables = pd.read_html(io.StringIO(requests.get(url, headers=UA, timeout=30).text))
    for t in tables:
        if col in t.columns:
            return t[col].astype(str).str.replace(".", "-", regex=False).tolist()
    raise ValueError(f"no {col} column at {url}")


def get_universe():
    sp = wiki_table("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", "Symbol")
    rows = requests.get("https://api.nasdaq.com/api/quote/list-type/nasdaq100",
                        headers=UA, timeout=30).json()["data"]["data"]["rows"]
    ndx = [r["symbol"].replace(".", "-") for r in rows]
    index_of = {t: "S&P 500" for t in sp}
    for t in ndx:
        index_of[t] = "S&P 500 + NDX" if t in index_of else "Nasdaq-100"
    return index_of


def download(tickers):
    frames = []
    for i in range(0, len(tickers), 100):
        chunk = tickers[i:i + 100]
        print(f"  downloading {i + 1}-{i + len(chunk)} of {len(tickers)}")
        frames.append(yf.download(chunk, period=f"{YEARS}y", auto_adjust=True,
                                  group_by="ticker", progress=False, threads=True))
    return pd.concat(frames, axis=1)


# ---------------------------------------------------------------- indicators
def rsi(close, n):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def indicators(df, spy_close):
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]
    out = pd.DataFrame(index=df.index)
    out["open"], out["close"], out["high"], out["low"] = df["Open"], c, h, l
    out["sma20"] = c.rolling(20).mean()
    out["sma50"] = c.rolling(50).mean()
    out["sma200"] = c.rolling(200).mean()
    out["rsi2"] = rsi(c, 2)
    out["rsi14"] = rsi(c, 14)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    out["atr"] = tr.rolling(14).mean()
    out["vol_ratio"] = v / v.rolling(50).mean()
    out["dollar_vol"] = (c * v).rolling(20).mean()
    out["high55"] = h.rolling(55).max().shift()
    # 6-month return relative to SPY
    rel = c / spy_close.reindex(c.index)
    out["rs126"] = rel / rel.shift(126) - 1
    return out


# ---------------------------------------------------------------- setups (long only)
SETUP_INFO = {
    "Uptrend pullback (RSI-2 < 5)":
        "Stock is in a long-term uptrend but just had a sharp 2-3 day drop. Bets on a snap-back.",
    "Uptrend dip to 50-day":
        "Stock in an uptrend dipped to its 50-day average today and closed back above it.",
    "55-day breakout on volume":
        "Stock closed at a new 55-day high on 1.5x normal volume while outperforming the S&P 500.",
}


def setups(x):
    uptrend = (x.close > x.sma200) & (x.sma50 > x.sma200)
    return {
        "Uptrend pullback (RSI-2 < 5)":
            uptrend & (x.rsi2 < 5),
        "Uptrend dip to 50-day":
            uptrend & (x.low <= x.sma50) & (x.close > x.sma50) & (x.rsi14 < 50),
        "55-day breakout on volume":
            uptrend & (x.close > x.high55) & (x.vol_ratio > 1.5) & (x.rs126 > 0),
    }


def simulate(x, signal):
    """Trade every non-overlapping signal with the stop/target rules. Returns list of (entry date, R multiple)."""
    c, h, l, atr = x.close.values, x.high.values, x.low.values, x.atr.values
    sig = signal.fillna(False).values
    rs, i, n = [], 0, len(c)
    while i < n - 1:
        if sig[i] and not np.isnan(atr[i]):
            entry, risk = c[i], STOP_ATR * atr[i]
            stop, target = entry - risk, entry + TARGET_ATR * atr[i]
            r, j = None, i + 1
            last = min(i + MAX_HOLD, n - 1)
            if i + MAX_HOLD > n - 1:      # trade hasn't finished yet; don't count it
                break
            while j <= last:
                if l[j] <= stop:           # stop checked first = conservative
                    r = -1.0
                    break
                if h[j] >= target:
                    r = TARGET_ATR / STOP_ATR
                    break
                j += 1
            if r is None:
                r = (c[last] - entry) / risk
                j = last
            rs.append((x.index[i], r))
            i = j + 1
        else:
            i += 1
    return rs


def forward_paths(x, signal):
    """Price move on each of the next MAX_HOLD days after every signal, in ATRs. Shape (signals, MAX_HOLD)."""
    c, atr = x.close.values, x.atr.values
    idx = np.where(signal.fillna(False).values)[0]
    idx = idx[idx + MAX_HOLD < len(c)]
    idx = idx[atr[idx] > 0]               # also drops NaN ATR
    if len(idx) == 0:
        return np.empty((0, MAX_HOLD))
    steps = np.arange(1, MAX_HOLD + 1)
    paths = (c[idx[:, None] + steps] - c[idx, None]) / atr[idx, None]
    return paths[np.isfinite(paths).all(axis=1)]


def stats(rs):
    rs = np.array(rs)
    if len(rs) == 0:
        return 0, np.nan, np.nan
    return len(rs), (rs > 0).mean(), rs.mean()


# ---------------------------------------------------------------- chart data
def candles(x):
    tail = x.tail(CHART_BARS)
    t = [d.strftime("%Y-%m-%d") for d in tail.index]
    ohlc = [dict(time=d, open=round(o, 2), high=round(h, 2), low=round(l, 2), close=round(c, 2))
            for d, o, h, l, c in zip(t, tail.open, tail.high, tail.low, tail.close)]
    line = lambda s: [dict(time=d, value=round(v, 2)) for d, v in zip(t, s) if not np.isnan(v)]
    return dict(candles=ohlc, sma50=line(tail.sma50), sma200=line(tail.sma200))


def projection(last_date, entry, atr, paths):
    """Percentile bands of historical forward paths, scaled to today's price and ATR."""
    if len(paths) == 0:
        return None
    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range(last_date, periods=MAX_HOLD + 1)[1:]]
    start = last_date.strftime("%Y-%m-%d")
    bands = {}
    for p in PCTS:
        vals = np.percentile(paths, p, axis=0)
        bands[f"p{p}"] = [dict(time=start, value=round(entry, 2))] + [
            dict(time=d, value=round(entry + v * atr, 2)) for d, v in zip(dates, vals)]
    end = paths[:, -1]
    bands["upProb"] = float((end > 0).mean())
    bands["samples"] = int(len(paths))
    return bands


# ---------------------------------------------------------------- main
def main():
    print("Loading index members...")
    index_of = get_universe()
    tickers = sorted(index_of)
    print(f"{len(tickers)} tickers")

    spy_df = yf.download("SPY", period=f"{YEARS}y", auto_adjust=True, progress=False)
    spy_df.columns = spy_df.columns.get_level_values(0)
    data = download(tickers)
    # Setups are defined on completed daily bars: drop today's bar while the market is still trading.
    now = pd.Timestamp.now(tz="America/New_York")
    if now.time() < dt.time(16, 15):
        spy_df = spy_df[spy_df.index.date < now.date()]
        data = data[data.index.date < now.date()]
    spy = spy_df["Close"]

    per_stock, pooled, pooled_paths = [], {}, {}
    for t in tickers:
        try:
            df = data[t].dropna()
        except KeyError:
            continue
        if len(df) < 300:
            continue
        x = indicators(df, spy)
        last = x.iloc[-1]
        liquid = last.close >= MIN_PRICE and last.dollar_vol >= MIN_DOLLAR_VOL
        for name, sig in setups(x).items():
            trades = simulate(x, sig)
            rs = [r for _, r in trades]
            pooled.setdefault(name, []).extend(trades)
            pooled_paths.setdefault(name, []).append(forward_paths(x, sig))
            if liquid and bool(sig.iloc[-1]):
                per_stock.append(dict(ticker=t, index=index_of[t], setup=name, rs=rs, x=x,
                                      close=last.close, atr=last.atr, rsi14=last.rsi14,
                                      rs126=last.rs126))

    # These edges have faded over time (see research.py), so the prior every signal is pulled
    # toward is the last RECENT_YEARS of trades, not the full history.
    cutoff = spy.index[-1] - pd.DateOffset(years=RECENT_YEARS)
    pooled_stats = {k: stats([r for _, r in v]) for k, v in pooled.items()}
    recent_stats = {k: stats([r for d, r in v if d >= cutoff]) for k, v in pooled.items()}
    pooled_paths = {k: np.vstack(v) for k, v in pooled_paths.items()}

    # Market: SPY's own history, split by whether it was above its 200-day average.
    spy_x = indicators(spy_df, spy)
    spy_up_series = spy_x.close > spy_x.sma200
    market_up = bool(spy_up_series.iloc[-1])
    same_regime = spy_up_series if market_up else ~spy_up_series
    spy_paths = forward_paths(spy_x, same_regime & spy_x.sma200.notna())
    as_of = spy.index[-1]
    market = dict(
        up=market_up,
        close=round(float(spy_x.close.iloc[-1]), 2),
        sma200=round(float(spy_x.sma200.iloc[-1]), 2),
        chart=candles(spy_x),
        proj=projection(as_of, float(spy_x.close.iloc[-1]), float(spy_x.atr.iloc[-1]), spy_paths),
    )

    signals = []
    for p in per_stock:
        n, win, exp = stats(p["rs"])
        pn, pwin, pexp = recent_stats[p["setup"]]
        wins = int((np.array(p["rs"]) > 0).sum()) if n else 0
        # Blend the stock's own record with the recent universe-wide record for this setup.
        win_adj = (wins + PRIOR_WEIGHT * pwin) / (n + PRIOR_WEIGHT)
        exp_adj = ((exp * n if n else 0) + PRIOR_WEIGHT * pexp) / (n + PRIOR_WEIGHT)
        # No market-regime penalty: research.py found these setups did no worse when SPY was below its 200-day.
        score = exp_adj + 0.1 * np.clip(p["rs126"], -0.5, 0.5)
        entry, atr = float(p["close"]), float(p["atr"])
        signals.append(dict(
            ticker=p["ticker"], index=p["index"], setup=p["setup"], about=SETUP_INFO[p["setup"]],
            entry=round(entry, 2), stop=round(entry - STOP_ATR * atr, 2),
            target=round(entry + TARGET_ATR * atr, 2), atr=round(atr, 2),
            stockTrades=n, stockWin=None if np.isnan(win) else float(win),
            stockExp=None if np.isnan(exp) else float(exp),
            win=float(win_adj), exp=float(exp_adj), score=float(score),
            rs6m=float(p["rs126"]), rsi14=float(p["rsi14"]),
            chart=candles(p["x"]),
            proj=projection(p["x"].index[-1], entry, atr, pooled_paths[p["setup"]]),
        ))
    signals.sort(key=lambda s: s["score"], reverse=True)

    pd.DataFrame([{k: v for k, v in s.items() if k not in ("chart", "proj", "about")} for s in signals]) \
        .to_csv("signals.csv", index=False)

    payload = dict(
        asOf=as_of.strftime("%Y-%m-%d"), universe=len(tickers), years=YEARS,
        stopAtr=STOP_ATR, targetAtr=TARGET_ATR, maxHold=MAX_HOLD,
        market=market, signals=signals,
        recentYears=RECENT_YEARS,
        setups=[dict(name=k, trades=n, win=float(w), exp=float(e), recentTrades=recent_stats[k][0],
                     recentWin=float(recent_stats[k][1]), recentExp=float(recent_stats[k][2]))
                for k, (n, w, e) in pooled_stats.items()],
    )
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard_template.html"), encoding="utf-8") as f:
        page = f.read().replace("/*__DATA__*/null", json.dumps(payload))
    # Write to a temp file first so a running server never serves a half-written page.
    with open("dashboard.html.tmp", "w", encoding="utf-8") as f:
        f.write(page)
    os.replace("dashboard.html.tmp", "dashboard.html")
    with open("last_scan.json", "w", encoding="utf-8") as f:
        json.dump({"asOf": payload["asOf"], "marketUp": market_up}, f)

    print(f"\n{len(signals)} live signals. Wrote dashboard.html and signals.csv")
    for s in signals[:15]:
        print(f"  {s['ticker']:6} {s['setup']:30} entry {s['entry']:>9.2f}  stop {s['stop']:>9.2f}  "
              f"target {s['target']:>9.2f}  win {s['win']:.0%}  avg {s['exp']:+.2f}R")


if __name__ == "__main__":
    main()
