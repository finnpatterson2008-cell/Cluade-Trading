"""
Robustness check for the scanner's setups.

Splits every backtested trade by date (older 3 years vs. most recent 2) and by market
regime (SPY above / below its 200-day average), and tries a few stop/target pairs.
If a setup only works in the older period, its edge probably isn't real.

Usage:  python research.py
"""
import numpy as np
import pandas as pd
import yfinance as yf

import scanner as sc

STOP_TARGETS = [(2.0, 3.0), (1.5, 3.0), (2.0, 4.0), (1.0, 2.0)]
BREAKEVEN_R = [0.5, 1.0]   # move the stop to entry after the trade is up this many R


def trades(x, signal, stop_atr, target_atr, breakeven_r=None):
    """Like scanner.simulate, but returns (entry date, R) pairs. With breakeven_r, the stop moves
    up to the entry price once the high has gone that many R in the trade's favour."""
    c, h, l, atr = x.close.values, x.high.values, x.low.values, x.atr.values
    sig, dates = signal.fillna(False).values, x.index
    out, i, n = [], 0, len(c)
    while i < n - 1:
        if sig[i] and atr[i] > 0 and i + sc.MAX_HOLD <= n - 1:
            entry, risk = c[i], stop_atr * atr[i]
            stop, target = entry - risk, entry + target_atr * atr[i]
            r, j = None, i + 1
            while j <= i + sc.MAX_HOLD:
                if l[j] <= stop:
                    r = (stop - entry) / risk
                    break
                if h[j] >= target:
                    r = target_atr / stop_atr
                    break
                # Checked after today's bar so the move only protects from tomorrow on.
                if breakeven_r and h[j] >= entry + breakeven_r * risk:
                    stop = max(stop, entry)
                j += 1
            if r is None:
                j = i + sc.MAX_HOLD
                r = (c[j] - entry) / risk
            out.append((dates[i], r))
            i = j + 1
        else:
            i += 1
    return out


def summary(rs):
    rs = np.array(rs)
    return f"{len(rs):6,} trades  win {np.mean(rs > 0):5.1%}  avg {rs.mean():+.3f}R" if len(rs) else "     0 trades"


def main():
    tickers = sorted(sc.get_universe())
    spy_df = yf.download("SPY", period=f"{sc.YEARS}y", auto_adjust=True, progress=False)
    spy_df.columns = spy_df.columns.get_level_values(0)
    spy = spy_df["Close"]
    spy_up = spy > spy.rolling(200).mean()
    data = sc.download(tickers)
    split = spy.index[-1] - pd.DateOffset(years=2)

    rows = []
    for t in tickers:
        try:
            df = data[t].dropna()
        except KeyError:
            continue
        if len(df) < 300:
            continue
        x = sc.indicators(df, spy)
        for name, sig in sc.setups(x).items():
            for st, tg in STOP_TARGETS:
                for d, r in trades(x, sig, st, tg):
                    rows.append((name, f"{st:g}/{tg:g} ATR", d, r, bool(spy_up.get(d, True))))
            for be in BREAKEVEN_R:
                for d, r in trades(x, sig, sc.STOP_ATR, sc.TARGET_ATR, be):
                    rows.append((name, f"2/3 +BE@{be:g}R", d, r, bool(spy_up.get(d, True))))
    df = pd.DataFrame(rows, columns=["setup", "stops", "date", "r", "spyUp"])

    for setup, g in df.groupby("setup"):
        print(f"\n=== {setup}")
        for stops, h in g.groupby("stops", sort=False):
            old, new = h[h.date < split], h[h.date >= split]
            print(f"  stop/target {stops:10} older: {summary(old.r)} | last 2y: {summary(new.r)}")
        base = g[g.stops == "2/3 ATR"]
        print(f"  (2/3 ATR) SPY uptrend:   {summary(base[base.spyUp].r)}")
        print(f"  (2/3 ATR) SPY downtrend: {summary(base[~base.spyUp].r)}")


if __name__ == "__main__":
    main()
