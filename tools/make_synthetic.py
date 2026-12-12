"""Generate SYNTHETIC XAUUSD-like H1 bars FOR TESTING THE SOFTWARE ONLY.

Results on this data say nothing about real gold. Real performance must be
measured on real broker data (see README: export from MT5).

Usage: python tools/make_synthetic.py data/SYNTHETIC_XAUUSD_H1.csv --years 4 --seed 1
"""
import argparse

import numpy as np
import pandas as pd


def make(years: float, seed: int, start_price: float = 1800.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2021-01-04", periods=int(years * 252 * 23), freq="h")
    idx = idx[(idx.dayofweek < 5) & (idx.hour != 22)]  # weekdays, daily break at 22:00 UTC
    n = len(idx)
    # regime-switching drift + GARCH-ish volatility, so both trends and ranges occur
    drift = np.zeros(n)
    d = 0.0
    for i in range(n):
        if rng.random() < 1 / 600:
            d = rng.normal(0, 0.00015)
        drift[i] = d
    vol = np.empty(n)
    v = 0.0018
    for i in range(n):
        v = 0.97 * v + 0.03 * 0.0012 * (0.5 + abs(rng.normal()))
        vol[i] = v
    hour_mult = np.where((idx.hour >= 12) & (idx.hour <= 16), 1.6, np.where(idx.hour < 6, 0.6, 1.0))
    rets = drift + vol * hour_mult * rng.standard_t(4, n) / np.sqrt(2)
    close = start_price * np.exp(np.cumsum(rets))
    open_ = np.concatenate([[start_price], close[:-1]]) * np.exp(rng.normal(0, 0.0002, n))
    span = np.abs(rng.normal(0, 1, n)) * vol * hour_mult * close * 0.8
    high = np.maximum(open_, close) + span * rng.random(n)
    low = np.minimum(open_, close) - span * rng.random(n)
    spread_pts = np.clip(rng.normal(25, 6, n) + np.where(idx.hour == 21, 30, 0), 12, 120).round()
    return pd.DataFrame({"time": idx, "open": open_.round(2), "high": high.round(2), "low": low.round(2),
                         "close": close.round(2), "spread": (spread_pts * 0.01).round(2)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--years", type=float, default=4)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    df = make(a.years, a.seed)
    df.to_csv(a.out, index=False)
    print(f"wrote {len(df)} SYNTHETIC bars to {a.out}")
