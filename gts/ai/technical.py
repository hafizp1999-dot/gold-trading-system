"""Technical department: computes facts in code so the AI analyst interprets
numbers instead of guessing them."""
from __future__ import annotations

import pandas as pd

from .. import indicators as ind
from ..strategies import STRATEGIES


def _resample(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    return df.resample(rule).agg({"open": "first", "high": "max", "low": "min", "close": "last",
                                  "spread": "median"}).dropna()


def _tf_snapshot(df: pd.DataFrame) -> dict:
    c = df["close"]
    e20, e50, e200 = ind.ema(c, 20), ind.ema(c, 50), ind.ema(c, 200)
    hi20, lo20 = df["high"].rolling(20).max(), df["low"].rolling(20).min()
    last = float(c.iloc[-1])
    snap = {
        "close": round(last, 2),
        "ema20": round(float(e20.iloc[-1]), 2) if pd.notna(e20.iloc[-1]) else None,
        "ema50": round(float(e50.iloc[-1]), 2) if pd.notna(e50.iloc[-1]) else None,
        "ema200": round(float(e200.iloc[-1]), 2) if pd.notna(e200.iloc[-1]) else None,
        "rsi14": round(float(ind.rsi(c, 14).iloc[-1]), 1),
        "adx14": round(float(ind.adx(df, 14).iloc[-1]), 1),
        "atr14": round(float(ind.atr(df, 14).iloc[-1]), 2),
        "high_20": round(float(hi20.iloc[-1]), 2),
        "low_20": round(float(lo20.iloc[-1]), 2),
        "change_5_bars_pct": round(float(c.iloc[-1] / c.iloc[-6] - 1) * 100, 2) if len(c) > 6 else None,
    }
    return snap


def technical_snapshot(bars: pd.DataFrame, quant_params: dict | None = None) -> dict:
    days = len(_resample(bars, "1D"))
    if days < 210:
        raise ValueError(f"Need at least 210 trading days of H1 bars for the daily EMA200; got {days} days")
    out = {
        "as_of": str(bars.index[-1]),
        "last_price": round(float(bars["close"].iloc[-1]), 2),
        "current_spread": round(float(bars["spread"].iloc[-1]), 2),
        "H1": _tf_snapshot(bars),
        "H4": _tf_snapshot(_resample(bars, "4h")),
        "D1": _tf_snapshot(_resample(bars, "1D")),
    }
    # signals from the coded strategies (their own validation status is reported separately)
    sigs = {}
    for name, spec in STRATEGIES.items():
        p = (quant_params or {}).get(name) or {k: v[0] for k, v in spec.grid.items()}
        s = int(spec.fn(bars.iloc[-3000:], p)["signal"].iloc[-1])
        sigs[name] = {1: "long", -1: "short", 0: "flat"}[s]
    out["quant_signals"] = sigs
    return out
