"""Strategy department.

A strategy turns bars into a signal per bar:
   +1 = want long, -1 = want short, 0 = want flat / no new entry.
The signal at bar i is computed from bars <= i and acted on at the OPEN of bar i+1.
Strategies also return `atr` so the risk department can size stops.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from . import indicators as ind


@dataclass(frozen=True)
class StrategySpec:
    name: str
    fn: Callable[[pd.DataFrame, dict], pd.DataFrame]
    grid: dict  # parameter grid for walk-forward optimisation
    description: str


def ema_trend(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    """Trend following: fast EMA vs slow EMA, filtered by ADX strength."""
    fast, slow = ind.ema(df["close"], p["fast"]), ind.ema(df["close"], p["slow"])
    strength = ind.adx(df, 14)
    sig = np.where((fast > slow) & (strength > p["adx_min"]), 1, np.where((fast < slow) & (strength > p["adx_min"]), -1, 0))
    out = pd.DataFrame({"signal": sig, "atr": ind.atr(df, 14)}, index=df.index)
    out.loc[slow.isna() | strength.isna(), "signal"] = 0
    return out


def donchian_breakout(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    """Breakout: close above the previous N-bar high -> long, below low -> short.
    Holds direction until the opposite exit channel (N/2) is broken."""
    hi, lo = ind.donchian(df, p["entry"])
    xhi, xlo = ind.donchian(df, p["exit"])
    trend = ind.ema(df["close"], p["trend_ema"])
    c = df["close"].to_numpy()
    sig = np.zeros(len(df), dtype=int)
    state = 0
    for i in range(len(df)):
        if np.isnan(hi.iat[i]) or np.isnan(xlo.iat[i]) or np.isnan(trend.iat[i]):
            continue
        if state == 1 and c[i] < xlo.iat[i]:
            state = 0
        elif state == -1 and c[i] > xhi.iat[i]:
            state = 0
        if state == 0:
            if c[i] > hi.iat[i] and c[i] > trend.iat[i]:
                state = 1
            elif c[i] < lo.iat[i] and c[i] < trend.iat[i]:
                state = -1
        sig[i] = state
    return pd.DataFrame({"signal": sig, "atr": ind.atr(df, 14)}, index=df.index)


def rsi_reversion(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    """Mean reversion in the direction of the long trend: buy dips when above
    the trend EMA, sell rallies when below. Exit when RSI returns to 50."""
    r = ind.rsi(df["close"], p["rsi_n"])
    trend = ind.ema(df["close"], p["trend_ema"])
    c = df["close"].to_numpy()
    sig = np.zeros(len(df), dtype=int)
    state = 0
    for i in range(len(df)):
        if np.isnan(r.iat[i]) or np.isnan(trend.iat[i]):
            continue
        if state == 1 and r.iat[i] >= 50:
            state = 0
        elif state == -1 and r.iat[i] <= 50:
            state = 0
        if state == 0:
            if r.iat[i] < p["low"] and c[i] > trend.iat[i]:
                state = 1
            elif r.iat[i] > 100 - p["low"] and c[i] < trend.iat[i]:
                state = -1
        sig[i] = state
    return pd.DataFrame({"signal": sig, "atr": ind.atr(df, 14)}, index=df.index)


def _daily(df: pd.DataFrame) -> pd.DataFrame:
    return df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()


def _to_hourly_prev_day(daily: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Value known at the close of day D is used for every H1 bar of day D+1 (no look-ahead)."""
    s = daily.copy()
    s.index = s.index + pd.Timedelta(days=1)
    return s.reindex(index.normalize()).set_axis(index).ffill()


def tsmom(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    """Time-series momentum on daily closes: hold the direction of the past
    `lookback` days' return; flat if the move is smaller than `min_move` daily ATRs.
    Re-evaluated once per day using the previous day's close."""
    d = _daily(df)
    ret = d["close"] - d["close"].shift(p["lookback"])
    datr = ind.atr(d, 20)
    raw = np.where(ret > p["min_move"] * datr, 1, np.where(ret < -p["min_move"] * datr, -1, 0))
    raw = pd.Series(raw, index=d.index).where(ret.notna() & datr.notna(), 0)
    sig = _to_hourly_prev_day(raw, df.index).fillna(0).astype(int)
    atr_h = _to_hourly_prev_day(datr, df.index)
    return pd.DataFrame({"signal": sig.to_numpy(), "atr": atr_h.to_numpy()}, index=df.index)


def session_breakout(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    """Range of bars with hour in [range_start, range_end) (data clock), then trade a
    close outside the range until hour `exit_hour`. One trade per day.
    `atr` is set to the range width so sl_atr=1 puts the stop at the opposite side."""
    h = df.index.hour
    day = df.index.normalize()
    in_rng = (h >= p["range_start"]) & (h < p["range_end"])
    rng_hi = df["high"].where(in_rng).groupby(day).cummax()
    rng_lo = df["low"].where(in_rng).groupby(day).cummin()
    hi = rng_hi.groupby(day).ffill()
    lo = rng_lo.groupby(day).ffill()
    width = hi - lo
    c = df["close"].to_numpy()
    trend = ind.ema(df["close"], p["trend_ema"]).to_numpy()
    sig = np.zeros(len(df), dtype=int)
    state, traded, cur = 0, False, None
    for i in range(len(df)):
        if day[i] != cur:
            cur, state, traded = day[i], 0, False
        hr = h[i]
        if hr >= p["exit_hour"]:
            state = 0
        elif hr >= p["range_end"] and not traded and not np.isnan(hi.iat[i]) and not np.isnan(trend[i]):
            if c[i] > hi.iat[i] and (p["with_trend"] == 0 or c[i] > trend[i]):
                state, traded = 1, True
            elif c[i] < lo.iat[i] and (p["with_trend"] == 0 or c[i] < trend[i]):
                state, traded = -1, True
        sig[i] = state
    return pd.DataFrame({"signal": sig, "atr": width.to_numpy()}, index=df.index)


STRATEGIES: dict[str, StrategySpec] = {
    "ema_trend": StrategySpec(
        "ema_trend", ema_trend,
        {"fast": [10, 20, 30], "slow": [50, 100, 200], "adx_min": [15, 20, 25],
         "sl_atr": [1.5, 2.0, 3.0], "tp_atr": [0, 3.0, 5.0]},
        "EMA crossover trend following with ADX filter",
    ),
    "donchian_breakout": StrategySpec(
        "donchian_breakout", donchian_breakout,
        {"entry": [20, 40, 55], "exit": [10, 20], "trend_ema": [100, 200],
         "sl_atr": [2.0, 3.0], "tp_atr": [0, 4.0]},
        "Donchian channel breakout with trend filter",
    ),
    "rsi_reversion": StrategySpec(
        "rsi_reversion", rsi_reversion,
        {"rsi_n": [2, 5, 14], "low": [10, 20, 30], "trend_ema": [100, 200],
         "sl_atr": [1.5, 2.5], "tp_atr": [0, 2.0]},
        "RSI pullback in the direction of the trend",
    ),
    "tsmom": StrategySpec(
        "tsmom", tsmom,
        {"lookback": [20, 60, 120], "min_move": [0.0, 1.0, 2.0], "sl_atr": [2.0, 3.0, 4.0], "tp_atr": [0, 6.0]},
        "Daily time-series momentum (trend following on daily closes)",
    ),
    "session_breakout": StrategySpec(
        "session_breakout", session_breakout,
        {"range_start": [1], "range_end": [9, 10], "exit_hour": [20, 23], "trend_ema": [200],
         "with_trend": [0, 1], "sl_atr": [0.5, 1.0], "tp_atr": [0, 1.5, 2.5]},
        "Asian-range breakout during London/New York, flat by end of day",
    ),
}


def get_strategy(name: str) -> StrategySpec:
    if name not in STRATEGIES:
        raise KeyError(f"Unknown strategy '{name}'. Available: {sorted(STRATEGIES)}")
    return STRATEGIES[name]
