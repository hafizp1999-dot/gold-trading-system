"""Backtest department: bar-by-bar simulation with realistic costs.

Rules (all chosen to be conservative):
  * Signal at bar i close -> act at bar i+1 OPEN. No look-ahead.
  * Bars are BID prices. Longs buy at ask (bid + spread) and sell at bid.
    Shorts sell at bid and buy back at ask.
  * Entry only on a NEW signal (direction change), not by re-entering after a stop.
  * If stop-loss and take-profit are both inside one bar, the STOP is assumed hit.
  * Gaps through a stop fill at the bar open (worse price), not at the stop.
  * Commission per lot per side, slippage per side, swap per lot per night.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .risk import RiskConfig, RiskManager


@dataclass
class CostConfig:
    commission_per_lot_side: float = 3.5   # USD per lot per side
    slippage: float = 0.05                 # USD per oz per side
    swap_long_per_lot: float = -6.0        # USD per lot per night held
    swap_short_per_lot: float = 2.0


@dataclass
class BacktestResult:
    trades: pd.DataFrame
    equity: pd.Series
    vetoes: list = field(default_factory=list)
    halted: str = ""
    open_position: dict | None = None


def run_backtest(df: pd.DataFrame, signals: pd.DataFrame, params: dict, starting_equity: float,
                 risk_cfg: RiskConfig, cost: CostConfig, close_at_end: bool = True) -> BacktestResult:
    if not signals.index.equals(df.index):
        raise ValueError("signals index must match bars index")
    sl_atr = float(params["sl_atr"])
    tp_atr = float(params.get("tp_atr", 0) or 0)
    if sl_atr <= 0:
        raise ValueError("sl_atr must be > 0: every trade needs a stop-loss")

    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    spr = df["spread"].to_numpy()
    sig = signals["signal"].to_numpy()
    atr = signals["atr"].to_numpy()
    times = df.index
    days = times.normalize()
    hours = times.hour

    rm = RiskManager(risk_cfg, starting_equity)
    cs = risk_cfg.contract_size
    cash = starting_equity
    pos = None  # dict(dir, lots, entry, sl, tp, time)
    trades, vetoes = [], []
    eq = np.empty(len(df))
    eq[0] = cash

    def close_pos(i, price, reason):
        nonlocal cash, pos
        pnl = (price - pos["entry"]) * pos["dir"] * pos["lots"] * cs
        comm = cost.commission_per_lot_side * pos["lots"]
        cash += pnl - comm
        trades.append({
            "entry_time": pos["time"], "exit_time": times[i], "direction": "LONG" if pos["dir"] == 1 else "SHORT",
            "lots": pos["lots"], "entry": pos["entry"], "exit": price, "sl": pos["sl"], "tp": pos["tp"],
            "pnl": pnl - comm - pos["entry_comm"] + pos["swap"], "exit_reason": reason,
        })
        cash += pos["swap"]
        pos = None

    for i in range(1, len(df)):
        # overnight swap on day change
        if pos is not None and days[i] != days[i - 1]:
            pos["swap"] += (cost.swap_long_per_lot if pos["dir"] == 1 else cost.swap_short_per_lot) * pos["lots"]

        want, prev_want = sig[i - 1], sig[i - 2] if i >= 2 else 0

        # 1) exit at open on signal change
        if pos is not None and want != pos["dir"]:
            px = o[i] - cost.slippage if pos["dir"] == 1 else o[i] + spr[i] + cost.slippage
            close_pos(i, px, "signal")

        # 2) new entry at open
        if pos is None and want != 0 and want != prev_want:
            stop_dist = sl_atr * atr[i - 1]
            unreal_eq = cash
            d = rm.check_entry(unreal_eq, stop_dist, spr[i], int(hours[i]))
            if d.approved:
                entry = o[i] + spr[i] + cost.slippage if want == 1 else o[i] - cost.slippage
                comm = cost.commission_per_lot_side * d.lots
                cash -= comm
                pos = {
                    "dir": int(want), "lots": d.lots, "entry": entry, "time": times[i],
                    "sl": entry - want * stop_dist,
                    "tp": entry + want * tp_atr * atr[i - 1] if tp_atr > 0 else np.nan,
                    "entry_comm": comm, "swap": 0.0,
                }
            else:
                vetoes.append((times[i], d.reason))

        # 3) stop / target inside the bar
        if pos is not None:
            if pos["dir"] == 1:
                if l[i] <= pos["sl"]:
                    close_pos(i, min(o[i], pos["sl"]) - cost.slippage, "stop")
                elif not np.isnan(pos["tp"]) and h[i] >= pos["tp"]:
                    close_pos(i, max(o[i], pos["tp"]), "target")
            else:
                ask_h, ask_l, ask_o = h[i] + spr[i], l[i] + spr[i], o[i] + spr[i]
                if ask_h >= pos["sl"]:
                    close_pos(i, max(ask_o, pos["sl"]) + cost.slippage, "stop")
                elif not np.isnan(pos["tp"]) and ask_l <= pos["tp"]:
                    close_pos(i, min(ask_o, pos["tp"]), "target")

        # 4) mark to market at close
        if pos is not None:
            mark = c[i] if pos["dir"] == 1 else c[i] + spr[i]
            eq[i] = cash + (mark - pos["entry"]) * pos["dir"] * pos["lots"] * cs + pos["swap"]
        else:
            eq[i] = cash
        rm.update_equity(eq[i], days[i])
        if rm.halted and pos is not None:
            px = c[i] - cost.slippage if pos["dir"] == 1 else c[i] + spr[i] + cost.slippage
            close_pos(i, px, "kill_switch")
            eq[i] = cash

    open_pos = None
    if pos is not None and not close_at_end:
        open_pos = dict(pos)
    elif pos is not None:
        n = len(df) - 1
        px = c[n] if pos["dir"] == 1 else c[n] + spr[n]
        close_pos(n, px, "end_of_data")
        eq[n] = cash

    tdf = pd.DataFrame(trades, columns=["entry_time", "exit_time", "direction", "lots", "entry", "exit",
                                        "sl", "tp", "pnl", "exit_reason"])
    return BacktestResult(tdf, pd.Series(eq, index=df.index, name="equity"), vetoes, rm.halt_reason, open_pos)
