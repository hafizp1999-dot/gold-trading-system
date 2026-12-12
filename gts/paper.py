"""Paper execution department.

Runs the strategy on bars as they arrive and simulates orders with exactly the
same engine as the backtest (so paper and backtest can never disagree). Every
event is written to a JSONL journal. No real orders are ever sent.

Feeds:
  * CsvReplayFeed - replays a CSV bar by bar (for rehearsal and testing).
  * MT5Feed       - reads closed bars from a running MetaTrader 5 terminal
                    (Windows only; `pip install MetaTrader5`). Read-only.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Iterator

import pandas as pd

from .backtest import CostConfig, run_backtest
from .data import load_bars, validate_bars
from .risk import RiskConfig
from .strategies import StrategySpec


class CsvReplayFeed:
    def __init__(self, path, point=0.01, default_spread=None):
        self.df = load_bars(path, point, default_spread)

    def history(self, until) -> pd.DataFrame:
        return self.df[self.df.index < until]

    def bars(self, start) -> Iterator[pd.DataFrame]:
        for t, row in self.df[self.df.index >= start].iterrows():
            yield row.to_frame().T.rename_axis("time")


class MT5Feed:
    """Polls MT5 for newly CLOSED bars. Requires the MT5 terminal running and logged in."""
    def __init__(self, symbol="XAUUSD", timeframe="H1", poll_seconds=15):
        try:
            import MetaTrader5 as mt5  # type: ignore
        except ImportError as e:
            raise RuntimeError("MetaTrader5 package not installed. On Windows: pip install MetaTrader5") from e
        if not mt5.initialize():
            raise RuntimeError(f"MT5 initialize() failed: {mt5.last_error()}")
        info = mt5.symbol_info(symbol)
        if info is None:
            raise RuntimeError(f"Symbol {symbol} not found in MT5 Market Watch")
        self.mt5, self.symbol, self.point = mt5, symbol, info.point
        self.tf = getattr(mt5, f"TIMEFRAME_{timeframe}")
        self.poll = poll_seconds

    def _rates(self, count):
        r = self.mt5.copy_rates_from_pos(self.symbol, self.tf, 1, count)  # pos 1 = last CLOSED bar
        if r is None:
            raise RuntimeError(f"copy_rates_from_pos failed: {self.mt5.last_error()}")
        df = pd.DataFrame(r)
        df.index = pd.to_datetime(df["time"], unit="s")
        df.index.name = "time"
        df["spread"] = df["spread"] * self.point
        df = df[["open", "high", "low", "close", "spread"]].astype(float)
        validate_bars(df)
        return df

    def history(self, until=None, count=5000) -> pd.DataFrame:
        return self._rates(count)

    def bars(self, start) -> Iterator[pd.DataFrame]:
        last = start
        while True:
            df = self._rates(10)
            new = df[df.index > last]
            for t in new.index:
                yield new.loc[[t]]
                last = t
            time.sleep(self.poll)


class PaperTrader:
    def __init__(self, spec: StrategySpec, params: dict, equity0: float, risk_cfg: RiskConfig,
                 cost: CostConfig, journal_path, warmup_bars: int = 300):
        self.spec, self.params, self.equity0 = spec, params, equity0
        self.risk_cfg, self.cost, self.warmup = risk_cfg, cost, warmup_bars
        self.journal = Path(journal_path)
        self.journal.parent.mkdir(parents=True, exist_ok=True)
        self.df: pd.DataFrame | None = None
        self.start = None
        self.seen_trades = 0
        self.open_key = None
        self.halt_logged = False

    def _log(self, event: dict) -> None:
        with self.journal.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, default=str) + "\n")
        print(json.dumps(event, default=str))

    def begin(self, history: pd.DataFrame) -> None:
        if len(history) < self.warmup:
            raise ValueError(f"Need at least {self.warmup} bars of history, got {len(history)}")
        self.df = history.iloc[-self.warmup:].copy()
        self._log({"event": "start", "time": self.df.index[-1], "strategy": self.spec.name,
                   "params": self.params, "equity": self.equity0, "mode": "PAPER"})

    def on_bar(self, bar: pd.DataFrame) -> dict:
        if self.df is None:
            raise RuntimeError("call begin() first")
        if self.start is None:
            self.start = bar.index[0]
        self.df = pd.concat([self.df, bar])
        validate_bars(self.df)
        sig = self.spec.fn(self.df, self.params)
        sig.loc[sig.index < self.start, "signal"] = 0
        res = run_backtest(self.df, sig, self.params, self.equity0, self.risk_cfg, self.cost, close_at_end=False)
        for _, t in res.trades.iloc[self.seen_trades:].iterrows():
            self._log({"event": "close", **t.to_dict()})
        self.seen_trades = len(res.trades)
        op = res.open_position
        key = (op["time"], op["dir"]) if op else None
        if op and key != self.open_key:
            self._log({"event": "open", "time": op["time"], "direction": "LONG" if op["dir"] == 1 else "SHORT",
                       "lots": op["lots"], "entry": op["entry"], "sl": op["sl"], "tp": op["tp"]})
        self.open_key = key
        recent_vetoes = [v for v in res.vetoes if v[0] == bar.index[0]]
        for t, reason in recent_vetoes:
            self._log({"event": "veto", "time": t, "reason": reason})
        if res.halted and not self.halt_logged:
            self.halt_logged = True
            self._log({"event": "halted", "reason": res.halted})
        status = {"time": bar.index[0], "equity": float(res.equity.iloc[-1]), "open": bool(op),
                  "halted": bool(res.halted)}
        return status
