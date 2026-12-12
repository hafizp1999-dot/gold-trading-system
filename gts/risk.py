"""Risk department. Has the final veto on every new trade.

XAUUSD contract: 1 lot = `contract_size` oz (100 at most brokers), so a 1 USD
move in price = 100 USD per lot.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class RiskConfig:
    risk_per_trade: float = 0.005        # 0.5% of equity risked per trade
    max_daily_loss: float = 0.02         # stop trading for the day after -2%
    max_drawdown: float = 0.15           # kill switch: halt everything at -15% from peak
    max_spread: float = 0.60             # USD; skip entries when spread is wider
    contract_size: float = 100.0         # oz per lot
    min_lot: float = 0.01
    lot_step: float = 0.01
    max_lot: float = 5.0
    blocked_hours_utc: list = field(default_factory=lambda: [21, 22])  # rollover: wide spreads


@dataclass
class Decision:
    approved: bool
    lots: float = 0.0
    reason: str = ""


class RiskManager:
    def __init__(self, cfg: RiskConfig, starting_equity: float):
        if starting_equity <= 0:
            raise ValueError("starting_equity must be positive")
        self.cfg = cfg
        self.peak_equity = starting_equity
        self.day = None
        self.day_start_equity = starting_equity
        self.halted = False
        self.halt_reason = ""

    def update_equity(self, equity: float, day) -> None:
        if day != self.day:
            self.day = day
            self.day_start_equity = equity
        self.peak_equity = max(self.peak_equity, equity)
        dd = 1 - equity / self.peak_equity
        if not self.halted and dd >= self.cfg.max_drawdown:
            self.halted = True
            self.halt_reason = f"KILL SWITCH: drawdown {dd:.1%} >= limit {self.cfg.max_drawdown:.1%}"

    def size(self, equity: float, stop_distance: float) -> float:
        risk_cash = equity * self.cfg.risk_per_trade
        raw = risk_cash / (stop_distance * self.cfg.contract_size)
        lots = math.floor(raw / self.cfg.lot_step + 1e-9) * self.cfg.lot_step
        return round(min(lots, self.cfg.max_lot), 8)

    def check_entry(self, equity: float, stop_distance: float, spread: float, hour_utc: int) -> Decision:
        c = self.cfg
        if self.halted:
            return Decision(False, reason=self.halt_reason)
        day_loss = 1 - equity / self.day_start_equity
        if day_loss >= c.max_daily_loss:
            return Decision(False, reason=f"daily loss {day_loss:.2%} >= {c.max_daily_loss:.2%}")
        if hour_utc in c.blocked_hours_utc:
            return Decision(False, reason=f"hour {hour_utc} UTC is blocked")
        if spread > c.max_spread:
            return Decision(False, reason=f"spread {spread:.2f} > max {c.max_spread:.2f}")
        if not (stop_distance > 0) or math.isnan(stop_distance):
            return Decision(False, reason=f"invalid stop distance {stop_distance}")
        lots = self.size(equity, stop_distance)
        if lots < c.min_lot:
            return Decision(False, reason=f"position {lots:.4f} lots below min lot {c.min_lot} "
                                          f"(equity too small for this stop)")
        return Decision(True, lots=lots, reason="ok")
