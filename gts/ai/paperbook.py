"""Paper book for the AI desk: simulated account persisted to JSON.
Fills use the same conventions as the backtester (bid bars, ask = bid + spread,
stop assumed first when stop and target share a bar, gaps fill at the open)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd


@dataclass
class PaperBook:
    starting_equity: float
    equity: float
    peak_equity: float
    day: str = ""
    day_start_equity: float = 0.0
    position: dict | None = None
    closed: list = field(default_factory=list)

    @classmethod
    def load(cls, path, starting_equity: float) -> "PaperBook":
        p = Path(path)
        if p.exists():
            return cls(**json.loads(p.read_text()))
        return cls(starting_equity, starting_equity, starting_equity, "", starting_equity)

    def save(self, path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(asdict(self), indent=2, default=str))

    def roll_day(self, day: str) -> None:
        if day != self.day:
            self.day, self.day_start_equity = day, self.equity

    def open(self, direction: int, lots: float, bar_time, price_bid: float, spread: float, sl: float, tp: float,
             contract_size: float, commission: float, meta: dict) -> dict:
        if self.position is not None:
            raise RuntimeError("A position is already open")
        entry = price_bid + spread if direction == 1 else price_bid
        self.position = {"direction": direction, "lots": lots, "entry": entry, "sl": sl, "tp": tp,
                         "opened": str(bar_time), "checked_until": str(bar_time), "contract_size": contract_size,
                         "commission": commission, "meta": meta}
        return self.position

    def _close(self, time, price: float, reason: str) -> dict:
        p = self.position
        pnl = (price - p["entry"]) * p["direction"] * p["lots"] * p["contract_size"] - 2 * p["commission"] * p["lots"]
        risk = abs(p["entry"] - p["sl"]) * p["lots"] * p["contract_size"]
        t = {"opened": p["opened"], "closed": str(time), "direction": "BUY" if p["direction"] == 1 else "SELL",
             "lots": p["lots"], "entry": p["entry"], "exit": price, "sl": p["sl"], "tp": p["tp"],
             "pnl": round(pnl, 2), "r_multiple": round(pnl / risk, 2) if risk else 0.0, "reason": reason,
             "confidence": p["meta"].get("confidence"), "thesis": p["meta"].get("thesis")}
        self.equity += pnl
        self.peak_equity = max(self.peak_equity, self.equity)
        self.closed.append(t)
        self.position = None
        return t

    def update(self, bars: pd.DataFrame) -> list[dict]:
        """Check stop/target against bars that closed after the last check."""
        events = []
        if self.position is None:
            return events
        p = self.position
        new = bars[bars.index > pd.Timestamp(p["checked_until"])]
        for t, b in new.iterrows():
            if p["direction"] == 1:
                if b["low"] <= p["sl"]:
                    events.append(self._close(t, min(b["open"], p["sl"]), "stop")); break
                if b["high"] >= p["tp"]:
                    events.append(self._close(t, max(b["open"], p["tp"]), "target")); break
            else:
                ah, al, ao = b["high"] + b["spread"], b["low"] + b["spread"], b["open"] + b["spread"]
                if ah >= p["sl"]:
                    events.append(self._close(t, max(ao, p["sl"]), "stop")); break
                if al <= p["tp"]:
                    events.append(self._close(t, min(ao, p["tp"]), "target")); break
            p["checked_until"] = str(t)
        return events

    def mark(self, bid: float, spread: float) -> float:
        if self.position is None:
            return self.equity
        p = self.position
        px = bid if p["direction"] == 1 else bid + spread
        return self.equity + (px - p["entry"]) * p["direction"] * p["lots"] * p["contract_size"]

    def stats(self) -> dict:
        n = len(self.closed)
        pnl = [t["pnl"] for t in self.closed]
        wins = [x for x in pnl if x > 0]
        return {"closed_trades": n, "win_rate": len(wins) / n if n else 0.0, "net_pnl": round(sum(pnl), 2),
                "avg_r": round(sum(t["r_multiple"] for t in self.closed) / n, 2) if n else 0.0,
                "equity": round(self.equity, 2),
                "drawdown_from_peak": round(1 - self.equity / self.peak_equity, 4)}
