"""Structured outputs the AI desk must return. Code validates every field again
after the model returns it: the schema guarantees shape, not sense."""
from __future__ import annotations

from typing import List, Literal

from pydantic import BaseModel


class AnalystView(BaseModel):
    bias: Literal["bullish", "bearish", "neutral"]
    confidence: int                 # 0-100
    horizon: Literal["intraday", "1-3 days", "1-2 weeks"]
    key_points: List[str]
    risks: List[str]
    summary: str


class EconomicEvent(BaseModel):
    name: str
    currency: str
    time_utc: str                   # ISO 8601, e.g. 2026-12-12T13:30:00Z
    impact: Literal["high", "medium", "low"]


class EventRisk(BaseModel):
    events: List[EconomicEvent]
    summary: str


class TradeProposal(BaseModel):
    action: Literal["BUY", "SELL", "HOLD"]
    confidence: int                 # 0-100
    stop_loss: float                # price; ignored for HOLD (send 0)
    take_profit: float              # price; ignored for HOLD (send 0)
    horizon: Literal["intraday", "1-3 days", "1-2 weeks"]
    thesis: str
    key_drivers: List[str]
    invalidation: str               # what would prove the trade wrong
    dissent_considered: str         # strongest opposing argument and why it was outweighed


class RiskReview(BaseModel):
    verdict: Literal["approve", "reject"]
    concerns: List[str]
    summary: str
