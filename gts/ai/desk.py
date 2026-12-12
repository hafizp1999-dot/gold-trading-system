"""The AI trading desk: one decision cycle.

  Data (code) -> 5 analysts in parallel (AI; 4 use web search) -> bull vs bear debate (AI)
  -> head trader proposal (AI, structured) -> code validation -> AI risk officer
  -> risk engine veto (code) -> human approval -> paper execution -> journal + report

AI suggests. Code validates. Risk engine vetoes. Human approves. Nothing is live.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import pandas as pd

from ..risk import RiskConfig, RiskManager
from . import agents as A
from .llm import AIError
from .paperbook import PaperBook
from .schemas import AnalystView, EventRisk, RiskReview, TradeProposal
from .technical import technical_snapshot


@dataclass
class DeskConfig:
    min_confidence: int = 60
    min_reward_risk: float = 1.5
    sl_atr_min: float = 0.5
    sl_atr_max: float = 4.0
    event_blackout_minutes: int = 60
    max_bar_age_minutes: int = 120
    require_quant_agreement: bool = False
    require_risk_officer_approval: bool = True
    commission_per_lot_side: float = 3.5
    journal_dir: str = "reports/desk"
    book_file: str = "reports/desk/paper_book.json"


def _parse_utc(s: str) -> datetime | None:
    try:
        d = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return d if d.tzinfo else d.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def validate_proposal(p: TradeProposal, price: float, spread: float, atr: float, now: datetime,
                      events: EventRisk, quant_signals: dict, cfg: DeskConfig) -> list[tuple[str, bool, str]]:
    """Code checks on the AI's proposal. Every failed check is a veto."""
    checks = []
    d = 1 if p.action == "BUY" else -1
    entry = price + spread if d == 1 else price
    checks.append(("confidence", 0 <= p.confidence <= 100 and p.confidence >= cfg.min_confidence,
                   f"{p.confidence} (need >= {cfg.min_confidence})"))
    sl_ok = (p.stop_loss < entry) if d == 1 else (p.stop_loss > entry)
    tp_ok = (p.take_profit > entry) if d == 1 else (p.take_profit < entry)
    checks.append(("stop on correct side", sl_ok, f"entry {entry:.2f}, stop {p.stop_loss:.2f}"))
    checks.append(("target on correct side", tp_ok, f"entry {entry:.2f}, target {p.take_profit:.2f}"))
    risk = abs(entry - p.stop_loss)
    reward = abs(p.take_profit - entry)
    rr = reward / risk if risk > 0 else 0.0
    checks.append(("reward/risk", rr >= cfg.min_reward_risk, f"{rr:.2f} (need >= {cfg.min_reward_risk})"))
    sl_atr = risk / atr if atr > 0 else float("inf")
    checks.append(("stop distance vs ATR", cfg.sl_atr_min <= sl_atr <= cfg.sl_atr_max,
                   f"{sl_atr:.2f} x ATR (allowed {cfg.sl_atr_min}-{cfg.sl_atr_max})"))
    window = timedelta(minutes=cfg.event_blackout_minutes)
    near = []
    for e in events.events:
        t = _parse_utc(e.time_utc)
        if e.impact == "high" and t is not None and abs(t - now) <= window:
            near.append(f"{e.name} at {e.time_utc}")
    checks.append(("no high-impact event within blackout", not near,
                   "; ".join(near) if near else f"none within {cfg.event_blackout_minutes} min"))
    if cfg.require_quant_agreement:
        want = "long" if d == 1 else "short"
        agree = [k for k, v in quant_signals.items() if v == want]
        checks.append(("quant strategy agrees", bool(agree), ", ".join(agree) or "no coded strategy agrees"))
    return checks


def run_cycle(bars: pd.DataFrame, llm, risk_cfg: RiskConfig, desk_cfg: DeskConfig, starting_equity: float,
              approve: Callable[[dict], bool], now: datetime | None = None,
              quant_params: dict | None = None, log: Callable[[str], None] = print) -> dict:
    now = now or datetime.now(timezone.utc)
    rec: dict = {"time": now.isoformat(), "mode": "PAPER", "stages": {}}
    journal = Path(desk_cfg.journal_dir)
    journal.mkdir(parents=True, exist_ok=True)

    # ---- Data department: refuse stale data before spending anything on AI
    last_bar = bars.index[-1].tz_localize("UTC") if bars.index.tz is None else bars.index[-1]
    age = (now - last_bar).total_seconds() / 60
    if age > desk_cfg.max_bar_age_minutes:
        raise ValueError(f"Data is stale: last bar {last_bar} is {age:.0f} min old "
                         f"(limit {desk_cfg.max_bar_age_minutes}). Refresh the data before running the desk.")

    # ---- Paper book: settle stops/targets hit since last cycle
    book = PaperBook.load(desk_cfg.book_file, starting_equity)
    settled = book.update(bars)
    for t in settled:
        log(f"[paper] closed {t['direction']} {t['lots']} lots: {t['reason']} pnl {t['pnl']:+.2f}")
    rec["stages"]["settled"] = settled

    tech = technical_snapshot(bars, quant_params)
    rec["stages"]["technical_snapshot"] = tech
    price, spread, atr = tech["last_price"], tech["current_spread"], tech["H1"]["atr14"]
    today = now.strftime("%Y-%m-%d %H:%M")

    # ---- Analysts in parallel
    def analyst(key):
        role = A.ANALYSTS[key]
        log(f"[{role['title']}] working...")
        task = role["task"].format(today=today, technical=json.dumps(tech, indent=1))
        report, sources = llm.research(role["title"], role["system"], task, web=role["web"])
        if key == "events":
            parsed = llm.structured(role["title"], A.COMMON, A.EXTRACT_EVENTS.format(report=report), EventRisk,
                                    effort="low")
        else:
            parsed = llm.structured(role["title"], A.COMMON, A.EXTRACT_VIEW.format(title=role["title"], report=report),
                                    AnalystView, effort="low")
        log(f"[{role['title']}] done")
        return key, {"title": role["title"], "report": report, "sources": sources, "parsed": parsed}

    with ThreadPoolExecutor(max_workers=5) as ex:
        results = dict(ex.map(analyst, A.ANALYSTS))
    views = {k: v for k, v in results.items() if k != "events"}
    events: EventRisk = results["events"]["parsed"]
    rec["stages"]["analysts"] = {k: {"title": v["title"], "report": v["report"], "sources": v["sources"],
                                     "view": v["parsed"].model_dump()} for k, v in results.items()}
    reports_txt = "\n\n".join(f"### {v['title']}\n{v['report']}" for v in views.values())
    events_txt = "\n".join(f"- {e.time_utc} {e.currency} {e.name} ({e.impact})" for e in events.events) or "none found"

    # ---- Debate
    def debate(role):
        log(f"[{role['title']}] arguing...")
        text, _ = llm.research(role["title"], role["system"], f"ANALYST REPORTS:\n{reports_txt}\n\nUpcoming events:\n"
                                                             f"{events_txt}", web=False)
        return text
    with ThreadPoolExecutor(max_workers=2) as ex:
        bull, bear = ex.map(debate, [A.BULL, A.BEAR])
    rec["stages"]["debate"] = {"bull": bull, "bear": bear}

    # ---- Head trader
    log("[Head Trader] deciding...")
    proposal: TradeProposal = llm.structured(
        "Head Trader", A.HEAD_TRADER["system"],
        A.HEAD_TRADER["task"].format(price=price, spread=spread, atr=atr, now=today, events=events_txt,
                                     reports=reports_txt, bull=bull, bear=bear),
        TradeProposal, effort=llm.cfg.decision_effort)
    rec["stages"]["proposal"] = proposal.model_dump()
    rec["decision"] = "HOLD"

    def finish(decision: str, reason: str):
        rec["decision"], rec["reason"] = decision, reason
        book.roll_day(now.strftime("%Y-%m-%d"))
        book.save(desk_cfg.book_file)
        rec["book"] = {**book.stats(), "open_position": book.position,
                       "marked_equity": round(book.mark(price, spread), 2)}
        stamp = now.strftime("%Y%m%d_%H%M%S")
        (journal / f"cycle_{stamp}.json").write_text(json.dumps(rec, indent=2, default=str))
        from .report import write_desk_report
        rec["report"] = str(write_desk_report(journal / f"cycle_{stamp}.html", rec))
        log(f"[Desk] {decision}: {reason}")
        return rec

    if proposal.action == "HOLD":
        return finish("HOLD", "Head trader chose HOLD")

    # ---- Code validation
    checks = validate_proposal(proposal, price, spread, atr, now, events, tech["quant_signals"], desk_cfg)
    rec["stages"]["validation"] = checks
    failed = [c for c in checks if not c[1]]
    if failed:
        return finish("VETOED", "Validation failed: " + "; ".join(f"{n} ({d})" for n, _, d in failed))

    # ---- AI risk officer
    log("[AI Risk Officer] reviewing...")
    summaries = "\n".join(f"- {v['title']}: {v['parsed'].bias} ({v['parsed'].confidence}) {v['parsed'].summary}"
                          for v in views.values())
    review: RiskReview = llm.structured(
        "AI Risk Officer", A.RISK_OFFICER["system"],
        A.RISK_OFFICER["task"].format(proposal=proposal.model_dump_json(indent=1), price=price, atr=atr, now=today,
                                      events=events_txt, summaries=summaries),
        RiskReview, effort=llm.cfg.decision_effort)
    rec["stages"]["risk_officer"] = review.model_dump()
    if desk_cfg.require_risk_officer_approval and review.verdict == "reject":
        return finish("VETOED", "AI risk officer rejected: " + "; ".join(review.concerns))

    # ---- Risk engine (code, final veto)
    if book.position is not None:
        return finish("VETOED", "Risk engine: a position is already open (max 1)")
    rm = RiskManager(risk_cfg, book.starting_equity)
    rm.peak_equity = book.peak_equity
    rm.day = book.day
    rm.day_start_equity = book.day_start_equity or book.equity
    rm.update_equity(book.equity, now.strftime("%Y-%m-%d"))
    d = 1 if proposal.action == "BUY" else -1
    entry = price + spread if d == 1 else price
    decision = rm.check_entry(book.equity, abs(entry - proposal.stop_loss), spread, now.hour)
    rec["stages"]["risk_engine"] = asdict(decision)
    if not decision.approved:
        return finish("VETOED", f"Risk engine: {decision.reason}")

    # ---- Human approval
    ticket = {"action": proposal.action, "lots": decision.lots, "price": entry, "stop_loss": proposal.stop_loss,
              "take_profit": proposal.take_profit, "confidence": proposal.confidence, "thesis": proposal.thesis,
              "risk_usd": round(abs(entry - proposal.stop_loss) * decision.lots * risk_cfg.contract_size, 2)}
    rec["stages"]["ticket"] = ticket
    if not approve(ticket):
        return finish("REJECTED_BY_HUMAN", "Human did not approve")

    # ---- Paper execution
    pos = book.open(d, decision.lots, bars.index[-1], price, spread, proposal.stop_loss, proposal.take_profit,
                    risk_cfg.contract_size, desk_cfg.commission_per_lot_side,
                    {"confidence": proposal.confidence, "thesis": proposal.thesis})
    rec["stages"]["execution"] = pos
    return finish("EXECUTED_PAPER", f"{proposal.action} {decision.lots} lots @ {entry:.2f}")


__all__ = ["DeskConfig", "run_cycle", "validate_proposal", "AIError"]
