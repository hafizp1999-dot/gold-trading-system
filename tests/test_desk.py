"""AI desk tests with a fake LLM: no API calls, no cost."""
import json
import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from gts.ai.desk import DeskConfig, run_cycle  # noqa: E402
from gts.ai.llm import AIError, ClaudeLLM, LLMConfig  # noqa: E402
from gts.ai.paperbook import PaperBook  # noqa: E402
from gts.ai.schemas import AnalystView, EconomicEvent, EventRisk, RiskReview, TradeProposal  # noqa: E402
from gts.risk import RiskConfig  # noqa: E402
from make_synthetic import make  # noqa: E402

BARS = make(1.6, seed=21).set_index("time")
RISK = RiskConfig(blocked_hours_utc=[])


class FakeLLM:
    def __init__(self, proposal: TradeProposal, events=None, review="approve"):
        self.cfg = LLMConfig()
        self.proposal, self.events, self.review = proposal, events or [], review
        self.calls = []

    def research(self, who, system, prompt, web, effort=None):
        self.calls.append(("research", who, web))
        return f"{who} report text", (["https://example.com/a"] if web else [])

    def structured(self, who, system, prompt, model_cls, effort=None):
        self.calls.append(("structured", who, model_cls.__name__))
        if model_cls is AnalystView:
            return AnalystView(bias="bullish", confidence=65, horizon="1-3 days", key_points=["k"], risks=["r"],
                               summary=f"{who} summary")
        if model_cls is EventRisk:
            return EventRisk(events=self.events, summary="calendar")
        if model_cls is TradeProposal:
            return self.proposal
        if model_cls is RiskReview:
            return RiskReview(verdict=self.review, concerns=["c1"] if self.review == "reject" else [], summary="s")
        raise AssertionError(model_cls)


def setup(tmp_path):
    now = (BARS.index[-1] + timedelta(minutes=30)).tz_localize("UTC").to_pydatetime()
    price = float(BARS["close"].iloc[-1])
    spread = float(BARS["spread"].iloc[-1])
    cfg = DeskConfig(journal_dir=str(tmp_path / "desk"), book_file=str(tmp_path / "desk" / "book.json"))
    return now, price, spread, cfg


def atr_now():
    from gts import indicators as ind
    return float(ind.atr(BARS, 14).iloc[-1])


def buy(price, spread, sl_atr=2.0, rr=2.0, conf=70):
    a = atr_now()
    entry = price + spread
    return TradeProposal(action="BUY", confidence=conf, stop_loss=round(entry - sl_atr * a, 2),
                         take_profit=round(entry + rr * sl_atr * a, 2), horizon="1-3 days", thesis="t",
                         key_drivers=["d"], invalidation="i", dissent_considered="x")


def test_full_cycle_executes_paper_trade_after_human_approval(tmp_path):
    now, price, spread, cfg = setup(tmp_path)
    llm = FakeLLM(buy(price, spread))
    seen = {}
    rec = run_cycle(BARS, llm, RISK, cfg, 10000, lambda t: seen.update(t) or True, now=now, log=lambda m: None)
    assert rec["decision"] == "EXECUTED_PAPER"
    assert seen["action"] == "BUY" and seen["lots"] > 0
    # 5 analysts researched, 4 with web search; bull and bear debated; no web for technical/debate
    research = [c for c in llm.calls if c[0] == "research"]
    assert len(research) == 7 and sum(1 for c in research if c[2]) == 4
    book = PaperBook.load(cfg.book_file, 10000)
    assert book.position["direction"] == 1
    assert Path(rec["report"]).exists()
    saved = json.loads(next((tmp_path / "desk").glob("cycle_*.json")).read_text())
    assert saved["decision"] == "EXECUTED_PAPER"


def test_hold_stops_early(tmp_path):
    now, price, spread, cfg = setup(tmp_path)
    p = TradeProposal(action="HOLD", confidence=40, stop_loss=0, take_profit=0, horizon="1-3 days", thesis="mixed",
                      key_drivers=[], invalidation="", dissent_considered="")
    llm = FakeLLM(p)
    rec = run_cycle(BARS, llm, RISK, cfg, 10000, lambda t: pytest.fail("no approval for HOLD"), now=now,
                    log=lambda m: None)
    assert rec["decision"] == "HOLD"
    assert not any(c[1] == "AI Risk Officer" for c in llm.calls)


@pytest.mark.parametrize("kind,expect", [
    ("wrong_side", "stop on correct side"),
    ("low_rr", "reward/risk"),
    ("tight_stop", "stop distance vs ATR"),
    ("low_conf", "confidence"),
])
def test_code_validation_vetoes_bad_proposals(tmp_path, kind, expect):
    now, price, spread, cfg = setup(tmp_path)
    p = {"wrong_side": None, "low_rr": buy(price, spread, rr=1.0), "tight_stop": buy(price, spread, sl_atr=0.1),
         "low_conf": buy(price, spread, conf=40)}[kind]
    if kind == "wrong_side":
        b = buy(price, spread)
        p = b.model_copy(update={"stop_loss": b.take_profit + 5})
    rec = run_cycle(BARS, FakeLLM(p), RISK, cfg, 10000, lambda t: pytest.fail("must not reach human"), now=now,
                    log=lambda m: None)
    assert rec["decision"] == "VETOED" and expect in rec["reason"]


def test_high_impact_event_blackout(tmp_path):
    now, price, spread, cfg = setup(tmp_path)
    ev = [EconomicEvent(name="US CPI", currency="USD", time_utc=(now + timedelta(minutes=20)).isoformat(),
                        impact="high")]
    rec = run_cycle(BARS, FakeLLM(buy(price, spread), events=ev), RISK, cfg, 10000, lambda t: True, now=now,
                    log=lambda m: None)
    assert rec["decision"] == "VETOED" and "US CPI" in rec["reason"]


def test_ai_risk_officer_can_veto(tmp_path):
    now, price, spread, cfg = setup(tmp_path)
    rec = run_cycle(BARS, FakeLLM(buy(price, spread), review="reject"), RISK, cfg, 10000, lambda t: True, now=now,
                    log=lambda m: None)
    assert rec["decision"] == "VETOED" and "risk officer" in rec["reason"]


def test_human_can_reject(tmp_path):
    now, price, spread, cfg = setup(tmp_path)
    rec = run_cycle(BARS, FakeLLM(buy(price, spread)), RISK, cfg, 10000, lambda t: False, now=now, log=lambda m: None)
    assert rec["decision"] == "REJECTED_BY_HUMAN"
    assert PaperBook.load(cfg.book_file, 10000).position is None


def test_risk_engine_blocks_second_position(tmp_path):
    now, price, spread, cfg = setup(tmp_path)
    run_cycle(BARS, FakeLLM(buy(price, spread)), RISK, cfg, 10000, lambda t: True, now=now, log=lambda m: None)
    rec = run_cycle(BARS, FakeLLM(buy(price, spread)), RISK, cfg, 10000, lambda t: True, now=now, log=lambda m: None)
    assert rec["decision"] == "VETOED" and "already open" in rec["reason"]


def test_stale_data_refused_before_any_ai_call(tmp_path):
    now, price, spread, cfg = setup(tmp_path)
    llm = FakeLLM(buy(price, spread))
    with pytest.raises(ValueError, match="stale"):
        run_cycle(BARS, llm, RISK, cfg, 10000, lambda t: True, now=now + timedelta(hours=5), log=lambda m: None)
    assert llm.calls == []


def test_paper_book_settles_stop_on_later_bars(tmp_path):
    book = PaperBook.load(tmp_path / "b.json", 10000)
    idx = pd.date_range("2025-01-01", periods=3, freq="h")
    book.open(1, 0.1, idx[0], 2000.0, 0.3, sl=1995.0, tp=2010.0, contract_size=100, commission=0, meta={})
    later = pd.DataFrame({"open": [2000, 1998], "high": [2001, 1999], "low": [1997, 1990], "close": [1998, 1992],
                          "spread": [0.3, 0.3]}, index=idx[1:])
    ev = book.update(later)
    assert ev[0]["reason"] == "stop" and ev[0]["exit"] == 1995.0
    assert ev[0]["pnl"] == pytest.approx((1995.0 - 2000.3) * 0.1 * 100)
    assert book.position is None


# ---- ClaudeLLM error handling with a stubbed client (no network)

def _resp(stop, content=None, category=None):
    return SimpleNamespace(stop_reason=stop, content=content or [], container=None, parsed_output=None,
                           stop_details=SimpleNamespace(category=category) if category else None)


class StubClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.sent = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create, parse=self._create))

    def _create(self, **kw):
        self.sent.append(kw)
        return self.responses.pop(0)


def test_refusal_raises():
    llm = ClaudeLLM(LLMConfig(), client=StubClient([_resp("refusal", category="cyber")]))
    with pytest.raises(AIError, match="declined"):
        llm.research("News", "s", "p", web=True)


def test_pause_turn_is_resumed_and_text_returned():
    text = SimpleNamespace(type="text", text="final report")
    stub = StubClient([_resp("pause_turn", [SimpleNamespace(type="server_tool_use")]), _resp("end_turn", [text])])
    llm = ClaudeLLM(LLMConfig(), client=stub)
    out, _ = llm.research("News", "s", "p", web=True)
    assert out == "final report"
    assert len(stub.sent) == 2 and stub.sent[1]["messages"][-1]["role"] == "assistant"
    assert stub.sent[0]["fallbacks"] == "default" and stub.sent[0]["tools"][0]["type"] == "web_search_20260318"
