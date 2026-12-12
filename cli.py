"""Gold trading system command line.

  python cli.py check                         # validate the data file
  python cli.py backtest  --strategy ema_trend --params '{"fast":20,"slow":100,"adx_min":20,"sl_atr":2,"tp_atr":0}'
  python cli.py validate  --strategy ema_trend   # walk-forward + Monte Carlo + PASS/FAIL gates
  python cli.py research                         # validate every strategy, rank them
  python cli.py paper     --strategy ema_trend --replay data/XAUUSD_H1.csv --from 2025-06-01
  python cli.py paper     --strategy ema_trend --mt5      # live MT5 prices, simulated orders
  python cli.py desk      [--mt5]                        # one AI desk cycle: analysts, debate, decision
  python cli.py desk-status                              # AI desk paper record
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from gts.backtest import run_backtest
from gts.config import cost_config, gates, load_config, risk_config
from gts.data import data_summary, load_bars
from gts.metrics import compute_metrics
from gts.report import write_report
from gts.strategies import STRATEGIES, get_strategy
from gts.validation import apply_gates, monte_carlo_dd, walk_forward


def _bars(cfg, path=None):
    d = cfg["data"]
    return load_bars(path or d["file"], d.get("point", 0.01), d.get("default_spread"))


def _research_bars(cfg, path=None):
    """Data used for research/validation: everything BEFORE the holdout start.
    The holdout period is touched only by the `holdout` command."""
    df = _bars(cfg, path)
    hs = cfg["validation"].get("holdout_start")
    if hs:
        df = df[df.index < pd.Timestamp(hs)]
        print(f"(research data ends before holdout {hs}: {len(df)} bars)")
    return df


def cmd_holdout(cfg, a):
    hs = cfg["validation"].get("holdout_start")
    if not hs:
        sys.exit("Set validation.holdout_start in config.yaml first.")
    full = _bars(cfg, a.data)
    spec = get_strategy(a.strategy)
    p = json.loads(a.params)
    eq0 = cfg["account"]["starting_equity"]
    start = full.index.searchsorted(pd.Timestamp(hs))
    warm = cfg["validation"]["warmup_bars"] * 10
    df = full.iloc[max(0, start - warm):]
    sig = spec.fn(df, p)
    sig.iloc[: start - max(0, start - warm), sig.columns.get_loc("signal")] = 0
    res = run_backtest(df, sig, p, eq0, risk_config(cfg), cost_config(cfg))
    eq = res.equity.iloc[start - max(0, start - warm):]
    m = compute_metrics(res.trades, eq, eq0)
    print(f"\nHOLDOUT {spec.name} {p} from {hs} (never used in research)")
    _print_metrics(m)
    g = gates(cfg)
    ok = m["profit_factor"] >= g.min_profit_factor and m["max_drawdown"] <= g.max_drawdown and m["net_profit"] > 0
    print(f"\nHOLDOUT VERDICT: {'PASS' if ok else 'FAIL'} (PF >= {g.min_profit_factor}, DD <= {g.max_drawdown:.0%}, profit > 0)")
    out = write_report(Path("reports") / f"holdout_{spec.name}.html", f"Holdout: {spec.name}", m, eq, res.trades,
                       notes=[f"Fixed parameters chosen on data before {hs}. Run once; re-running after changes "
                              "turns the holdout into in-sample data."])
    print(f"report: {out}")


def _print_metrics(m):
    for k, v in m.items():
        if k in ("return_pct", "cagr", "max_drawdown", "win_rate"):
            print(f"  {k:15s} {v:9.1%}")
        elif isinstance(v, float):
            print(f"  {k:15s} {v:12,.2f}")
        else:
            print(f"  {k:15s} {v}")


def cmd_check(cfg, a):
    df = _bars(cfg, a.data)
    print(json.dumps(data_summary(df), indent=2))


def cmd_backtest(cfg, a):
    df = _bars(cfg, a.data)
    spec = get_strategy(a.strategy)
    p = json.loads(a.params)
    eq0 = cfg["account"]["starting_equity"]
    res = run_backtest(df, spec.fn(df, p), p, eq0, risk_config(cfg), cost_config(cfg))
    m = compute_metrics(res.trades, res.equity, eq0)
    print(f"\nBACKTEST {spec.name} {p}  (in-sample: optimistic by nature)")
    _print_metrics(m)
    out = write_report(Path("reports") / f"backtest_{spec.name}.html", f"Backtest: {spec.name}", m, res.equity,
                       res.trades, notes=["Single backtest on all data. Use `validate` for an honest estimate."])
    print(f"\nreport: {out}")


def _validate(cfg, df, name, quiet=False):
    v = cfg["validation"]
    spec = get_strategy(name)
    eq0 = cfg["account"]["starting_equity"]
    wf = walk_forward(df, spec, eq0, risk_config(cfg), cost_config(cfg), v["folds"], v["is_ratio"],
                      v["warmup_bars"], v["min_is_trades"])
    mc = monte_carlo_dd(wf["trades"], eq0)
    g = apply_gates(wf["metrics"], mc, wf["folds"], gates(cfg))
    return spec, wf, mc, g


def cmd_validate(cfg, a):
    df = _research_bars(cfg, a.data)
    spec, wf, mc, g = _validate(cfg, df, a.strategy)
    print(f"\nWALK-FORWARD {spec.name}: out-of-sample results only")
    print(wf["folds"][["fold", "oos_start", "params", "oos_trades", "oos_pf", "oos_return", "oos_dd"]]
          .to_string(index=False))
    _print_metrics(wf["metrics"])
    print(f"  MC drawdown p95 {mc['dd_p95']:.1%}, chance of loss {mc['loss_prob']:.1%}")
    for n, ok, d in g:
        print(f"  [{'PASS' if ok else 'FAIL'}] {n}: {d}")
    verdict = all(x[1] for x in g)
    print(f"\nVERDICT: {'PASS - may go to paper trading' if verdict else 'FAIL - do not trade this'}")
    notes = []
    if "SYNTHETIC" in str(a.data or cfg["data"]["file"]).upper():
        notes.append("SYNTHETIC DATA: this tests the software only and says nothing about real gold.")
    out = write_report(Path("reports") / f"validate_{spec.name}.html", f"Walk-forward: {spec.name}",
                       wf["metrics"], wf["equity"], wf["trades"], wf["folds"], g, mc, notes)
    print(f"report: {out}")
    last = wf["folds"].iloc[-1]["params"]
    print(f"latest-fold params (use for paper): {json.dumps(last)}")
    return verdict


def cmd_research(cfg, a):
    df = _research_bars(cfg, a.data)
    rows = []
    for name in STRATEGIES:
        print(f"validating {name} ...", flush=True)
        spec, wf, mc, g = _validate(cfg, df, name)
        m = wf["metrics"]
        rows.append({"strategy": name, "verdict": "PASS" if all(x[1] for x in g) else "FAIL",
                     "oos_trades": m["trades"], "profit_factor": round(m["profit_factor"], 2),
                     "return": f"{m['return_pct']:.1%}", "max_dd": f"{m['max_drawdown']:.1%}",
                     "sharpe": round(m["sharpe"], 2), "mc_dd95": f"{mc['dd_p95']:.1%}",
                     "params": json.dumps(wf["folds"].iloc[-1]["params"])})
    t = pd.DataFrame(rows).sort_values(["verdict", "profit_factor"], ascending=[False, False])
    print("\n" + t.to_string(index=False))
    Path("reports").mkdir(exist_ok=True)
    t.to_csv("reports/research_summary.csv", index=False)
    print("\nsaved reports/research_summary.csv")


def cmd_paper(cfg, a):
    from gts.paper import CsvReplayFeed, MT5Feed, PaperTrader
    spec = get_strategy(a.strategy)
    if not a.params:
        sys.exit("--params is required: use the latest-fold params printed by `validate`.")
    p = json.loads(a.params)
    pc = cfg.get("paper", {})
    trader = PaperTrader(spec, p, cfg["account"]["starting_equity"], risk_config(cfg), cost_config(cfg),
                         pc.get("journal", "reports/paper_journal.jsonl"), cfg["validation"]["warmup_bars"])
    if a.mt5:
        feed = MT5Feed(a.symbol, a.timeframe)
        hist = feed.history()
        start = hist.index[-1]
    else:
        if not a.replay or not a.start:
            sys.exit("Replay mode needs --replay FILE and --from DATE")
        d = cfg["data"]
        feed = CsvReplayFeed(a.replay, d.get("point", 0.01), d.get("default_spread"))
        start = pd.Timestamp(a.start)
        hist = feed.history(start)
    trader.begin(hist)
    status = None
    for bar in feed.bars(start):
        status = trader.on_bar(bar)
    print(f"\nfinal: {status}")


def cmd_desk(cfg, a):
    from datetime import datetime, timezone
    from gts.ai.desk import DeskConfig, run_cycle
    from gts.ai.llm import ClaudeLLM, LLMConfig
    dc = cfg.get("desk", {})
    desk_cfg = DeskConfig(**dc.get("rules", {}), commission_per_lot_side=cfg["costs"]["commission_per_lot_side"])
    llm = ClaudeLLM(LLMConfig(**dc.get("llm", {})))
    if a.mt5:
        from gts.paper import MT5Feed
        bars = MT5Feed(a.symbol, "H1").history(count=8000)
    else:
        bars = _bars(cfg, a.data)
    now = pd.Timestamp(a.now).tz_localize("UTC").to_pydatetime() if a.now else datetime.now(timezone.utc)

    def approve(ticket):
        print("\n" + "=" * 60 + "\nTRADE TICKET (PAPER)")
        for k, v in ticket.items():
            print(f"  {k:12s} {v}")
        if a.auto_approve:
            print("  auto-approved (--auto-approve, paper only)")
            return True
        return input("Approve this paper trade? type 'yes' to approve: ").strip().lower() == "yes"

    rec = run_cycle(bars, llm, risk_config(cfg), desk_cfg, cfg["account"]["starting_equity"], approve, now=now,
                    quant_params=dc.get("quant_params"))
    print(f"\nreport: {rec['report']}")


def cmd_desk_status(cfg, a):
    from gts.ai.desk import DeskConfig
    from gts.ai.paperbook import PaperBook
    dc = DeskConfig(**cfg.get("desk", {}).get("rules", {}))
    book = PaperBook.load(dc.book_file, cfg["account"]["starting_equity"])
    print(json.dumps({"stats": book.stats(), "open_position": book.position, "last_trades": book.closed[-10:]},
                     indent=2, default=str))


def main(argv=None):
    ap = argparse.ArgumentParser(description="XAUUSD research and paper trading system")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--data", help="override data file")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    b = sub.add_parser("backtest"); b.add_argument("--strategy", required=True); b.add_argument("--params", required=True)
    v = sub.add_parser("validate"); v.add_argument("--strategy", required=True)
    sub.add_parser("research")
    ho = sub.add_parser("holdout"); ho.add_argument("--strategy", required=True); ho.add_argument("--params", required=True)
    pp = sub.add_parser("paper")
    pp.add_argument("--strategy", required=True); pp.add_argument("--params")
    pp.add_argument("--replay"); pp.add_argument("--from", dest="start")
    pp.add_argument("--mt5", action="store_true"); pp.add_argument("--symbol", default="XAUUSD")
    pp.add_argument("--timeframe", default="H1")
    dk = sub.add_parser("desk", help="run one AI desk cycle (paper)")
    dk.add_argument("--mt5", action="store_true"); dk.add_argument("--symbol", default="XAUUSD")
    dk.add_argument("--auto-approve", action="store_true", help="skip the human prompt (paper only)")
    dk.add_argument("--now", help="override current UTC time, e.g. 2026-12-12 14:00 (for replays)")
    sub.add_parser("desk-status")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    {"check": cmd_check, "backtest": cmd_backtest, "validate": cmd_validate,
     "research": cmd_research, "paper": cmd_paper,
     "desk": cmd_desk, "holdout": cmd_holdout, "desk-status": cmd_desk_status}[a.cmd](cfg, a)


if __name__ == "__main__":
    main()
