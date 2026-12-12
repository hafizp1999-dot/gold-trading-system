import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from gts.backtest import CostConfig, run_backtest  # noqa: E402
from gts.data import DataError, load_bars  # noqa: E402
from gts.paper import PaperTrader  # noqa: E402
from gts.risk import RiskConfig, RiskManager  # noqa: E402
from gts.strategies import STRATEGIES, get_strategy  # noqa: E402
from gts.validation import monte_carlo_dd, walk_forward  # noqa: E402
from make_synthetic import make  # noqa: E402

NO_COST = CostConfig(0, 0, 0, 0)
LOOSE = RiskConfig(risk_per_trade=0.01, max_daily_loss=1.0, max_drawdown=1.0, max_spread=10, blocked_hours_utc=[])


def bars(rows, start="2024-01-01 00:00", spread=0.0):
    idx = pd.date_range(start, periods=len(rows), freq="h")
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx, dtype=float)
    df["spread"] = spread
    df.index.name = "time"
    return df


def sigs(df, signal, atr=1.0):
    return pd.DataFrame({"signal": signal, "atr": atr}, index=df.index)


# ---------------- data ----------------

def test_mt5_export_is_parsed_and_spread_converted(tmp_path):
    f = tmp_path / "x.csv"
    f.write_text("<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>\t<VOL>\t<SPREAD>\n"
                 "2024.01.02\t01:00:00\t2063.10\t2065.00\t2062.00\t2064.50\t1200\t0\t25\n"
                 "2024.01.02\t02:00:00\t2064.50\t2066.00\t2063.00\t2065.20\t1100\t0\t30\n")
    df = load_bars(f)
    assert list(df["spread"]) == pytest.approx([0.25, 0.30])
    assert df.index[0] == pd.Timestamp("2024-01-02 01:00")


def test_missing_spread_without_default_is_an_error(tmp_path):
    f = tmp_path / "x.csv"
    f.write_text("time,open,high,low,close\n2024-01-01 00:00,1,2,0.5,1.5\n")
    with pytest.raises(DataError, match="no spread column"):
        load_bars(f)


def test_bad_bars_are_rejected(tmp_path):
    f = tmp_path / "x.csv"
    f.write_text("time,open,high,low,close,spread\n2024-01-01 00:00,10,9,11,10,0.2\n")
    with pytest.raises(DataError, match="high < low"):
        load_bars(f)


# ---------------- strategies: no look-ahead ----------------

@pytest.mark.parametrize("name", list(STRATEGIES))
def test_signals_do_not_change_when_future_bars_are_added(name):
    df = make(0.5, seed=3).set_index("time")
    spec = get_strategy(name)
    p = {k: v[0] for k, v in spec.grid.items()}
    full = spec.fn(df, p)
    cut = 2000
    part = spec.fn(df.iloc[:cut], p)
    pd.testing.assert_series_equal(full["signal"].iloc[:cut], part["signal"], check_names=False)


# ---------------- backtest mechanics ----------------

def test_entry_is_next_bar_open_and_pays_spread():
    df = bars([[100, 101, 99, 100], [102, 103, 101, 102], [102, 103, 101, 103]], spread=0.5)
    res = run_backtest(df, sigs(df, [1, 1, 1], atr=10), {"sl_atr": 1}, 10000, LOOSE, NO_COST)
    t = res.trades.iloc[0]
    assert t["entry_time"] == df.index[1]
    assert t["entry"] == pytest.approx(102.5)  # bar-1 open + spread
    assert t["exit_reason"] == "end_of_data"


def test_stop_wins_when_stop_and_target_in_same_bar():
    df = bars([[100, 100, 100, 100], [100, 100, 100, 100], [100, 120, 80, 100]])
    res = run_backtest(df, sigs(df, [1, 1, 1], atr=5), {"sl_atr": 1, "tp_atr": 1}, 10000, LOOSE, NO_COST)
    t = res.trades.iloc[0]
    assert t["exit_reason"] == "stop" and t["exit"] == pytest.approx(95)


def test_gap_through_stop_fills_at_open_not_stop():
    df = bars([[100, 100, 100, 100], [100, 100, 100, 100], [90, 91, 89, 90]])
    res = run_backtest(df, sigs(df, [1, 1, 1], atr=5), {"sl_atr": 1}, 10000, LOOSE, NO_COST)
    assert res.trades.iloc[0]["exit"] == pytest.approx(90)


def test_pnl_uses_contract_size_and_costs():
    # long 1 lot-equivalent: risk 1% of 10000 = 100, stop 1.0 -> 1 lot (100 oz)
    df = bars([[100, 100, 100, 100], [100, 100, 100, 100], [100, 102, 100, 102], [102, 102, 102, 102]])
    cost = CostConfig(commission_per_lot_side=3.5, slippage=0, swap_long_per_lot=0, swap_short_per_lot=0)
    res = run_backtest(df, sigs(df, [1, 1, 0, 0], atr=1), {"sl_atr": 1}, 10000, LOOSE, cost)
    t = res.trades.iloc[0]
    assert t["lots"] == pytest.approx(1.0)
    assert t["pnl"] == pytest.approx(2 * 100 - 7)
    assert res.equity.iloc[-1] == pytest.approx(10000 + 193)


def test_short_trade_profit():
    df = bars([[100, 100, 100, 100], [100, 100, 100, 100], [98, 98, 97, 97], [97, 97, 97, 97]])
    res = run_backtest(df, sigs(df, [-1, -1, 0, 0], atr=5), {"sl_atr": 1}, 10000, LOOSE, NO_COST)
    t = res.trades.iloc[0]
    assert t["direction"] == "SHORT" and t["pnl"] > 0


def test_every_trade_needs_a_stop():
    df = bars([[100, 100, 100, 100]] * 3)
    with pytest.raises(ValueError, match="stop-loss"):
        run_backtest(df, sigs(df, [1, 1, 1]), {"sl_atr": 0}, 10000, LOOSE, NO_COST)


# ---------------- risk ----------------

def test_position_size_floors_and_vetoes_tiny_accounts():
    rm = RiskManager(RiskConfig(risk_per_trade=0.005, blocked_hours_utc=[]), 1000)
    d = rm.check_entry(1000, stop_distance=10, spread=0.3, hour_utc=10)  # 5 USD risk / (10*100) = 0.005 lot
    assert not d.approved and "below min lot" in d.reason
    d = rm.check_entry(100000, stop_distance=10, spread=0.3, hour_utc=10)  # 500/(1000) = 0.5 lot
    assert d.approved and d.lots == pytest.approx(0.5)


def test_spread_hour_daily_loss_and_kill_switch_vetoes():
    cfg = RiskConfig(max_daily_loss=0.02, max_drawdown=0.1, max_spread=0.6, blocked_hours_utc=[21])
    rm = RiskManager(cfg, 10000)
    rm.update_equity(10000, "d1")
    assert "spread" in rm.check_entry(10000, 5, 0.9, 10).reason
    assert "blocked" in rm.check_entry(10000, 5, 0.3, 21).reason
    assert "daily loss" in rm.check_entry(9790, 5, 0.3, 10).reason
    rm.update_equity(8900, "d1")
    assert rm.halted and "KILL SWITCH" in rm.check_entry(8900, 5, 0.3, 10).reason


def test_kill_switch_closes_position_in_backtest():
    df = bars([[100, 100, 100, 100], [100, 100, 100, 100], [100, 100, 99.5, 99.5], [99, 99, 99, 99]])
    cfg = RiskConfig(risk_per_trade=0.01, max_daily_loss=1, max_drawdown=0.004, blocked_hours_utc=[], max_spread=9)
    res = run_backtest(df, sigs(df, [1, 1, 1, 1], atr=1), {"sl_atr": 1}, 10000, cfg, NO_COST)
    assert res.trades.iloc[0]["exit_reason"] == "kill_switch"
    assert "KILL SWITCH" in res.halted


# ---------------- validation & paper ----------------

def test_walk_forward_runs_and_counts_only_oos():
    df = make(1.5, seed=5).set_index("time")
    spec = get_strategy("ema_trend")
    small = type(spec)(spec.name, spec.fn, {"fast": [20], "slow": [100], "adx_min": [20],
                                            "sl_atr": [2.0], "tp_atr": [0]}, "")
    wf = walk_forward(df, small, 10000, RiskConfig(), CostConfig(), folds=3, warmup_bars=300, min_is_trades=1)
    assert len(wf["folds"]) == 3
    first_oos = pd.Timestamp(wf["folds"].iloc[0]["oos_start"])
    assert (wf["trades"]["entry_time"] >= first_oos).all()
    mc = monte_carlo_dd(wf["trades"], 10000, runs=200)
    assert 0 <= mc["dd_p50"] <= mc["dd_p95"]


def test_paper_trading_matches_backtest(tmp_path):
    df = make(0.4, seed=9).set_index("time")
    spec = get_strategy("ema_trend")
    p = {"fast": 10, "slow": 50, "adx_min": 15, "sl_atr": 2.0, "tp_atr": 3.0}
    warm, start_i = 300, 300
    trader = PaperTrader(spec, p, 10000, RiskConfig(), CostConfig(), tmp_path / "j.jsonl", warm)
    trader.begin(df.iloc[:start_i])
    for i in range(start_i, start_i + 800):
        status = trader.on_bar(df.iloc[[i]])
    # reference: one backtest over the same window, trading disabled during warm-up
    ref_df = df.iloc[start_i - warm:start_i + 800]
    sig = spec.fn(ref_df, p)
    sig.iloc[:warm, sig.columns.get_loc("signal")] = 0
    ref = run_backtest(ref_df, sig, p, 10000, RiskConfig(), CostConfig(), close_at_end=False)
    closes = [json.loads(x) for x in (tmp_path / "j.jsonl").read_text().splitlines()]
    closes = [e for e in closes if e["event"] == "close"]
    assert len(closes) == len(ref.trades) > 0
    assert status["equity"] == pytest.approx(float(ref.equity.iloc[-1]))
