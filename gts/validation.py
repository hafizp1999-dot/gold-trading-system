"""Validation department.

Walk-forward analysis: the data is split into consecutive windows. For each
window the best parameters are chosen on the in-sample (IS) part only and then
traded, unchanged, on the following out-of-sample (OOS) part. Only the stitched
OOS results count. This is the only honest estimate of future performance.

Monte Carlo: OOS trades are resampled many times to see how bad the drawdown
can plausibly get with the same edge but a different order of trades.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .backtest import CostConfig, run_backtest
from .metrics import compute_metrics, max_drawdown, score
from .risk import RiskConfig
from .strategies import StrategySpec


@dataclass
class Gates:
    min_oos_trades: int = 30
    min_profit_factor: float = 1.2
    max_drawdown: float = 0.20
    mc_dd95_max: float = 0.25
    min_profitable_folds: float = 0.5


def param_grid(grid: dict):
    keys = list(grid)
    for combo in itertools.product(*(grid[k] for k in keys)):
        p = dict(zip(keys, combo))
        if "fast" in p and "slow" in p and p["fast"] >= p["slow"]:
            continue
        if "entry" in p and "exit" in p and p["exit"] >= p["entry"]:
            continue
        yield p


def evaluate(df, spec: StrategySpec, params, equity0, risk_cfg, cost):
    sig = spec.fn(df, params)
    res = run_backtest(df, sig, params, equity0, risk_cfg, cost)
    return res, compute_metrics(res.trades, res.equity, equity0)


def optimise(df, spec, equity0, risk_cfg, cost, min_trades):
    best = None
    for p in param_grid(spec.grid):
        _, m = evaluate(df, spec, p, equity0, risk_cfg, cost)
        s = score(m, min_trades)
        if best is None or s > best[0]:
            best = (s, p, m)
    return best


def walk_forward(df: pd.DataFrame, spec: StrategySpec, equity0: float, risk_cfg: RiskConfig, cost: CostConfig,
                 folds: int = 6, is_ratio: float = 0.7, warmup_bars: int = 300, min_is_trades: int = 20) -> dict:
    """Anchored-window walk forward. Each fold: IS = window * is_ratio, OOS = rest.
    OOS backtests include `warmup_bars` of history so indicators are ready, but
    trades are only counted from the OOS start."""
    n = len(df)
    win = n // folds
    if win * (1 - is_ratio) < 50:
        raise ValueError(f"Not enough data: {n} bars for {folds} folds. Use more history or fewer folds.")
    fold_rows, oos_trades, oos_eq_parts = [], [], []
    equity = equity0
    for k in range(folds):
        a, b = k * win, (k + 1) * win if k < folds - 1 else n
        split = a + int((b - a) * is_ratio)
        is_df = df.iloc[a:split]
        s, p, m_is = optimise(is_df, spec, equity0, risk_cfg, cost, min_is_trades)
        start = max(0, split - warmup_bars)
        oos_full = df.iloc[start:b]
        sig = spec.fn(oos_full, p)
        sig.iloc[: split - start, sig.columns.get_loc("signal")] = 0  # no trading in warm-up
        res = run_backtest(oos_full, sig, p, equity, risk_cfg, cost)
        eq = res.equity.iloc[split - start:]
        m_oos = compute_metrics(res.trades, eq, equity)
        fold_rows.append({"fold": k + 1, "is_start": str(is_df.index[0]), "oos_start": str(df.index[split]),
                          "oos_end": str(df.index[b - 1]), "params": p, "is_pf": m_is["profit_factor"],
                          "is_trades": m_is["trades"], "oos_pf": m_oos["profit_factor"],
                          "oos_trades": m_oos["trades"], "oos_return": m_oos["return_pct"],
                          "oos_dd": m_oos["max_drawdown"], "halted": res.halted})
        oos_trades.append(res.trades)
        oos_eq_parts.append(eq)
        equity = float(eq.iloc[-1])
    trades = pd.concat(oos_trades, ignore_index=True) if oos_trades else pd.DataFrame()
    equity_curve = pd.concat(oos_eq_parts)
    equity_curve = equity_curve[~equity_curve.index.duplicated(keep="last")]
    return {"folds": pd.DataFrame(fold_rows), "trades": trades, "equity": equity_curve,
            "metrics": compute_metrics(trades, equity_curve, equity0)}


def monte_carlo_dd(trades: pd.DataFrame, equity0: float, runs: int = 2000, seed: int = 7) -> dict:
    if len(trades) < 2:
        return {"dd_p50": float("nan"), "dd_p95": float("nan"), "loss_prob": float("nan")}
    rng = np.random.default_rng(seed)
    r = (trades["pnl"] / equity0).to_numpy()  # pnl as a fraction of starting equity
    dds, finals = [], []
    for _ in range(runs):
        path = equity0 * (1 + np.cumsum(rng.choice(r, size=len(r), replace=True)))
        path = np.concatenate([[equity0], path])
        dds.append(max_drawdown(pd.Series(np.maximum(path, 1e-9))))
        finals.append(path[-1])
    return {"dd_p50": float(np.percentile(dds, 50)), "dd_p95": float(np.percentile(dds, 95)),
            "loss_prob": float(np.mean(np.array(finals) < equity0))}


def apply_gates(m: dict, mc: dict, folds: pd.DataFrame, g: Gates) -> list[tuple[str, bool, str]]:
    prof = float((folds["oos_return"] > 0).mean()) if len(folds) else 0.0
    return [
        ("OOS trades", m["trades"] >= g.min_oos_trades, f"{m['trades']} (need >= {g.min_oos_trades})"),
        ("OOS profit factor", m["profit_factor"] >= g.min_profit_factor,
         f"{m['profit_factor']:.2f} (need >= {g.min_profit_factor})"),
        ("OOS max drawdown", m["max_drawdown"] <= g.max_drawdown,
         f"{m['max_drawdown']:.1%} (limit {g.max_drawdown:.0%})"),
        ("Monte Carlo DD 95%", mc["dd_p95"] <= g.mc_dd95_max, f"{mc['dd_p95']:.1%} (limit {g.mc_dd95_max:.0%})"),
        ("Profitable folds", prof >= g.min_profitable_folds, f"{prof:.0%} (need >= {g.min_profitable_folds:.0%})"),
    ]
