from __future__ import annotations

import numpy as np
import pandas as pd


def max_drawdown(equity: pd.Series) -> float:
    peak = equity.cummax()
    return float((1 - equity / peak).max()) if len(equity) else 0.0


def compute_metrics(trades: pd.DataFrame, equity: pd.Series, starting_equity: float) -> dict:
    n = len(trades)
    pnl = trades["pnl"] if n else pd.Series(dtype=float)
    wins, losses = pnl[pnl > 0], pnl[pnl <= 0]
    gross_win, gross_loss = float(wins.sum()), float(-losses.sum())
    daily = equity.resample("1D").last().dropna()
    rets = daily.pct_change().dropna()
    sharpe = float(rets.mean() / rets.std() * np.sqrt(252)) if len(rets) > 2 and rets.std() > 0 else 0.0
    years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1e-9) if len(equity) > 1 else 1e-9
    final = float(equity.iloc[-1]) if len(equity) else starting_equity
    cagr = (final / starting_equity) ** (1 / years) - 1 if final > 0 else -1.0
    mdd = max_drawdown(equity)
    return {
        "trades": n,
        "net_profit": final - starting_equity,
        "return_pct": final / starting_equity - 1,
        "cagr": cagr,
        "max_drawdown": mdd,
        "profit_factor": gross_win / gross_loss if gross_loss > 0 else (float("inf") if gross_win > 0 else 0.0),
        "win_rate": len(wins) / n if n else 0.0,
        "avg_win": float(wins.mean()) if len(wins) else 0.0,
        "avg_loss": float(losses.mean()) if len(losses) else 0.0,
        "expectancy": float(pnl.mean()) if n else 0.0,
        "sharpe": sharpe,
        "calmar": cagr / mdd if mdd > 0 else 0.0,
    }


def score(m: dict, min_trades: int) -> float:
    """Objective used to pick parameters in-sample. Penalises few trades and
    deep drawdowns rather than rewarding raw profit (which favours overfitting)."""
    if m["trades"] < min_trades or m["net_profit"] <= 0:
        return -1e9 + m["net_profit"]
    pf = min(m["profit_factor"], 5.0)
    return pf * np.sqrt(m["trades"]) * (1 - m["max_drawdown"])
