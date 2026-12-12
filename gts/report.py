"""Monitoring department: self-contained HTML report (no external libraries)."""
from __future__ import annotations

import html
import json
from pathlib import Path

import pandas as pd


def _svg_line(series: pd.Series, width=900, height=260, color="#c8a13a") -> str:
    s = series.dropna()
    if len(s) < 2:
        return "<p>Not enough data for chart.</p>"
    step = max(1, len(s) // 1500)
    s = s.iloc[::step]
    lo, hi = float(s.min()), float(s.max())
    rng = hi - lo or 1.0
    pad = 30
    pts = " ".join(
        f"{pad + i * (width - 2 * pad) / (len(s) - 1):.1f},{height - pad - (v - lo) * (height - 2 * pad) / rng:.1f}"
        for i, v in enumerate(s.to_numpy()))
    return (f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="Equity curve">'
            f'<rect width="{width}" height="{height}" fill="#fafaf7"/>'
            f'<text x="{pad}" y="18" font-size="12" fill="#555">{hi:,.0f}</text>'
            f'<text x="{pad}" y="{height - 8}" font-size="12" fill="#555">{lo:,.0f}</text>'
            f'<text x="{width - pad}" y="{height - 8}" font-size="12" fill="#555" text-anchor="end">'
            f'{html.escape(str(s.index[0].date()))} → {html.escape(str(s.index[-1].date()))}</text>'
            f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{pts}"/></svg>')


def _fmt(k, v):
    if isinstance(v, float):
        if k in ("return_pct", "cagr", "max_drawdown", "win_rate"):
            return f"{v:.1%}"
        return f"{v:,.2f}"
    return html.escape(str(v))


def write_report(path: str | Path, title: str, metrics: dict, equity: pd.Series, trades: pd.DataFrame,
                 folds: pd.DataFrame | None = None, gates: list | None = None, mc: dict | None = None,
                 notes: list[str] | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = "".join(f"<tr><th>{html.escape(k)}</th><td>{_fmt(k, v)}</td></tr>" for k, v in metrics.items())
    parts = [f"<h1>{html.escape(title)}</h1>"]
    for n in notes or []:
        parts.append(f'<p class="note">{html.escape(n)}</p>')
    if gates:
        ok = all(g[1] for g in gates)
        parts.append(f'<h2>Verdict: <span class="{"pass" if ok else "fail"}">{"PASS" if ok else "FAIL"}</span></h2>')
        parts.append("<table>" + "".join(
            f'<tr><th>{html.escape(n)}</th><td class="{"pass" if p else "fail"}">{"PASS" if p else "FAIL"}</td>'
            f"<td>{html.escape(d)}</td></tr>" for n, p, d in gates) + "</table>")
    parts.append("<h2>Equity</h2>" + _svg_line(equity))
    parts.append(f"<h2>Metrics</h2><table>{rows}</table>")
    if mc:
        parts.append("<h2>Monte Carlo (trade resampling)</h2><table>" + "".join(
            f"<tr><th>{k}</th><td>{v:.1%}</td></tr>" for k, v in mc.items()) + "</table>")
    if folds is not None and len(folds):
        f = folds.copy()
        f["params"] = f["params"].map(lambda p: json.dumps(p))
        parts.append("<h2>Walk-forward folds</h2>" + f.to_html(index=False, float_format=lambda x: f"{x:,.3f}"))
    if len(trades):
        parts.append(f"<h2>Trades ({len(trades)}, last 200)</h2>" +
                     trades.tail(200).to_html(index=False, float_format=lambda x: f"{x:,.2f}"))
    css = ("body{font-family:system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#222}"
           "table{border-collapse:collapse;margin:.5rem 0 1.5rem;font-size:13px}"
           "th,td{border:1px solid #ddd;padding:4px 8px;text-align:left}"
           ".pass{color:#1a7f37;font-weight:600}.fail{color:#c62828;font-weight:600}"
           ".note{background:#fff8e1;border-left:4px solid #c8a13a;padding:.5rem .8rem}")
    path.write_text(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
                    f"<style>{css}</style></head><body>{''.join(parts)}</body></html>", encoding="utf-8")
    return path
