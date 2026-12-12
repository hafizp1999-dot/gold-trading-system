"""Desk control-room report: one HTML page per cycle showing every department."""
from __future__ import annotations

import html
import json
from pathlib import Path

BIAS_COLOR = {"bullish": "#1a7f37", "bearish": "#c62828", "neutral": "#6b6b6b"}
DECISION_COLOR = {"EXECUTED_PAPER": "#1a7f37", "HOLD": "#6b6b6b", "VETOED": "#c62828", "REJECTED_BY_HUMAN": "#b26a00"}


def _e(x) -> str:
    return html.escape(str(x))


def _para(text: str) -> str:
    return "".join(f"<p>{_e(line)}</p>" for line in str(text).split("\n") if line.strip())


def write_desk_report(path, rec: dict) -> Path:
    st = rec["stages"]
    tech = st.get("technical_snapshot", {})
    cards = []
    for key, a in st.get("analysts", {}).items():
        v = a["view"]
        if key == "events":
            body = "".join(f"<li>{_e(e['time_utc'])} · {_e(e['currency'])} · {_e(e['name'])} "
                           f"<b>{_e(e['impact'])}</b></li>" for e in v.get("events", []))
            head = f"<span class='pill'>{len(v.get('events', []))} events</span>"
            cards.append(f"<div class='card'><h3>{_e(a['title'])} {head}</h3><ul>{body or '<li>none</li>'}</ul>"
                         f"<details><summary>Full report</summary>{_para(a['report'])}</details></div>")
            continue
        color = BIAS_COLOR.get(v["bias"], "#333")
        src = "".join(f"<li><a href='{_e(u)}'>{_e(u)}</a></li>" for u in a.get("sources", [])[:12])
        cards.append(
            f"<div class='card'><h3>{_e(a['title'])} <span class='pill' style='background:{color}'>"
            f"{_e(v['bias'])} · {_e(v['confidence'])}</span></h3><p>{_e(v['summary'])}</p>"
            f"<ul>{''.join(f'<li>{_e(k)}</li>' for k in v['key_points'][:5])}</ul>"
            f"<details><summary>Full report</summary>{_para(a['report'])}"
            f"{'<h4>Sources</h4><ul>' + src + '</ul>' if src else ''}</details></div>")
    deb = st.get("debate", {})
    prop = st.get("proposal", {})
    val = st.get("validation", [])
    ro = st.get("risk_officer")
    re_ = st.get("risk_engine")
    dec = rec.get("decision", "?")
    pipeline = [
        ("Data", "ok"), ("Analysts", "ok" if st.get("analysts") else "-"), ("Debate", "ok" if deb else "-"),
        ("Head Trader", prop.get("action", "-")),
        ("Validation", "-" if not val else ("pass" if all(c[1] for c in val) else "FAIL")),
        ("AI Risk Officer", ro["verdict"] if ro else "-"),
        ("Risk Engine", "-" if not re_ else ("approve" if re_["approved"] else "VETO")),
        ("Human", "approved" if dec == "EXECUTED_PAPER" else ("rejected" if dec == "REJECTED_BY_HUMAN" else "-")),
        ("Paper", "filled" if dec == "EXECUTED_PAPER" else "-"),
    ]
    flow = "".join(f"<div class='step'><div class='sn'>{_e(n)}</div><div class='sv'>{_e(s)}</div></div>"
                   for n, s in pipeline)
    val_rows = "".join(f"<tr><td>{_e(n)}</td><td class='{'pass' if ok else 'fail'}'>{'PASS' if ok else 'FAIL'}</td>"
                       f"<td>{_e(d)}</td></tr>" for n, ok, d in val)
    book = rec.get("book", {})
    tf_rows = "".join(
        f"<tr><th>{tf}</th>" + "".join(f"<td>{_e(tech[tf].get(k))}</td>" for k in
                                        ("close", "ema20", "ema50", "ema200", "rsi14", "adx14", "atr14", "high_20", "low_20"))
        + "</tr>" for tf in ("H1", "H4", "D1") if tf in tech)
    css = """body{font-family:system-ui,sans-serif;max-width:1200px;margin:1.5rem auto;padding:0 1rem;color:#1d1d1d;background:#f6f5f0}
h1{margin:.2rem 0}.sub{color:#666}.decision{font-size:1.4rem;font-weight:700;color:#fff;padding:.4rem .9rem;border-radius:6px;display:inline-block}
.flow{display:flex;flex-wrap:wrap;gap:6px;margin:1rem 0}.step{background:#fff;border:1px solid #ddd;border-radius:6px;padding:.4rem .6rem;min-width:95px}
.sn{font-size:11px;color:#777;text-transform:uppercase}.sv{font-weight:600}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:12px}
.card{background:#fff;border:1px solid #ddd;border-radius:8px;padding:.8rem 1rem}.card h3{margin:.1rem 0 .5rem;font-size:1rem}
.pill{color:#fff;background:#555;border-radius:10px;padding:1px 8px;font-size:12px;margin-left:6px}
table{border-collapse:collapse;font-size:13px;background:#fff}th,td{border:1px solid #ddd;padding:4px 8px;text-align:left}
.pass{color:#1a7f37;font-weight:600}.fail{color:#c62828;font-weight:600}details{margin-top:.4rem;font-size:13px}
.warn{background:#fff8e1;border-left:4px solid #c8a13a;padding:.5rem .8rem}"""
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Gold AI Desk {_e(rec['time'])}</title>
<style>{css}</style></head><body>
<h1>Gold AI Desk · XAUUSD</h1><div class="sub">{_e(rec['time'])} · price {_e(tech.get('last_price'))} · spread {_e(tech.get('current_spread'))} · PAPER ONLY</div>
<p><span class="decision" style="background:{DECISION_COLOR.get(dec, '#333')}">{_e(dec)}</span> {_e(rec.get('reason', ''))}</p>
<div class="flow">{flow}</div>
<h2>Analysts</h2><div class="grid">{''.join(cards)}</div>
<h2>Technical snapshot (computed by code)</h2>
<table><tr><th></th><th>close</th><th>EMA20</th><th>EMA50</th><th>EMA200</th><th>RSI</th><th>ADX</th><th>ATR</th><th>20-bar high</th><th>20-bar low</th></tr>{tf_rows}</table>
<p>Coded strategy signals: {_e(json.dumps(tech.get('quant_signals', {})))}</p>
<h2>Debate</h2><div class="grid"><div class="card"><h3>Bull case</h3>{_para(deb.get('bull', ''))}</div>
<div class="card"><h3>Bear case</h3>{_para(deb.get('bear', ''))}</div></div>
<h2>Head Trader proposal</h2><div class="card"><p><b>{_e(prop.get('action'))}</b> · confidence {_e(prop.get('confidence'))} ·
SL {_e(prop.get('stop_loss'))} · TP {_e(prop.get('take_profit'))} · {_e(prop.get('horizon'))}</p>
<p>{_e(prop.get('thesis'))}</p><p><b>Invalidation:</b> {_e(prop.get('invalidation'))}</p>
<p><b>Dissent considered:</b> {_e(prop.get('dissent_considered'))}</p></div>
{'<h2>Code validation</h2><table>' + val_rows + '</table>' if val else ''}
{f"<h2>AI Risk Officer: {_e(ro['verdict'])}</h2><div class='card'><p>{_e(ro['summary'])}</p><ul>" + ''.join(f'<li>{_e(c)}</li>' for c in ro['concerns']) + "</ul></div>" if ro else ''}
{f"<h2>Risk engine</h2><p>{_e(re_['reason'])} · lots {_e(re_['lots'])}</p>" if re_ else ''}
<h2>Paper book</h2><table>{''.join(f'<tr><th>{_e(k)}</th><td>{_e(v)}</td></tr>' for k, v in book.items())}</table>
<p class="warn">AI decisions cannot be backtested honestly (models know past news). Judge this desk only on its
forward paper record over months. Not financial advice.</p>
</body></html>"""
    p = Path(path)
    p.write_text(page, encoding="utf-8")
    return p
