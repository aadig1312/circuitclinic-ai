"""A one-page repair job card that opens in any browser and can be printed or saved as a PDF."""
from __future__ import annotations

from html import escape

from .measurement import format_prob, format_reading
from .supply import ACTION_FOR, NAMES, part_rows

CSS = """body{font:14px/1.5 'Segoe UI',Arial,sans-serif;color:#10302f;max-width:760px;margin:28px auto;padding:0 20px}
h1{font-size:22px;margin:0}h2{font-size:15px;margin:22px 0 6px;color:#073b3a;border-bottom:2px solid #ff6b35;padding-bottom:3px}
table{border-collapse:collapse;width:100%}td,th{border:1px solid #c9d5d0;padding:5px 9px;text-align:left}th{background:#eef2ef}
.r{background:#073b3a;color:#fff;border-radius:8px;padding:12px 16px;margin:14px 0;font-size:17px}.n{color:#40595a;font-size:12.5px}
.s{display:flex;gap:30px;margin-top:34px}.s div{flex:1;border-top:1px solid #10302f;padding-top:4px;font-size:12.5px}@media print{body{margin:0 auto}}"""


def _table(head, rows):
    return "<table><tr>" + "".join(f"<th>{escape(x)}</th>" for x in head) + "</tr>" + "".join(
        "<tr>" + "".join(f"<td>{escape(str(x))}</td>" for x in r) + "</tr>" for r in rows) + "</table>"


def _readings(inv):
    rows = []
    for n, e in enumerate(inv.log, 1):
        m, best = e["measurement"], int(e["after"].argmax())
        rows.append((n, m.test.label, format_reading(m.test.kind, m.value), f"{NAMES[best]} ({format_prob(e['after'][best])})"))
    return _table(("No.", "Measurement", "Reading", "Likeliest cause after it"), rows)


def job_card(inv, when: str = "") -> str:
    """HTML for a diagnosis, or for a repair check together with the diagnosis before it."""
    case, check = (inv, None) if inv.original is None else (inv.original, inv)
    best, v = int(case.posterior.probabilities.argmax()), case.verdict()
    source = "Simulated unit" if case.scenario is not None else "Readings typed in by the user"
    out = [f"<h1>Repair job card</h1><div class=n>CircuitClinic AI. {escape(source)}.{' ' + escape(when) + '.' if when else ''}</div>"]
    result = f"Cause: {v.headline}" if v.status == "confirmed" else f"Cause not proven. {v.headline}"
    out.append(f"<div class=r>{escape(result)}<br><small>{escape(v.detail)}</small></div>")
    out.append("<h2>Evidence</h2>" + _readings(case))
    if v.status == "confirmed":
        rows = part_rows(case, best)
        out.append("<h2>Estimated condition of the parts</h2>" + _table(rows[0].keys(), [r.values() for r in rows]))
    if check is not None:
        w = check.verdict()
        out.append("<h2>Repair done</h2><p>" + "<br>".join(escape(ACTION_FOR[q]) + "." for q in check.replaced) + "</p>")
        out.append(f"<h2>Check after the repair: {escape(w.headline)}</h2><p>{escape(w.detail)}</p>" + _readings(check))
    out.append("<div class=s><div>Technician</div><div>Date</div><div>Approved by</div></div>")
    out.append("<p class=n>This card supports a qualified technician. It does not certify the equipment as safe. Required electrical safety tests must still be done.</p>")
    return f"<!doctype html><html lang=en><meta charset=utf-8><title>Repair job card</title><style>{CSS}</style><body>" + "".join(out) + "</body></html>"
