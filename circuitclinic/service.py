"""Technician-approved service report.

The software never approves anything by itself. A named technician must confirm
every check, and approval of a repair is only offered after the repair check has
passed. The report never states that equipment is clinically safe.
"""
from __future__ import annotations

from dataclasses import dataclass
from html import escape

from .explain import _table, component_rows, report_html
from .investigation import Investigation
from .measurement import format_reading

CHECKS = (
    "I reviewed the readings and the evidence in this report.",
    "I performed or supervised the repair described here.",
    "I understand that this software does not certify equipment as safe. The required electrical safety and performance "
    "tests must be done under hospital procedure before the equipment is used.",
)
APPROVE, RETURN = "Repair accepted", "Not accepted, more work needed"


@dataclass(frozen=True)
class Approval:
    technician: str
    decision: str
    notes: str
    when: str
    case_key: tuple  # ties the approval to the exact readings it was given for


def case_key(inv: Investigation, check: Investigation | None) -> tuple:
    def values(x):
        return tuple((e["measurement"].test.kind, e["measurement"].test.freq, e["measurement"].value) for e in x.log) if x else ()
    return values(inv), (check.replaced if check else ()), values(check)


def repair_verified(check: Investigation | None) -> bool:
    return check is not None and check.verdict().headline == "Repair verified"


def approve(inv, check, technician: str, decision: str, checks, notes: str, when: str) -> Approval:
    """Create an approval, or raise ValueError with a plain reason."""
    if len(technician.strip()) < 2:
        raise ValueError("Enter the technician's name.")
    if decision not in (APPROVE, RETURN):
        raise ValueError("Choose a decision.")
    if decision == APPROVE:
        if not repair_verified(check):
            raise ValueError("The repair check has not passed, so this repair cannot be accepted.")
        if len(checks) != len(CHECKS) or not all(checks):
            raise ValueError("Confirm every statement before accepting the repair.")
    return Approval(technician.strip()[:80], decision, notes.strip()[:1000], when, case_key(inv, check))


def service_report_html(inv: Investigation, check: Investigation | None, approval: Approval | None, equipment: dict, when: str) -> str:
    valid = approval is not None and approval.case_key == case_key(inv, check)
    status = "DRAFT: not approved by a technician" if not valid else f"{approval.decision} by {approval.technician}, {approval.when}"
    before = component_rows(inv, int(inv.posterior.probabilities.argmax()))
    parts = [f"<div class='v'><b>{escape(status)}</b>This report does not certify that any equipment is clinically safe to use.</div>",
             "<h2>Equipment</h2>", _table([{"Item": k, "Details": v or "Not given"} for k, v in equipment.items()])]
    if check is None:
        parts.append("<h2>Repair</h2><p>No repair has been recorded.</p>")
    else:
        v = check.verdict()
        after = component_rows(check, int(check.posterior.probabilities.argmax()))
        parts += [f"<h2>Repair</h2><p>Parts replaced: {escape(', '.join(check.replaced))}</p>",
                  f"<h2>Repair check: {escape(v.headline)}</h2><p>{escape(v.detail)}</p>",
                  _table([{"Part": a["Part"], "Design value": a["Design value"], "Before repair": f"{a['Estimated value']} ({a['Judgement'].lower()})",
                           "After repair": f"{b['Estimated value']} ({b['Judgement'].lower()})"} for a, b in zip(before, after)]),
                  "<h2>Readings taken after the repair</h2>",
                  _table([{"Test": e["measurement"].test.label, "Reading": _reading(e)} for e in check.log])]
    if valid:
        parts += ["<h2>Technician's decision</h2>",
                  _table([{"Technician": approval.technician, "Decision": approval.decision, "Date and time": approval.when, "Notes": approval.notes or "None"}])]
        if approval.decision == APPROVE:
            parts.append("<p>Statements confirmed:</p><ul>" + "".join(f"<li>{escape(c)}</li>" for c in CHECKS) + "</ul>")
    else:
        parts.append("<h2>Technician's decision</h2><p>Name: ______________________ &nbsp; Signature: ______________________ &nbsp; Date: ______________</p>")
    base = report_html(inv, when).replace("<h1>Diagnostic report</h1>", "<h1>Service report</h1>").replace(
        "diagnostic report</title>", "service report</title>")
    marker = "<h2>Circuit</h2>"
    head, tail = base.split(marker, 1)
    return head + "".join(parts) + marker + tail


def _reading(e) -> str:
    return format_reading(e["measurement"].test.kind, e["measurement"].value)


