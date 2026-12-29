"""Module 5 - deterministic explanations and the final report.

No language model is used. Every sentence is filled in from numbers produced by
the inference engine and the planner.
"""
from __future__ import annotations

from html import escape

import numpy as np

from .circuit import COMPONENTS
from .faults import FAULTY, FULL_NAME, HARD_FAULTS, HYPOTHESES, HYPOTHESIS_NAMES, N_DRIFT, SERIES_OPEN
from .investigation import Investigation
from .measurement import KIND_LABEL, KINDS, format_freq, format_prob, format_reading
from .planner import RankedTest

ACTION = {"gain": "Measure the output voltage", "phase": "Measure the output phase",
          "current": "Measure the input current"}


def eng(value: float, unit: str) -> str:
    """Engineering notation: 0.01 H -> 10 mH."""
    for scale, prefix in ((1e6, "M"), (1e3, "k"), (1, ""), (1e-3, "m"), (1e-6, "µ"), (1e-9, "n"), (1e-12, "p")):
        if abs(value) >= scale * 0.9995:
            return f"{value / scale:.3g} {prefix}{unit}"
    return f"{value:.3g} {unit}"


UNITS = {"R": "Ω", "L": "H", "C": "F"}


def percent(multiplier: float) -> str:
    x = round(100 * (multiplier - 1))
    return f"{x:+d} %".replace("-", "−") if x else "0 %"


def why_this_test(inv: Investigation, choice: RankedTest) -> list[str]:
    """Plain-language reasons for a recommendation, as short paragraphs."""
    post, p = inv.posterior, inv.posterior.probabilities
    a, b = np.argsort(-p)[:2]
    t = choice.test
    out = []
    (ma, sa), (mb, sb) = post.predict_reading(a, t), post.predict_reading(b, t)
    out.append(
        f"If the truth is **{HYPOTHESIS_NAMES[a]}** ({p[a]:.0%}), this test should read about "
        f"**{format_reading(t.kind, ma)}**. If it is **{HYPOTHESIS_NAMES[b]}** ({p[b]:.0%}), about "
        f"**{format_reading(t.kind, mb)}**." + (
            "" if abs(ma - mb) > (sa + sb) else
            " Each explanation still allows a wide range of readings, so these two averages are only a guide."))
    out.append(
        f"Expected to remove **{choice.eig:.2f} of the {post.entropy_bits:.2f} bits** of uncertainty that remain, "
        f"at a cost of {choice.cost:g}.")
    best = {k: max((r.eig for r in inv.ranking if r.test.kind == k), default=0.0) for k in KINDS}
    if t.kind == "current" and best["current"] > 3 * max(best["gain"], best["phase"]):
        out.append(
            "Voltage tests have little left to offer here: the output voltage depends only on the products "
            "L·C and R·C, so different part combinations can give the same curve. Input current depends "
            "on C separately, which breaks the tie.")
    else:
        other = next((r for r in inv.ranking if r.test.kind != t.kind), None)
        if other:
            out.append(
                f"Next best of another type: {KIND_LABEL[other.test.kind].lower()} at {format_freq(other.test.freq)}, "
                f"{other.eig:.2f} bits for a cost of {other.cost:g}.")
    return out


def evidence_strength(inv: Investigation) -> np.ndarray:
    """log10 odds factor of each measurement for each hypothesis; (tests, hypotheses).

    +1 means the reading made this hypothesis 10 times more likely relative to
    all the others together; -2 means 100 times less likely.
    """
    rows = []
    for e, inc in zip(inv.log, inv.posterior.increments):
        q = np.maximum(e["before"], 1e-300)
        row = []
        for h in range(len(HYPOTHESES)):
            others = np.arange(len(HYPOTHESES)) != h
            lo = np.log(q[others]) + inc[others] - np.log(q[others].sum())
            row.append((inc[h] - np.logaddexp.reduce(lo)) / np.log(10))
        rows.append(row)
    return np.array(rows).reshape(-1, len(HYPOTHESES))


def strength_words(x: float) -> str:
    size = abs(x)
    if size < 0.3:
        return "Neutral"
    side = "Supports" if x > 0 else "Contradicts"
    if size >= 3:
        return f"{side}, over 1000 : 1"
    return f"{side}, {10**size:.0f} : 1" if size >= 0.7 else f"{side} slightly"


def evidence_for(inv: Investigation, h: int) -> list[dict]:
    """Prediction, observation and strength of every measurement for hypothesis h."""
    s = evidence_strength(inv)
    rows = []
    for i, e in enumerate(inv.log):
        m = e["measurement"]
        mu, sd = e["predicted"][h]
        rows.append({
            "Test": m.test.label,
            "Predicted beforehand": format_reading(m.test.kind, mu),
            "Observed": format_reading(m.test.kind, m.value),
            "Difference": f"{abs(m.value - mu) / sd:.1f} × expected spread",
            "Evidence": strength_words(s[i, h]),
        })
    return rows


def why_rejected(inv: Investigation, h: int) -> str:
    s = evidence_strength(inv)[:, h]
    i = int(s.argmin())
    if s[i] > -0.3:
        return "Not contradicted by any single reading."
    m = inv.log[i]["measurement"]
    mu, _ = inv.log[i]["predicted"][h]
    label = m.test.label[0].lower() + m.test.label[1:]
    return (f"{strength_words(s[i])} ({label}): "
            f"observed {format_reading(m.test.kind, m.value)}, expected about {format_reading(m.test.kind, mu)}.")


HARD_STATE = {SERIES_OPEN: "Suspect: open", N_DRIFT + 1: "Open", N_DRIFT + 2: "Shorted", N_DRIFT + 3: "Shorted", N_DRIFT + 4: "Shorted"}
HARD_TEXT = {
    SERIES_OPEN: "The series path is broken: either the resistor or the inductor is open. Terminal readings cannot tell which. "
                 "With the power off, check each part for continuity; the broken one shows no connection.",
    N_DRIFT + 1: "The capacitor is open (disconnected or failed).",
    N_DRIFT + 2: "The resistor is shorted.",
    N_DRIFT + 3: "The inductor is shorted.",
    N_DRIFT + 4: "The capacitor is shorted.",
}


def describe_truth(sc) -> str:
    """Plain description of the hidden state, for use after it is revealed."""
    if sc.h_index == SERIES_OPEN:
        return f"{FULL_NAME[sc.open_part]} open"
    if sc.h_index >= N_DRIFT:
        return HARD_FAULTS[sc.h_index - N_DRIFT][0]
    return ", ".join(f"{n} {percent(m)}" for n, m in zip(COMPONENTS, sc.multipliers))


def component_rows(inv: Investigation, h: int) -> list[dict]:
    est = inv.posterior.component_estimate(h)
    rows = []
    for i, c in enumerate(COMPONENTS):
        nominal = inv.circuit.values[i]
        mid, lo, hi = est[i]
        if h >= N_DRIFT and c in HYPOTHESES[h]:
            rows.append({"Part": f"{c} ({FULL_NAME[c]})", "Design value": eng(nominal, UNITS[c]), "Estimated value": "Not a working part",
                         "90 % range": "", "Drift": "", "Judgement": HARD_STATE[h]})
            continue
        rows.append({
            "Part": f"{c} ({FULL_NAME[c]})", "Design value": eng(nominal, UNITS[c]),
            "Estimated value": eng(nominal * mid, UNITS[c]),
            "90 % range": f"{eng(nominal * lo, UNITS[c])} to {eng(nominal * hi, UNITS[c])}",
            "Drift": percent(mid), "Judgement": "Faulty" if FAULTY[h, i] else "Within tolerance"})
    return rows


def summary_sentence(inv: Investigation) -> str:
    v = inv.verdict()
    best = int(inv.posterior.probabilities.argmax())
    if v.status != "confirmed":
        return v.detail
    if best == 0:
        return "All three parts are within tolerance. " + v.detail
    if best >= N_DRIFT:
        return HARD_TEXT[best] + " " + v.detail
    est = inv.posterior.component_estimate(best)[:, 0]
    parts = [f"the {FULL_NAME[c]} has drifted {percent(est[i])}" for i, c in enumerate(COMPONENTS) if FAULTY[best, i]]
    text = " and ".join([", ".join(parts[:-1]), parts[-1]] if len(parts) > 1 else parts)
    return text[0].upper() + text[1:] + ". " + v.detail


def _table(rows: list[dict]) -> str:
    head = "".join(f"<th>{escape(k)}</th>" for k in rows[0])
    body = "".join("<tr>" + "".join(f"<td>{escape(str(x))}</td>" for x in r.values()) + "</tr>" for r in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def report_rows(inv: Investigation) -> dict:
    """All report content as plain data. Shared by the app and the HTML file."""
    p = inv.posterior.probabilities
    best = int(p.argmax())
    ent = [float(-(q[q > 0] * np.log2(q[q > 0])).sum()) for q in inv.posterior.history]
    tests = [{
        "No.": i + 1, "Test": e["measurement"].test.label,
        "Reading": format_reading(e["measurement"].test.kind, e["measurement"].value),
        "Chosen by": "Planner" if e["chosen_by"] == "planner" else "User" if e["chosen_by"] == "user" else "Opening check",
        "Uncertainty after": f"{ent[i + 1]:.2f} bits",
        "Leading explanation after": f"{HYPOTHESIS_NAMES[int(e['after'].argmax())]} ({format_prob(e['after'].max())})",
        "Cost": f"{e['cost']:g}"} for i, e in enumerate(inv.log)]
    others = [{"Explanation": HYPOTHESIS_NAMES[h], "Probability": format_prob(p[h]), "Strongest evidence against": why_rejected(inv, h)}
              for h in np.argsort(-p) if h != best]
    return {"best": best, "tests": tests, "others": others, "evidence": evidence_for(inv, best),
            "parts": component_rows(inv, best)}


def limitations(inv: Investigation) -> list[str]:
    m = inv.model
    return [
        f"A drift fault means a change of more than {3 * m.tolerance:.0%}, up to a factor of {m.max_factor:g} either way. Any combination of drifts "
        "is covered, but only one open or short circuit at a time. Wiring errors and parasitic effects are not modelled.",
        "Drifts between the tolerance limit and the fault threshold match no hypothesis exactly and may be "
        "reported as either healthy or faulty.",
        "Probabilities assume the configured noise level and tolerance are right.",
        "Readings were " + ("simulated from a hidden unit, not measured on hardware." if inv.scenario else "typed in by the user."),
    ]


def report_html(inv: Investigation, when: str = "") -> str:
    v, r, c = inv.verdict(), report_rows(inv), inv.circuit
    name = HYPOTHESIS_NAMES[r["best"]]
    li = "".join(f"<li>{escape(x)}</li>" for x in limitations(inv))
    unit = f"Simulated unit, seed {inv.scenario.seed}" if inv.scenario else "Real readings entered by the user"
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>CircuitClinic AI diagnostic report</title>
<style>body{{font:15px/1.5 "IBM Plex Sans",Segoe UI,Arial,sans-serif;color:#16212b;max-width:900px;margin:32px auto;padding:0 20px}}
h1{{font-size:24px;margin:0}}h2{{font-size:17px;margin:28px 0 8px}}.meta{{color:#55626e}}
table{{border-collapse:collapse;width:100%;font-size:13.5px}}th,td{{text-align:left;padding:6px 8px;border-bottom:1px solid #d5dbe1;vertical-align:top}}
th{{color:#55626e;font-weight:600}}.v{{border:1px solid #d5dbe1;background:#f3f5f7;padding:14px 18px;margin:20px 0}}
.v b{{font-size:19px;display:block}}@media print{{body{{margin:0}}}}</style></head><body>
<h1>Diagnostic report</h1><p class="meta">CircuitClinic AI · {escape(unit)}{" · " + escape(when) if when else ""}</p>
<div class="v"><b>{escape(v.headline)}</b>{escape(summary_sentence(inv))}</div>
<h2>Circuit</h2><p>Series RLC low-pass, output across C. Design values: R = {eng(c.R, "Ω")}, L = {eng(c.L, "H")}, C = {eng(c.C, "F")}.
Resonance {format_freq(c.f0)}, Q = {c.Q:.2f}. Tolerance ±{inv.model.tolerance:.0%}.</p>
<h2>Part values if “{escape(name)}” is true</h2>{_table(r["parts"])}
<h2>Tests performed ({len(inv.log)}, total cost {inv.total_cost:g})</h2>{_table(r["tests"])}
<h2>Evidence for and against “{escape(name)}”</h2>{_table(r["evidence"])}
<h2>Other explanations considered</h2>{_table(r["others"])}
<h2>Limits of this result</h2><ul>{li}</ul></body></html>"""


