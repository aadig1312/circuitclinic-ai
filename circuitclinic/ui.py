"""Small HTML pieces shared by the pages (styles are in app.py)."""
from html import escape

import numpy as np

from .measurement import format_prob, format_reading


def steps(now: int, done: bool = False) -> str:
    """Progress through the workflow; `now` counts from 0."""
    names = ("Diagnose", "Prove", "Repair", "Verify")
    cls = ["done" if i < now or (done and i == now) else "now" if i == now else "" for i in range(4)]
    return '<div class="cc-steps">' + "".join(f'<div class="{c}">{"✓ " if c == "done" else ""}{n}</div>' for n, c in zip(names, cls)) + "</div>"


def bars(p, labels, sure: bool, top: int = 5) -> str:
    """The most likely causes, best first."""
    out = []
    for k, i in enumerate(np.argsort(-p)[:top]):
        cls = "cc-bar" + (" top" if k == 0 else "") + (" sure" if k == 0 and sure else "")
        out.append(f'<div class="{cls}"><span>{escape(labels[i])}</span><span class="track"><span class="fill" style="display:block;width:{100 * p[i]:.1f}%"></span></span>'
                   f'<span class="v">{escape(format_prob(p[i]))}</span></div>')
    return "".join(out)


def trail(log, labels) -> str:
    """Every reading so far with the best guess after it."""
    out = []
    for n, e in enumerate(log, 1):
        m, best = e["measurement"], int(e["after"].argmax())
        out.append(f'<div>{n}. {escape(m.test.label)}: {escape(format_reading(m.test.kind, m.value))}<b>{escape(labels[best])}</b>{escape(format_prob(e["after"][best]))} likely</div>')
    return '<div class="cc-trail">' + "".join(out) + "</div>"


def stats(items) -> str:
    return '<div class="cc-stats">' + "".join(f'<div class="cc-stat"><div class="n">{escape(n)}</div><div class="t">{escape(t)}</div></div>' for n, t in items) + "</div>"
