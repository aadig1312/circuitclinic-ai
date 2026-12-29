"""Plotly figures. Each function draws numbers it is given; nothing is hardcoded."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from .circuit import RLCCircuit, frequency_grid
from .faults import HYPOTHESIS_NAMES
from .measurement import KIND_LABEL, KINDS, Instruments, format_freq, format_prob, format_reading

INK, MUTED, GRID = "#16212b", "#55626e", "#e4e8ec"
# One fixed colour per hypothesis (healthy is grey), used in every chart.
H_COLOR = ("#7b8794", "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2") + ("#3b4652",) * 5  # opens and shorts share one dark tone
S_COLOR = {"adaptive": "#257de0", "optimised": "#f47230", "fixed": "#00b894", "random": "#f2a600", "voltage_only": "#ee7fac"}
S_DASH = {"adaptive": "solid", "optimised": "dash", "fixed": "dot", "random": "dashdot", "voltage_only": "longdash"}
S_MARK = {"adaptive": "circle", "optimised": "square", "fixed": "diamond", "random": "triangle-up", "voltage_only": "x"}
AXIS = {"gain": "Gain (dB)", "phase": "Phase (deg)", "current": "Input current (mA per V)"}


def _layout(fig, height, x="", y="", **kw):
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=8, b=8), paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family="IBM Plex Sans, Segoe UI, Arial, sans-serif", size=13, color=INK),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, title=None), hoverlabel=dict(bgcolor="white"), **kw)
    ax = dict(gridcolor=GRID, zeroline=False, linecolor="#b4bec7", tickfont=dict(color=MUTED), automargin=True)
    fig.update_xaxes(title=x, **ax)
    fig.update_yaxes(title=y, **ax)
    return fig


def _freq_axis(fig, lo, hi):
    ticks = [d * 10.0**e for e in range(-3, 10) for d in (1, 2, 5) if lo <= d * 10.0**e <= hi]
    fig.update_xaxes(type="log", range=[np.log10(lo), np.log10(hi)], tickvals=ticks, ticktext=[format_freq(t) for t in ticks],
                     title="Test frequency")


def _curve(kind, f, theta, circuit):
    y, _ = Instruments().predict(kind, f, np.asarray(theta), circuit)
    return 1e3 * 10 ** (y / 20) if kind == "current" else y


def _shown(kind, value):
    return 1e3 * 10 ** (value / 20) if kind == "current" else value


def response(inv, kind: str, show: int = 3):
    """Healthy band, the leading explanations and the readings. Never the truth."""
    c = inv.circuit
    f = frequency_grid(c, 260, 1 / 18, 9)
    rng = np.random.default_rng(0)
    healthy = np.stack([_curve(kind, f, t, c) for t in inv.model.sample(0, 300, rng)])
    lo, hi = np.percentile(healthy, [1, 99], axis=0)
    fig = go.Figure()
    fig.add_scatter(x=f, y=hi, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=f, y=lo, mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(123,135,148,0.28)",
                    name="Healthy units", hoverinfo="skip")
    p = inv.posterior.probabilities
    if inv.log:
        rank = [h for h in np.argsort(-p) if h != 0 and p[h] >= 0.02][:show]
        for h, dash in zip(rank, ("solid", "dash", "dot")):
            theta = np.log(inv.posterior.component_estimate(h)[:, 0])
            fig.add_scatter(x=f, y=_curve(kind, f, theta, c), mode="lines", name=f"{inv.model.names[h]} ({format_prob(p[h]) if p[h] > 0.995 else format(p[h], '.0%')})",
                            line=dict(color=H_COLOR[h], width=2, dash=dash, simplify=False))
    pts = [e["measurement"] for e in inv.log if e["measurement"].test.kind == kind]
    if pts:
        fig.add_scatter(x=[m.test.freq for m in pts], y=[_shown(kind, m.value) for m in pts], mode="markers", name="Your readings",
                        marker=dict(size=11, color=INK, line=dict(color="white", width=2)),
                        text=[format_reading(kind, m.value) for m in pts], hovertemplate="%{text}<extra>Reading</extra>")
    _layout(fig, 330, y=AXIS[kind])
    _freq_axis(fig, f[0], f[-1])
    if kind == "phase":
        fig.update_yaxes(range=[-185, 5], dtick=45)
    return fig


def probabilities(p, previous=None, labels=HYPOTHESIS_NAMES):
    order = list(range(len(p)))[::-1]
    names = [labels[i] for i in order]
    best = int(np.argmax(p))
    fig = go.Figure(go.Bar(
        x=[p[i] for i in order], y=names, orientation="h", width=0.62, showlegend=False,
        marker=dict(color=[H_COLOR[i] for i in order], cornerradius=3),
        customdata=[format_prob(p[i]) for i in order], hovertemplate="%{y}: %{customdata}<extra></extra>"))
    if previous is not None:
        fig.add_scatter(x=[previous[i] for i in order], y=names, mode="markers", name="Before the last reading",
                        marker=dict(symbol="line-ns-open", size=15, color=INK, line=dict(width=2)),
                        hovertemplate="Before: %{x:.1%}<extra></extra>")
    edge = p if previous is None else np.maximum(p, previous)
    fig.add_scatter(x=[edge[i] + 0.02 for i in order], y=names, mode="text", showlegend=False, hoverinfo="skip", cliponaxis=False,
                    text=[f"<b>{format_prob(p[i])}</b>" if i == best else format_prob(p[i]) for i in order], textposition="middle right")
    _layout(fig, 430)
    fig.update_xaxes(range=[0, 1.42], tickformat=".0%", tickvals=[0, 0.25, 0.5, 0.75, 1], title=None)
    fig.update_yaxes(showgrid=False)
    return fig


def test_map(inv):
    """Information per unit cost for every candidate test."""
    ranked = inv.ranking
    freqs = sorted({r.test.freq for r in ranked})
    z = np.full((3, len(freqs)), np.nan)
    bits = np.full_like(z, np.nan)
    for r in ranked:
        i, j = KINDS.index(r.test.kind), freqs.index(r.test.freq)
        z[i, j], bits[i, j] = r.score, r.eig
    rows = [KIND_LABEL[k] for k in KINDS]
    fig = go.Figure(go.Heatmap(
        x=list(range(len(freqs))), y=rows, z=z, customdata=np.dstack([bits, np.broadcast_to([format_freq(f) for f in freqs], z.shape)]),
        colorscale=[[0, "#f3f7fc"], [0.25, "#b6d5f8"], [0.55, "#519ced"], [0.8, "#1b64be"], [1, "#0e3d7e"]], zmin=0,
        xgap=2, ygap=4, colorbar=dict(title="bits per<br>unit cost", thickness=10, outlinewidth=0),
        hovertemplate="%{y} at %{customdata[1]}<br>%{customdata[0]:.2f} bits, %{z:.2f} per unit cost<extra></extra>"))
    best = ranked[0].test
    fig.add_scatter(x=[freqs.index(best.freq)], y=[KIND_LABEL[best.kind]], mode="markers", showlegend=False, hoverinfo="skip",
                    marker=dict(symbol="square-open", size=20, color="#e0541a", line=dict(width=3)))
    _layout(fig, 210)
    pick = list(range(0, len(freqs), 4))
    fig.update_xaxes(tickvals=pick, ticktext=[format_freq(freqs[i]) for i in pick], showgrid=False, title="Test frequency")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


def compare_circuits(circuit: RLCCircuit, items, kind: str):
    """items: list of (name, multipliers, colour, dash)."""
    f = frequency_grid(circuit, 300, 1 / 12, 10)
    fig = go.Figure()
    for name, mult, color, dash in items:
        fig.add_scatter(x=f, y=_curve(kind, f, np.log(mult), circuit), mode="lines", name=name, line=dict(color=color, width=2.5, dash=dash, simplify=False))
    _layout(fig, 320, y=AXIS[kind], hovermode="x unified")
    _freq_axis(fig, f[0], f[-1])
    fig.update_xaxes(hoverformat=".3s")
    return fig


def accuracy_by_test(main: dict, names: dict):
    fig = go.Figure()
    for s, r in main.items():
        y = r["accuracy_by_test"]
        fig.add_scatter(x=list(range(1, len(y) + 1)), y=y, name=names[s], mode="lines+markers",
                        line=dict(color=S_COLOR[s], width=2.5 if s == "adaptive" else 2, dash=S_DASH[s]), marker=dict(size=8, symbol=S_MARK[s]),
                        hovertemplate="%{y:.1%} after %{x} tests<extra>" + names[s] + "</extra>")
    _layout(fig, 380, x="Number of measurements taken", y="Correct top diagnosis")
    fig.update_yaxes(tickformat=".0%", range=[0, 1.04])
    fig.update_xaxes(dtick=1)
    return fig


def noise_lines(levels, by_strategy: dict, key: str, names: dict, y_title: str):
    fig = go.Figure()
    for s, rows in by_strategy.items():
        fig.add_scatter(x=[f"{lv:g}×" for lv in levels], y=[r[key] for r in rows], name=names[s], mode="lines+markers",
                        line=dict(color=S_COLOR[s], width=2, dash=S_DASH[s]), marker=dict(size=8, symbol=S_MARK[s]),
                        hovertemplate="%{y:.1%}<extra>" + names[s] + "</extra>")
    _layout(fig, 340, x="Real noise, relative to normal", y=y_title)
    fig.update_yaxes(tickformat=".0%", rangemode="tozero")
    return fig


def twin_heatmap(share):
    names = list(HYPOTHESIS_NAMES[:8])
    z = np.array(share) * 1.0
    np.fill_diagonal(z, np.nan)
    text = [["" if i == j else f"{share[i][j]:.0%}" for j in range(8)] for i in range(8)]
    fig = go.Figure(go.Heatmap(
        x=names, y=names, z=z, text=text, texttemplate="%{text}", zmin=0, zmax=1, xgap=2, ygap=2,
        colorscale=[[0, "#f3f7fc"], [0.25, "#b6d5f8"], [0.55, "#519ced"], [0.8, "#1b64be"], [1, "#0e3d7e"]],
        colorbar=dict(tickformat=".0%", thickness=10, outlinewidth=0),
        hovertemplate="%{text} of units with %{y} have a voltage twin with %{x}<extra></extra>"))
    _layout(fig, 400)
    fig.update_xaxes(showgrid=False, title="…could be mistaken for", side="bottom")
    fig.update_yaxes(showgrid=False, autorange="reversed", title="A unit with this condition…")
    return fig


def repair_preview(inv, after, kind: str):
    """Readings and best-fit curve before repair, and the predicted range after it."""
    c = inv.circuit
    f = frequency_grid(c, 220, 1 / 18, 9)
    curves = np.stack([_curve(kind, f, t, c) for t in after[:200]])
    lo, hi = np.percentile(curves, [5, 95], axis=0)
    best = int(inv.posterior.probabilities.argmax())
    now = _curve(kind, f, np.log(inv.posterior.component_estimate(best)[:, 0]), c)
    fig = go.Figure()
    fig.add_scatter(x=f, y=hi, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=f, y=lo, mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(37,125,224,0.35)",
                    name="Predicted after repair (90 % range)", hoverinfo="skip")
    fig.add_scatter(x=f, y=now, mode="lines", name="Now (best estimate)", line=dict(color=INK, width=2, dash="dash", simplify=False))
    fig.add_scatter(x=f, y=_curve(kind, f, np.zeros(3), c), mode="lines", name="Design", line=dict(color="#7b8794", width=1.5, dash="dot", simplify=False))
    _layout(fig, 300, y=AXIS[kind])
    _freq_axis(fig, f[0], f[-1])
    return fig


def proof_bars(names, share):
    order = list(range(len(names)))[::-1]
    fig = go.Figure(go.Bar(
        x=[share[i] for i in order], y=[names[i] for i in order], orientation="h", width=0.62,
        marker=dict(color=["#257de0" if share[i] >= 0.5 else "#e0541a" for i in order], cornerradius=3),
        text=[f"{share[i]:.0%}" + ("" if share[i] >= 0.5 else "  blind spot") for i in order], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: proven in %{x:.0%} of cases<extra></extra>"))
    _layout(fig, 430, x="Share of cases correctly proven")
    fig.update_xaxes(range=[0, 1.2], tickformat=".0%", tickvals=[0, 0.25, 0.5, 0.75, 1])
    fig.update_yaxes(showgrid=False)
    return fig


def validation(circuit, rows, winding, sense):
    from .validation import predicted_gain
    f = np.logspace(np.log10(min(r["freq"] for r in rows) / 1.5), np.log10(max(r["freq"] for r in rows) * 1.5), 300)
    fig = go.Figure()
    fig.add_scatter(x=f, y=20 * np.log10(predicted_gain(f, circuit, winding, sense)), mode="lines", name="Simulation", line=dict(color="#257de0", width=2, simplify=False))
    fig.add_scatter(x=[r["freq"] for r in rows], y=[r["gain_measured"] for r in rows], mode="markers", name="Your readings",
                    marker=dict(size=11, color=INK, line=dict(color="white", width=2)))
    _layout(fig, 340, y="Gain (dB)")
    _freq_axis(fig, f[0], f[-1])
    return fig


def schematic(circuit) -> str:
    """The filter as a simple circuit drawing (SVG)."""
    from .explain import eng
    r, l, c = eng(circuit.R, "Ω"), eng(circuit.L, "H"), eng(circuit.C, "F")
    coil = "".join("a9 9 0 0 1 18 0" for _ in range(4))
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="420" height="210" viewBox="0 0 420 210" role="img" aria-label="Filter circuit: resistor and inductor in series, capacitor across the output">
<g fill="none" stroke="{INK}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
<path d="M30 60H80l5 -10 10 20 10 -20 10 20 10 -20 5 10H170"/><path d="M170 60{coil}H380"/><path d="M310 60V110M290 110H330M290 122H330M310 122V170"/><path d="M30 170H380"/></g>
<g fill="{INK}" stroke="none"><circle cx="30" cy="60" r="4"/><circle cx="30" cy="170" r="4"/><circle cx="380" cy="60" r="4"/><circle cx="380" cy="170" r="4"/><circle cx="310" cy="60" r="3.5"/><circle cx="310" cy="170" r="3.5"/></g>
<g font-family="IBM Plex Sans,Segoe UI,Arial,sans-serif" font-size="14" fill="{INK}" text-anchor="middle"><text x="105" y="36" font-weight="600">R</text><text x="105" y="92" fill="{MUTED}">{r}</text>
<text x="206" y="36" font-weight="600">L</text><text x="206" y="92" fill="{MUTED}">{l}</text><text x="276" y="112" font-weight="600">C</text><text x="268" y="130" fill="{MUTED}">{c}</text>
<text x="30" y="120">Input</text><text x="380" y="120">Output</text></g></svg>"""


def supply_schematic(design) -> str:
    """The realistic power-supply filter: series resistance, choke, capacitor with ESR, load."""
    from .explain import eng
    zig = "l5 -9 10 18 10 -18 10 18 5 -9"
    down = "l-9 4 18 8 -18 8 18 8 -9 4"
    coil = "".join("a9 9 0 0 1 18 0" for _ in range(4))
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="545" height="230" viewBox="0 0 545 230" role="img" aria-label="Power-supply filter: joint and winding resistance, choke, capacitor with internal resistance, and load">
<g fill="none" stroke="{INK}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
<path d="M40 60H85{zig}H165{coil}H490"/><path d="M310 60V92M290 92H330M290 104H330M310 104V136{down}V210"/><path d="M446 60V112{down}V210"/><path d="M40 210H490"/></g>
<rect x="280" y="76" width="126" height="106" rx="8" fill="none" stroke="#e0541a" stroke-width="1.6" stroke-dasharray="5 4"/>
<g fill="{INK}"><circle cx="40" cy="60" r="4"/><circle cx="40" cy="210" r="4"/><circle cx="490" cy="60" r="4"/><circle cx="490" cy="210" r="4"/></g>
<g font-family="IBM Plex Sans,Segoe UI,Arial,sans-serif" font-size="13" fill="{INK}" text-anchor="middle">
<text x="105" y="22" font-weight="600">Joint + winding</text><text x="105" y="40" fill="{MUTED}">{eng(design.Rs, "Ω")}</text><text x="201" y="22" font-weight="600">Choke</text><text x="201" y="40" fill="{MUTED}">{eng(design.L, "H")}</text>
<g text-anchor="start"><text x="336" y="103">{eng(design.C, "F")}</text><text x="326" y="156">ESR {eng(design.ESR, "Ω")}</text><text x="462" y="126" font-weight="600">Load</text><text x="462" y="143" fill="{MUTED}">{eng(design.Rload, "Ω")}</text></g>
<text x="270" y="134" font-weight="600" text-anchor="end">Capacitor</text><text x="40" y="140">Input</text></g></svg>"""
