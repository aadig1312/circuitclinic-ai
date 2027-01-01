"""Guess or prove: one broken unit, two technicians."""
import json
from html import escape
from pathlib import Path

import numpy as np
import streamlit as st

from circuitclinic import plots, ui
from circuitclinic.duel import duel
from circuitclinic.supply import DESIGN, NAMES

S = st.session_state
S.setdefault("duels", [])


def play(n=1, seed=None):
    for _ in range(n):
        S.duels.append(duel(seed or int(np.random.default_rng().integers(1, 1_000_000))))


def reset():
    S.duels = []


def steps(side, proving):
    """The story of one technician, attempt by attempt."""
    out = [f'<div class="cc-step"><span>1</span><div><b>{"Measured until the cause was proven" if proving else "Took one reading"}</b><br>'
           f'{"The AI chose each test" if proving else "Picked the likeliest cause"}</div></div>']
    seen = set()
    for k, (parts, h) in enumerate(zip(side.rounds, side.causes)):
        seen |= set(parts)
        ok = set(side.broken) <= seen
        if proving and k:
            out.append(f'<div class="cc-step"><span>{len(out) + 1}</span><div><b>The repair check found a remaining fault</b></div></div>')
        out.append(f'<div class="cc-step"><span>{len(out) + 1}</span><div>{"Proved" if proving else "Believed"}: <b>{escape(NAMES[h])}</b><br>Renewed: {escape(" + ".join(parts))}</div></div>')
        out.append(f'<div class="cc-step {"ok" if ok else "bad"}"><span>{"✓" if ok else "✗"}</span><div><b>{"Unit works" if ok else "Still broken"}</b></div></div>')
    return "".join(out)


def chips(side):
    out = []
    for q in ("joint", "choke", "capacitor"):
        used, bad = q in side.renewed, q in side.broken
        cls, word = ("ok", "fault repaired") if used and bad else ("warn", "was healthy, renewed for nothing") if used else ("bad", "fault missed") if bad else ("", "healthy, left alone")
        out.append(f'<div class="cc-chip {cls}"><b>{q.capitalize()}</b><br>{word}</div>')
    return '<div class="cc-chips">' + "".join(out) + "</div>"


st.title("Guess or prove?")
st.markdown("Two technicians get the **same broken power supply**. One takes a reading and replaces the likeliest part. The other lets CircuitClinic **prove** the cause first.")
if not S.duels:
    a, b = st.columns(2, gap="large", vertical_alignment="center")
    a.markdown("**The three parts that can fail**\n- **Joint:** the solder connection that carries the current.\n- **Choke:** a coil that blocks ripple.\n"
               "- **Capacitor:** a small store of charge that smooths the output. It wears out with age.")
    a.button("Break a power supply", type="primary", icon=":material/bolt:", on_click=play, kwargs={"seed": 4}, width="stretch")
    b.image(plots.supply_schematic(DESIGN), width="stretch")
else:
    unit, g, p = S.duels[-1]
    a, b, c = st.columns(3)
    a.button("Break another one", type="primary", icon=":material/bolt:", on_click=play, width="stretch")
    b.button("Break 10 more", icon=":material/fast_forward:", on_click=play, kwargs={"n": 10}, width="stretch")
    c.button("Start over", icon=":material/restart_alt:", on_click=reset, width="stretch")
    st.markdown(f"**What was really wrong:** {unit.truth_name}")
    for col, name, side in zip(st.columns(2, gap="medium"), ("Guess and replace", "Prove with CircuitClinic"), (g, p)):
        with col.container(border=True, height="stretch"):
            st.markdown(f"### {name}")
            st.html(steps(side, side is p))
            st.html(chips(side))
    st.subheader(f"Score after {len(S.duels)} broken unit{'s' if len(S.duels) > 1 else ''}", divider="gray")
    n = len(S.duels)
    gs, ps = [d[1] for d in S.duels], [d[2] for d in S.duels]
    st.table([{"": "Repaired at the first attempt", "Guess and replace": f"{sum(x.first_time for x in gs)} of {n}", "Prove with CircuitClinic": f"{sum(x.first_time for x in ps)} of {n}"},
              {"": "Healthy parts renewed for nothing", "Guess and replace": str(sum(len(x.wasted) for x in gs)), "Prove with CircuitClinic": str(sum(len(x.wasted) for x in ps))},
              {"": "Readings taken", "Guess and replace": str(sum(x.readings for x in gs)), "Prove with CircuitClinic": str(sum(x.readings for x in ps))}])
path = Path(__file__).resolve().parents[1] / "results" / "round3.json"
if path.exists():
    r = json.loads(path.read_text())
    g, p, n = r["duel"]["guess"], r["duel"]["prove"], r["units"]
    st.subheader(f"Our full test: {n} broken units", divider="gray")
    st.html(ui.stats([(f"{g['fixed_first_time'] / n:.1%} → {p['fixed_first_time'] / n:.1%}", "repaired at the first attempt: guessing, then CircuitClinic"),
                      (f"{g['healthy_parts_renewed']} → {p['healthy_parts_renewed']}", "healthy parts renewed for nothing"),
                      (f"{g['mean_readings']:.0f} → {p['mean_readings']:.1f}", "readings per unit, including the check after the repair. This is the price of proof")]))
with st.expander("Is this a fair comparison?"):
    st.markdown("The guesser is a simple computer rule, not a real person. We made it strong: it knows everything the AI knows after the first reading, it is told that the unit is faulty, "
                "and after every repair it learns for certain whether the unit works. CircuitClinic has to check its repairs with ordinary, noisy readings.\n\n"
                "If the path through the joint and the choke is broken, these readings cannot tell which of the two it is. Both sides then renew both parts, and one counts as wasted.")
st.caption("Simulated units with invented values. A skilled technician would do better than this simple guesser.")
