"""The main demo: diagnose, prove, repair and verify a medical power supply."""
import datetime

import numpy as np
import streamlit as st

from circuitclinic import plots, ui
from circuitclinic.jobcard import job_card
from circuitclinic.explain import ACTION, eng
from circuitclinic.measurement import KIND_LABEL, KINDS, Measurement, Test, format_freq, format_prob, format_reading
from circuitclinic.supply import (HYPOTHESES, ACTION_FOR, DESIGN, DESIGN_LIMITS, NAMES, SERIES_OPEN, SupplyFilter, check_design, describe_truth, part_rows, recommended_repair, repair_options,
                                  start_verification, supply_case)

S = st.session_state


def open_case(inv):
    S.psu, S.psu_truth = inv, False
    if inv.scenario is not None:
        inv.record(inv.simulate(inv.first_test), "opening")


def take(test):
    S.psu.record(S.psu.simulate(test), "planner")


def solve():
    inv = S.psu
    while inv.verdict().status == "open":
        inv.record(inv.simulate(inv.ranking[0].test), "planner")


def undo():
    """Remove the last typed reading by replaying the others."""
    old, S.psu_truth = S.psu, False
    new = supply_case(None, circuit=old.circuit) if old.original is None else start_verification(old.original, old.replaced)
    for e in old.log[:-1]:
        new.record(e["measurement"], "user")
    S.psu = new


def shown(inv, kind, value):
    """An expected reading, in the same units that the form asks for."""
    if inv.scenario is not None or kind == "phase":
        return format_reading(kind, value)
    x = 10 ** (value / 20)
    return f"{x:.3g} (output ÷ input)" if kind == "gain" else f"{1e3 * x:.3g} mA per volt"


# What each part does and how it fails, for readers who are not electronics engineers.
PLAIN = {"joint": "a solder joint or winding is resisting the current, like a partly blocked pipe", "choke": "the coil that blocks ripple has lost part of its strength",
         "capacitor": "the capacitor that smooths the output has worn out, like an old battery that holds less charge"}


def simply(h):
    if h == 0:
        return "every part is working as it should."
    if h == SERIES_OPEN:
        return "the path through the joint and the choke is broken, so almost nothing reaches the output."
    if h > SERIES_OPEN:
        return ("the capacitor is no longer connected, so nothing smooths the output.", "the coil has shorted, so it no longer blocks ripple.",
                "the capacitor has shorted and is pulling the output down.")[h - SERIES_OPEN - 1]
    return ", and ".join(PLAIN[q] for q in HYPOTHESES[h]) + "."


@st.dialog("Use your own circuit")
def own_circuit():
    st.markdown("Type the **design** values of your filter, from its diagram or parts list.")
    d = S.get("own", DESIGN)
    fields = (("Rs", "Choke winding + joints (Ω)", 1), ("L", "Choke (µH)", 1e6), ("C", "Capacitor (µF)", 1e6), ("ESR", "Capacitor internal resistance, ESR (Ω)", 1), ("Rload", "Load (Ω)", 1))
    vals = {}
    for k, label, scale in fields:
        lo, hi = DESIGN_LIMITS[k]
        vals[k] = st.number_input(label, float(f"{lo * scale:.6g}"), float(f"{hi * scale:.6g}"), float(f"{getattr(d, k) * scale:.6g}"), format="%g", key=f"own_{k}") / scale
    circuit = SupplyFilter(**vals)
    problem = check_design(circuit)
    if problem:
        st.warning(problem, icon=":material/warning:")
    else:
        st.markdown(f"Natural frequency: **{format_freq(circuit.f0)}**. Tests will run from {format_freq(circuit.f0 / 16)} to {format_freq(circuit.f0 * 8)}.")
    a, b = st.columns(2)
    if a.button("Hide a fault in it", type="primary", disabled=bool(problem), width="stretch"):
        S.own = circuit
        open_case(supply_case(int(np.random.default_rng().integers(1, 100_000)), None, circuit=circuit))
        st.rerun()
    if b.button("Type in readings", disabled=bool(problem), width="stretch"):
        S.own = circuit
        open_case(supply_case(None, circuit=circuit))
        st.rerun()
    st.caption("Use a low-voltage signal generator on a circuit that is unplugged and discharged. Never connect to mains power or medical equipment in use.")


def start_buttons(first: bool):
    a, b, c, e = st.columns(4)
    a.button("Teaching case", type="primary" if first else "secondary", icon=":material/school:", width="stretch", on_click=lambda: open_case(supply_case()))
    b.button("New hidden fault", icon=":material/casino:", width="stretch",
             on_click=lambda: open_case(supply_case(int(np.random.default_rng().integers(1, 100_000)), None)))
    c.button("My own readings", icon=":material/edit:", width="stretch", on_click=lambda: open_case(supply_case(None)))
    if e.button("My own circuit", icon=":material/tune:", width="stretch"):
        own_circuit()


def enter_reading(inv, test):
    """Form for a reading taken on a real bench."""
    n = len(inv.log)
    kind = st.selectbox("Quantity", KINDS, KINDS.index(test.kind), format_func=KIND_LABEL.get, key=f"pk{n}")
    freq = st.number_input("Frequency (Hz)", 1.0, 1e6, float(f"{test.freq:.4g}"), format="%g", key=f"pf{n}")
    if kind == "phase":
        value = st.number_input("Phase of output against input (degrees)", -200.0, 20.0, None, key=f"pv{n}")
    else:
        x = st.number_input("Output voltage ÷ input voltage" if kind == "gain" else "Input current in mA, per volt of input", 0.0, 1e6, None, format="%g", key=f"pv{n}{kind}")
        floor = inv.instruments.floor if kind == "gain" else inv.instruments.floor / inv.circuit.z0
        value = None if x is None else 20 * np.log10(max(x / (1 if kind == "gain" else 1e3), floor))
    st.button("Add this reading", type="primary", disabled=value is None, on_click=lambda: inv.record(Measurement(Test(kind, freq), float(value)), "user"))


def next_test_card(inv, p):
    top = inv.ranking[0] if inv.log else None
    test = top.test if top else inv.first_test
    st.caption("NEXT TEST" if top else "FIRST TEST")
    st.markdown(f"## {ACTION[test.kind]} at {format_freq(test.freq)}")
    if top:
        h1, h2 = np.argsort(-p)[:2]
        r1, r2 = (inv.posterior.predict_reading(int(h), test)[0] for h in (h1, h2))
        st.markdown(f"It tells the two leading causes apart:  \n**{NAMES[h1]}** would read about **{shown(inv, test.kind, r1)}**.  \n"
                    f"**{NAMES[h2]}** would read about **{shown(inv, test.kind, r2)}**.")
    elif inv.scenario is None:
        healthy = inv.posterior.predict_reading(0, test)[0]
        st.markdown(f"A healthy supply reads about **{shown(inv, test.kind, healthy)}** here.")
    if inv.scenario is None:
        enter_reading(inv, test)
    else:
        q, w = st.columns(2)
        q.button("Take this reading", type="primary", icon=":material/bolt:", on_click=take, args=(test,), width="stretch")
        w.button("Let the AI finish", icon=":material/fast_forward:", on_click=solve, width="stretch")
    if top:
        st.caption(f"Best of {len(inv.ranking)} possible tests: removes about {min(1, top.eig / max(inv.posterior.entropy_bits, 1e-9)):.0%} of the remaining doubt.")


def repair_card(inv, p):
    parts, chance = recommended_repair(inv.posterior)
    st.caption("REPAIR PLAN")
    if int(p.argmax()) == 0:
        st.markdown("## No repair needed")
        st.markdown("Every part tests within tolerance.")
        return
    st.markdown("## " + " + ".join(q.capitalize() for q in parts))
    if p[SERIES_OPEN] > 0.5:
        st.markdown("**First,** check the joints and the choke winding for continuity. These readings cannot tell which one is broken.")
    st.markdown("  \n".join(f"{ACTION_FOR[q]}." for q in parts))
    st.markdown(f"Chance that this fixes the unit: **{format_prob(chance)}**")
    pick = st.multiselect("Parts to renew", ["joint", "choke", "capacitor"], list(parts), key=f"psu_fix{len(inv.log)}", help="Try leaving one out. The check should catch it.")
    st.button("Do this repair and check it", type="primary", icon=":material/build:", disabled=not pick, on_click=lambda: open_case(start_verification(inv, pick)))


st.title("Find the fault in a medical power supply")
if "psu" not in S:
    left, right = st.columns([1, 1], gap="large", vertical_alignment="center")
    left.markdown("This filter smooths the power supply’s output. One or more parts have failed, but **several faults look the same**. "
                  "The AI chooses each measurement until one cause is proven.")
    left.markdown("Start with the teaching case. Watch the first guess turn out to be wrong.")
    right.image(plots.supply_schematic(DESIGN), width="stretch")
    left.markdown("Have your own filter? Press **My own circuit** and type in its values.")
    start_buttons(True)
    st.caption("Simulated example with invented values. Not taken from any real medical device.")
    st.stop()

inv = S.psu
v, p = inv.verdict(), inv.posterior.probabilities
best, checking = int(p.argmax()), inv.original is not None
sure = v.status == "confirmed"
st.html(ui.steps(3, sure and best == 0) if checking else ui.steps(2 if sure else 1 if len(inv.log) > 1 else 0))
if inv.circuit != DESIGN:
    c = inv.circuit
    st.markdown(f"Your circuit: **{eng(c.L, 'H')}** choke, **{eng(c.C, 'F')}** capacitor, {eng(c.Rs, 'Ω')} series resistance, {eng(c.ESR, 'Ω')} ESR, {eng(c.Rload, 'Ω')} load.")
if checking:
    st.markdown(f"Renewed: **{', '.join(inv.replaced)}**. Only fresh readings count now.")
box, icon = {"open": (st.info, "search"), "confirmed": (st.success, "check_circle"), "ambiguous": (st.warning, "help"), "budget": (st.warning, "help"),
             "misfit": (st.error, "error")}[v.status]
if v.headline.startswith("Repair incomplete"):
    box, icon = st.warning, "build"
if v.status == "open":
    box(f"**Best guess: {NAMES[best]} ({format_prob(p[best])}). Not proven yet.**", icon=":material/search:")
else:
    box(f"**{'Proven: ' if sure and not checking else ''}{v.headline}**  \n{v.detail}", icon=f":material/{icon}:")
if sure:
    st.markdown(f"**In simple words:** {simply(best)}")

left, right = st.columns(2, gap="medium")
with left.container(border=True, height="stretch"):
    if v.status == "open" or (inv.scenario is None and v.status in ("budget", "misfit") and inv.ranking):
        next_test_card(inv, p)
    elif not checking and v.status != "misfit":
        repair_card(inv, p)
    else:
        st.caption("RESULT")
        if checking and sure and best == 0:
            st.markdown("## The repair worked")
            st.markdown("Fresh readings show every part within tolerance. A qualified technician must still approve the unit and do the required safety tests.")
        else:
            st.markdown("## Look again")
            st.markdown("The unit is not healthy yet, or the readings do not fit any known cause.")
        if checking:
            st.button("Back to the original case", icon=":material/arrow_back:", on_click=lambda: S.update(psu=inv.original))
with right.container(border=True, height="stretch"):
    st.caption("MOST LIKELY CAUSES")
    st.html(ui.bars(p, NAMES, sure))
if inv.log:
    st.html(ui.trail(inv.log, NAMES))
    if inv.scenario is None:
        st.button("Undo the last reading", icon=":material/undo:", on_click=undo)

if inv.scenario is not None and v.status != "open":
    if S.get("psu_truth"):
        ok = best == inv.scenario.h_index
        (st.success if ok else st.warning)(f"**Hidden truth: {inv.scenario.truth_name}** ({describe_truth(inv.scenario, inv.circuit)}). The AI was {'right' if ok else 'wrong'}.")
    else:
        st.button("Reveal the hidden truth", icon=":material/visibility:", on_click=lambda: S.update(psu_truth=True))
if v.status != "open" and inv.log:
    st.download_button("Download the repair job card", job_card(inv, datetime.date.today().strftime("%d %b %Y")), "repair_job_card.html", "text/html", icon=":material/description:")
if inv.log:
    with st.expander("See the evidence: response graph"):
        kind = st.segmented_control("Show", KINDS, default="gain", format_func=lambda k: KIND_LABEL[k].split(" (")[0], label_visibility="collapsed", key="psu_k") or "gain"
        st.plotly_chart(plots.response(inv, kind), width="stretch", key="psu_r", config={"displayModeBar": False})
if sure:
    with st.expander("See the estimated condition of every part"):
        st.table(part_rows(inv, best))
if inv.log and not checking and best != 0:
    with st.expander("Compare every possible repair"):
        st.table([{"Renew": ", ".join(o), "Chance it fixes the unit": format_prob(x)} for o, x in repair_options(inv.posterior)])
st.markdown("**Start again**")
start_buttons(False)
st.caption("Simulated example with invented values. This software never certifies equipment as safe."
           + (" Field mode is on: typed readings get extra allowance for differences between a real circuit and the equations." if inv.scenario is None else ""))
