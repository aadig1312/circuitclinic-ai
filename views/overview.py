import json
from pathlib import Path

import streamlit as st

from circuitclinic import ui

st.html("""<div class="cc-hero"><div class="big">Don’t just guess the fault. Find the test that <b>proves</b> it.</div>
<p>CircuitClinic AI finds faults in electronic circuits, such as the power supplies inside medical equipment. It picks the next measurement, names the cause, plans the repair and checks that it worked.</p></div>""")
a, b, c = st.columns([1.3, 1, 1])
if a.button("Try it on a faulty power supply", type="primary", icon=":material/play_arrow:", width="stretch"):
    st.switch_page("views/power_supply.py")
if b.button("Guess or prove?", icon=":material/compare_arrows:", width="stretch"):
    st.switch_page("views/duel.py")
if c.button("Beat the AI", icon=":material/sports_score:", width="stretch"):
    st.switch_page("views/challenge.py")

path = Path(__file__).resolve().parents[1] / "results" / "supply_benchmark.json"
if path.exists():
    r = json.loads(path.read_text())
    m, first = r["main"], r["part_choices"]["after_first_reading"]
    st.html(ui.stats([
        (f"{m['adaptive']['confident_correct']:.0%}", f"correct on {m['adaptive']['n']} simulated power supplies"),
        (f"{m['adaptive']['mean_tests']:.1f} tests", f"on average, against {m['fixed']['mean_tests']:.1f} for a fixed frequency sweep"),
        (f"{1 - first['exactly_right'] / first['n']:.0%}", "of first guesses would lead to the wrong repair. That is why the AI keeps testing"),
    ]))
st.caption("We diagnose circuits, not patients. Simulated results; not yet tested on real medical equipment, and never a safety certificate. Built by NexForgeAI_26.")
