import json
from pathlib import Path

import streamlit as st

from circuitclinic import plots

st.title("What can your tools prove?")
st.markdown("Some faults cannot be proven with the wrong instrument, **however many readings you take**. Tick what you have.")
path = Path(__file__).resolve().parents[1] / "results" / "benchmark.json"
r = json.loads(path.read_text()) if path.exists() else {}
if "kits" not in r:
    st.warning("Run `python scripts/run_benchmark.py` to create these results.")
    st.stop()
a, b, c = st.columns(3)
a.checkbox("Voltage (AC meter or oscilloscope)", True, disabled=True, help="Always needed: every case starts with a voltage reading.")
phase = b.checkbox("Phase (two-channel oscilloscope)", False)
current = c.checkbox("Current (AC ammeter, clamp or sense resistor)", False)
key = "+".join(["gain"] + ["phase"] * phase + ["current"] * current)
kit, names = r["kits"][key], r["hypotheses"]
share = kit["correct_by_hypothesis"]
blind = [n for n, s in zip(names, share) if s < 0.5]
x, y, z = st.columns(3)
x.metric("Faults correctly proven", f"{kit['confident_correct']:.0%}", border=True)
y.metric("Left undecided", f"{kit['undecided']:.0%}", border=True)
z.metric("Average tests used", f"{kit['mean_tests']:.1f}", border=True)
if blind:
    st.warning("**Blind spots with these tools:** " + ", ".join(blind) + ". The app will say “cannot tell” for most of these cases instead of guessing.", icon=":material/visibility_off:")
else:
    st.success("**No blind spots:** every condition was proven in most cases with these tools.", icon=":material/check_circle:")
st.plotly_chart(plots.proof_bars(names, share), width="stretch", key="kit", config={"displayModeBar": False})
best_add, gain = None, 0
for extra in ("phase", "current"):
    if extra not in key:
        k = "+".join(q for q in ("gain", "phase", "current") if q in key.split("+") or q == extra)
        d = r["kits"][k]["confident_correct"] - kit["confident_correct"]
        if d > gain:
            best_add, gain = extra, d
if best_add and gain > 0.02:
    st.markdown(f"**Best next tool to get: {best_add} measurement.** It raises proven cases from {kit['confident_correct']:.0%} to {kit['confident_correct'] + gain:.0%}.")
st.caption(f"Measured on {kit['n']} simulated units, {r['units_per_hypothesis']} per condition, with up to {r['budget']} readings each. For the hospital power-supply filter with normal noise.")
with st.expander("Why are some faults impossible to prove with voltage alone?"):
    st.markdown("The output voltage depends only on the products L × C and R × C. Different part values can give the same products, and so exactly the same voltage at every "
                "frequency. Current depends on C separately, which breaks the tie. The observability map in the Circuit lab shows every look-alike pair.")
