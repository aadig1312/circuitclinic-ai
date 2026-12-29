import streamlit as st

from circuitclinic import plots
from circuitclinic.circuit import RLCCircuit
from circuitclinic.faults import FaultModel
from circuitclinic.measurement import KIND_LABEL, KINDS
from circuitclinic.observability import twin_share

CKT = RLCCircuit()
st.title("Circuit lab")
st.markdown("Break the circuit yourself and see what changes. R = 100 Ω, L = 10 mH, C = 100 nF by design.")
PRESETS = {"One faulty capacitor": (0, 0, 60), "Weak inductor": (0, -45, 0), "Two faults: R and L": (40, -35, 0),
           "Its look-alike: R and C": (115, 0, -35)}


def load(name):
    st.session_state.r, st.session_state.l, st.session_state.c = PRESETS[name]


for col, name in zip(st.columns(4), PRESETS):
    col.button(name, on_click=load, args=(name,), width="stretch")
a, b, c = st.columns(3)
r = a.slider("Resistor drift (%)", -60, 150, 40, key="r")
l = b.slider("Inductor drift (%)", -60, 150, -35, key="l")
cc = c.slider("Capacitor drift (%)", -60, 150, 0, key="c")
kind = st.segmented_control("Show", KINDS, default="gain", format_func=KIND_LABEL.get, key="lab_kind") or "gain"
mult = (1 + r / 100, 1 + l / 100, 1 + cc / 100)
st.plotly_chart(plots.compare_circuits(CKT, [("Healthy design", (1, 1, 1), "#7b8794", "dash"), ("Your faulty circuit", mult, "#257de0", "solid")], kind),
                width="stretch", key="lab", config={"displayModeBar": False})

st.header("Why one kind of test is not enough", divider="gray")
st.markdown(
    "These two units have **different** broken parts. Their output voltage is the same at every frequency, so no number of voltage "
    "or phase readings can tell them apart. Their input current differs. This is why the planner weighs the *kind* of test as well as the frequency.")
pair = [("R +40 %, L −35 %", (1.4, 0.65, 1.0), "#257de0", "solid"), ("R +115 %, C −35 %", (1.4 / 0.65, 1.0, 0.65), "#f47230", "dash")]
x, y = st.columns(2)
for col, k, t in ((x, "gain", "Output voltage: identical"), (y, "current", "Input current: clearly different")):
    col.markdown(f"**{t}**")
    col.plotly_chart(plots.compare_circuits(CKT, pair, k), width="stretch", key=f"pair{k}", config={"displayModeBar": False})


@st.cache_data
def twins():
    return twin_share(FaultModel())


st.header("Observability map: which faults hide behind each other", divider="gray")
st.markdown(
    "Each cell shows how many units with the condition on the left have an **exact twin** with the condition below: a different fault that gives the "
    "same output voltage and phase at every frequency. No number of voltage or phase readings can separate twins.")
st.plotly_chart(plots.twin_heatmap(twins()), width="stretch", key="twins", config={"displayModeBar": False})
st.markdown("**With input-current tests, every cell becomes 0 %.** Current readings at three different frequencies are enough to fix R, L and C, "
            "apart from measurement noise.")
st.caption("Calculated from 400 random units per row, with 5 % tolerance and no noise.")
