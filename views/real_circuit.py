import pandas as pd
import streamlit as st

from circuitclinic import plots
from circuitclinic.circuit import RLCCircuit
from circuitclinic.validation import compare, summary

st.title("Real circuit check")
st.markdown("Build one low-voltage circuit on a breadboard, enter your readings, and see how close the simulation is to reality.")
st.info("**No hardware results are included yet.** Nothing on this page is pre-filled with measured data.", icon=":material/info:")
with st.expander("How to do it (about 30 minutes in a college lab)", expanded=True):
    st.markdown("""
**You need:** a 100 Ω resistor, a 10 mH inductor, a 100 nF capacitor, a 10 Ω resistor to sense current, a signal generator and a two-channel oscilloscope.

1. Measure each part with a meter, including the inductor's own resistance. Type the values in below.
2. Connect in series: generator → R → L → C → 10 Ω sense resistor → ground. Use a sine wave of about 1 V.
3. At each frequency, write down three voltages, all **measured to ground**: where the generator meets R (input), where L meets C (output), and at the top of the 10 Ω resistor (sense).
4. Try 1, 2, 3, 4, 5, 6, 8 and 12 kHz.
5. Swap the capacitor for a different value and repeat. That is your real "fault".

Use only a signal generator. **Never connect this to mains power or to medical equipment.**
""")
a, b, c, d, e = st.columns(5)
R = a.number_input("R (Ω)", 0.1, 1e6, 100.0, format="%g")
L = b.number_input("L (mH)", 1e-3, 1e5, 10.0, format="%g")
C = c.number_input("C (nF)", 1e-2, 1e7, 100.0, format="%g")
winding = d.number_input("Inductor's resistance (Ω)", 0.0, 1e4, 0.0, format="%g")
sense = e.number_input("Sense resistor (Ω)", 0.0, 1e4, 10.0, format="%g")
blank = pd.DataFrame({"Frequency (Hz)": [1000.0, 2000, 3000, 4000, 5000, 6000, 8000, 12000], "Input (V)": [None] * 8, "Output (V)": [None] * 8, "Sense (V)": [None] * 8}, dtype="float")
st.markdown("**Your readings.** Use the same kind of value everywhere (all peak-to-peak or all RMS).")
data = st.data_editor(blank, num_rows="dynamic", width="stretch", key="bench")
st.caption("“Output” is the voltage across the capacitor plus the sense resistor. The app includes the sense resistor in its calculation.")
rows = [dict(zip(("freq", "vin", "vout", "vsense"), r)) for r in data.itertuples(index=False)]
circuit = RLCCircuit(R, L * 1e-3, C * 1e-9)
result = compare(circuit, rows, winding, sense)
if not result:
    st.markdown("Results appear here once you enter at least one full row.")
    st.stop()
s = summary(result)
x, y, z = st.columns(3)
x.metric("Rows compared", s["n"], border=True)
y.metric("Average gain difference", f"{s['mean_abs_db']:.2f} dB", border=True)
z.metric("Largest gain difference", f"{s['worst_db']:.2f} dB", border=True)
st.plotly_chart(plots.validation(circuit, result, winding, sense), width="stretch", key="val", config={"displayModeBar": False})
table = pd.DataFrame(result).round(3)
st.dataframe(table, hide_index=True, width="stretch")
st.download_button("Download this comparison", table.to_csv(index=False), "real_circuit_check.csv", "text/csv", icon=":material/download:")
st.markdown("As a guide, 0.5 dB is about a 6 % difference. Bigger differences usually come from the inductor's losses, part tolerance or the way the voltage was read. "
            "This checks one circuit. It does not validate the whole application.")
