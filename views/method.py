import streamlit as st

st.title("Method and limits")
st.header("How a diagnosis is made", divider="gray")
st.markdown("""
1. **Thirteen explanations.** Eight cover parts that drifted in value: none, one, two or all three. Five cover total failures: a break in the series path, an open capacitor, or a shorted resistor, inductor or capacitor.
2. **Simulated candidates.** For each explanation the engine keeps 1,000 simulated circuits with different part values that fit that explanation.
3. **Compare with the reading.** Each simulated circuit predicts the reading. Those that agree with the bench gain weight; those that disagree lose it.
4. **Update the probabilities** with Bayes' rule. A two-part fault that needs a lucky coincidence to explain the data scores lower automatically.
5. **Choose the next test.** For each of 87 candidate tests the planner calculates the expected information gain about *which fault it is*, and divides by the cost.
6. **Stop honestly.** The case ends when one explanation reaches 95 %, or when no remaining test would help. In that case the result is reported as ambiguous.
""")
st.header("The equations", divider="gray")
st.latex(r"H(j\omega)=\frac{V_{out}}{V_{in}}=\frac{1}{1-\omega^2LC+j\omega RC}\qquad \frac{I}{V_{in}}=j\omega C\,H(j\omega)")
st.latex(r"P(h\mid y_{1:t})\propto P(h\mid y_{1:t-1})\;p(y_t\mid h,\,y_{1:t-1})")
st.latex(r"\mathrm{EIG}(d)=\mathcal H\!\left[p(y\mid d)\right]-\sum_h P(h)\,\mathcal H\!\left[p(y\mid h,d)\right],\qquad d^*=\arg\max_d \frac{\mathrm{EIG}(d)}{\mathrm{cost}(d)}")
st.markdown("H depends only on the products LC and RC. Multiplying C by k while dividing R and L by k leaves every voltage and phase reading unchanged, "
            "so voltage tests alone cannot identify all compound faults. The Circuit lab page shows this.")
st.header("How it was checked", divider="gray")
st.markdown("""
- The circuit equations agree with a separate nodal-analysis solver, a time-domain simulation and ngspice, including a shorted capacitor.
- The diagnosis probabilities agree with brute-force calculation using 2 million samples per explanation.
- The information-gain figures agree with a direct Monte Carlo calculation.
""")
st.header("What is and is not new", divider="gray")
st.markdown("""
Bayesian diagnosis, entropy-based choice of the next measurement and sequential Monte Carlo are established methods. Entropy-guided diagnosis of multiple faults goes back
to de Kleer and Williams (1987). Our contribution is an implementation: one tool that combines compound analog faults, noisy numeric readings, a choice
between *kinds* of measurement as well as frequencies, and an honest "cannot tell" result, in a form a student can use. We do not claim a new scientific method.
""")
st.header("Known limits", divider="gray")
st.markdown("""
- Two filter circuits. The basic one uses ideal parts. The Medical supply model adds winding and joint resistance, capacitor ESR and a load, but treats ESR as the same at every frequency
  and does not include leakage, choke saturation or probe loading.
- Fault ranges and starting probabilities are our assumptions, not failure statistics.
- Drift faults go beyond three times the tolerance. Only one open or short circuit is considered at a time, and not together with a drift. Readings that fit nothing are flagged.
- A break in the resistor and a break in the inductor look identical from outside. The app says so and asks for a power-off continuity check.
- The planner looks one test ahead. We tested a two-step planner; it was not better, so it is used only for the Plan ahead preview.
- A repair check in simulation assumes that new parts are within tolerance.
- The hospital equipment case is an invented training example. No real medical device has been tested.
- No validation on physical hardware yet. The Real circuit check page is ready for it.
- The app never certifies equipment as safe. A technician must approve every report.
""")
