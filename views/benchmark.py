import json
from pathlib import Path

import streamlit as st

from circuitclinic import plots
from circuitclinic.faults import HYPOTHESIS_NAMES

st.title("Benchmark")
path = Path(__file__).resolve().parents[1] / "results" / "benchmark.json"
if not path.exists():
    st.warning("No results yet. Run `python scripts/run_benchmark.py` to create them.")
    st.stop()
r = json.loads(path.read_text())
m, names = r["main"], r["strategy_names"]
ad = m["adaptive"]
st.markdown(
    f"Each strategy diagnosed the same **{ad['n']} hidden units** ({r['units_per_hypothesis']} for each of the 13 explanations), with the same first reading and the "
    f"same diagnosis engine. Only the choice of the next test differs. Budget: {r['budget']} readings. These are saved outputs of `scripts/run_benchmark.py`, all from simulation.")

st.header("How fast does each strategy find the fault?", divider="gray")
st.plotly_chart(plots.accuracy_by_test(m, names), width="stretch", key="acc", config={"displayModeBar": False})
st.dataframe([{
    "Strategy": names[s],
    "Correctly confirmed": f"{x['confident_correct']:.1%}",
    "95 % interval": f"{x['confident_correct_ci'][0]:.1%} to {x['confident_correct_ci'][1]:.1%}",
    "Confident but wrong": f"{x['confident_wrong']:.1%}",
    "Undecided": f"{x['undecided']:.1%}",
    "Average tests": f"{x['mean_tests']:.2f}",
    "Average cost": f"{x['mean_cost']:.2f}",
    "Compute per step": f"{x['mean_ms_per_step']:.0f} ms"} for s, x in m.items()], hide_index=True, width="stretch")
st.caption("“Confirmed” means one explanation reached 95 % probability. “Average tests” counts readings until then, or the full budget if that never happened.")

st.subheader("Saving compared with adaptive testing")
st.dataframe([{
    "Compared with": names[s],
    "Extra tests it needs": f"{d['tests'][0]:+.2f} ({d['tests'][1]:+.2f} to {d['tests'][2]:+.2f})",
    "Extra cost it needs": f"{d['cost'][0]:+.2f} ({d['cost'][1]:+.2f} to {d['cost'][2]:+.2f})"} for s, d in r["paired"].items() if s != "voltage_only"], hide_index=True, width="stretch")
st.caption("Average difference on the same units, with a 95 % bootstrap interval. The tuned list was optimised on "
           f"{r['tuned_on_units']} separate units using the same information measure, so it is a strong opponent: it lacks only the ability to react.")

st.header("What would that save in time?", divider="gray")
st.markdown("Change these to match your workshop. **The minutes are your assumption**; only the number of tests is measured.")
q1, q2, q3 = st.columns(3)
mins = {"gain": q1.number_input("Minutes per voltage test", 0.5, 120.0, 3.0, 0.5), "phase": q2.number_input("Minutes per phase test", 0.5, 120.0, 5.0, 0.5),
        "current": q3.number_input("Minutes per current test", 0.5, 120.0, 8.0, 0.5)}
spent = {s: sum(m[s]["mean_by_kind"][k] * mins[k] for k in mins) for s in ("adaptive", "optimised", "fixed", "random")}
for col, (s, t) in zip(st.columns(4), spent.items()):
    col.metric(names[s], f"{t:.0f} min", None if s == "adaptive" else f"{t - spent['adaptive']:+.0f} min", delta_color="inverse", border=True)
st.caption("Average measuring time per unit. Repair time is not included.")

st.header("Results by type of fault", divider="gray")
label = {"0": "Healthy", "1": "One drift", "2": "Two drifts", "3": "Three drifts", "hard": "Open or short"}
st.dataframe([{"Strategy": names[s], **{label[k]: f"{v:.1%}" for k, v in x["correct_by_fault_count"].items()}} for s, x in m.items()], hide_index=True, width="stretch")
with st.expander("Results for each explanation"):
    st.dataframe([{"Strategy": names[s], **{h: f"{v:.0%}" for h, v in zip(HYPOTHESIS_NAMES, x["correct_by_hypothesis"])}} for s, x in m.items()], hide_index=True, width="stretch")

st.header("What happens when readings are noisier?", divider="gray")
nz = r["noise"]
mode = st.segmented_control("Engine", ["known", "unknown"], default="known", key="nm",
                            format_func={"known": "Engine is told the real noise", "unknown": "Engine wrongly assumes normal noise"}.get) or "known"
x, y = st.columns(2)
x.markdown("**Correctly confirmed**")
x.plotly_chart(plots.noise_lines(nz["levels"], nz[mode], "confident_correct", names, "Share of units"), width="stretch", key="n1", config={"displayModeBar": False})
y.markdown("**Confident but wrong** (lower is better)")
y.plotly_chart(plots.noise_lines(nz["levels"], nz[mode], "confident_wrong", names, "Share of units"), width="stretch", key="n2", config={"displayModeBar": False})
st.dataframe([{"Strategy": names[s], **{f"{q['level']:g}× noise": f"{q['confident_correct']:.0%} right, {q['confident_wrong']:.0%} wrong, {q['mean_tests']:.1f} tests"
                                         for q in rows}} for s, rows in nz[mode].items()], hide_index=True, width="stretch")
st.caption(f"{nz['units_per_hypothesis'] * 8} units per point.")

g = r["gap"]
st.header("A case the model does not cover", divider="gray")
k = g["counts"]
st.markdown(
    f"{g['n']} units had one part drifted by 7 to 13 %: worse than its 5 % tolerance, but below the 15 % that counts as a fault. No explanation fits exactly. "
    f"The engine named the drifted part in **{k['drifted_part']}** cases, called the unit healthy in **{k['healthy']}**, named another fault in **{k['other_fault']}**, "
    f"stayed undecided in **{k['undecided']}** and flagged a misfit in **{k['flagged_misfit']}**.")
rp = r["repair"]
st.header("Does the repair check work?", divider="gray")
st.markdown(f"- **Good repairs:** {rp['good']['signed_off']} of {rp['good']['n']} fully repaired units were passed, using {rp['good']['mean_tests']:.1f} readings on average.\n"
            f"- **Incomplete repairs:** {rp['partial']['signed_off']} of {rp['partial']['n']} units with a faulty part left in place were wrongly passed.\n"
            f"- **Wrong diagnosis:** the recommended repair missed a faulty part in {rp['missed_part']['n']} of {rp['recommended_total']} units; {rp['missed_part']['signed_off']} of these were wrongly passed.")
st.header("Read these numbers with care", divider="gray")
st.markdown(
    "- The simulated bench and the diagnosis engine share the same circuit equations and fault ranges. Real hardware will be harder.\n"
    "- Only one circuit design was benchmarked: the simulated power-supply filter (4.7 Ω, 470 µH, 4.7 µF).\n"
    "- Open and short circuits are easy to find, so they raise every strategy's average.\n"
    "- Test costs (1 for voltage, 1.5 for phase, 2.5 for current) are our assumptions, not survey data.")
