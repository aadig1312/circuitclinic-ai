from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import streamlit as st

from circuitclinic import plots
from circuitclinic.circuit import RLCCircuit
from circuitclinic.explain import (ACTION, component_rows, eng, evidence_for, limitations, describe_truth,
                                   report_rows, summary_sentence, why_this_test)
from circuitclinic.faults import HYPOTHESIS_NAMES, SERIES_OPEN, FaultModel, generate_scenario
from circuitclinic.equipment import PROFILE, equipment_investigation, symptom
from circuitclinic.investigation import Investigation
from circuitclinic.lookahead import plan
from circuitclinic.measurement import KIND_LABEL, KINDS, Instruments, Measurement, Test, format_freq, format_prob, format_reading
from circuitclinic.observability import pair_table
from circuitclinic.service import APPROVE, CHECKS, RETURN, approve, case_key, service_report_html
from circuitclinic.repair import after_repair, recommended_repair, repair_options, start_verification

S = st.session_state
MODES = {"demo": "Hospital equipment demo", "random": "New hidden fault", "manual": "My own readings"}


def begin(inv):
    S.inv, S.revealed = inv, False
    if inv.original is None:
        S.check, S.approval = None, None
    if inv.scenario is not None:
        inv.record(inv.simulate(inv.first_test), "opening")


def take(test, who):
    S.inv.record(S.inv.simulate(test), who)


def once(inv, name, make):
    """Compute something once per measurement and keep it with the case."""
    store = inv.__dict__.setdefault("_store", {})
    key = (name, len(inv.log))
    if key not in store:
        store[key] = make()
    return store[key]


def now_text():
    zone = st.context.timezone or "UTC"
    return datetime.now(ZoneInfo(zone)).strftime("%d %B %Y, %H:%M") + f" ({zone})"


def service_section(shown):
    """Technician approval. The software never approves anything by itself."""
    base = shown.original or shown
    check = S.get("check") if S.get("check") is not None and S.check.original is base else None
    st.markdown("#### Technician's decision")
    if check is None:
        st.markdown("No repair has been checked yet. Plan and check a repair in the **Repair** tab before it can be accepted.")
    else:
        st.markdown(f"Parts replaced: **{', '.join(check.replaced)}**. Repair check: **{check.verdict().headline}**.")
    demo = base.circuit == PROFILE.circuit and base.scenario is not None
    with st.form("approve", border=True):
        a, b = st.columns(2)
        equipment = a.text_input("Equipment", PROFILE.name if demo else "", max_chars=120)
        asset = b.text_input("Asset number", PROFILE.asset_id if demo else "", max_chars=60)
        name = a.text_input("Technician's name", max_chars=80)
        decision = b.selectbox("Decision", [APPROVE, RETURN], index=None, placeholder="Choose")
        checks = [st.checkbox(c, key=f"chk{i}") for i, c in enumerate(CHECKS)]
        notes = st.text_area("Notes", max_chars=1000, height=80)
        if st.form_submit_button("Sign the report", type="primary"):
            try:
                S.approval = approve(base, check, name, decision, checks, notes, now_text())
            except ValueError as err:
                S.approval = None
                st.error(str(err))
        S.equipment = {"Equipment": equipment, "Asset number": asset, "Subsystem": PROFILE.subsystem if demo else "Series RLC filter",
                       "Reported symptom": symptom(base), "Data": "Simulated training unit" if base.scenario else "Readings entered by the user"}
    ap = S.get("approval")
    signed = ap is not None and ap.case_key == case_key(base, check)
    if signed:
        st.success(f"**{ap.decision}**, signed by {ap.technician}, {ap.when}.", icon=":material/verified_user:")
    else:
        st.markdown("The report is a **draft** until a technician signs it.")
    st.download_button("Download signed report" if signed else "Download draft report", service_report_html(base, check, ap if signed else None, S.equipment, now_text()),
                       "CircuitClinic_service_report.html", "text/html", icon=":material/download:")
    st.caption("This report never certifies that equipment is safe to use on patients.")


auto = S.pop("autostart", None)
if auto:
    S.mode = auto
    begin(equipment_investigation(None if auto == "demo" else generate_scenario(int(np.random.default_rng().integers(1, 100_000)))))

# ---------------------------------------------------------------- setup
with st.sidebar:
    st.header("Set up a case")
    mode = st.radio("Where do the readings come from?", list(MODES), format_func=MODES.get, key="mode")
    if mode == "demo":
        st.caption("A fixed, simulated case that gives the same result every time.")
        if st.button("Start demo case", type="primary", width="stretch"):
            begin(equipment_investigation())
    else:
        with st.form("setup", border=False):
            st.markdown("**Circuit design values**")
            R = st.number_input("R (Ω)", 0.1, 1e6, PROFILE.circuit.R, format="%g")
            L = st.number_input("L (mH)", 1e-3, 1e5, PROFILE.circuit.L * 1e3, format="%g")
            C = st.number_input("C (nF)", 1e-2, 1e7, PROFILE.circuit.C * 1e9, format="%g")
            tol = st.selectbox("Part tolerance", [1, 2, 5, 10], 2, format_func=lambda t: f"±{t} %")
            noise = st.select_slider("Measurement noise", [0.5, 1.0, 2.0, 4.0], 1.0, format_func=lambda v: {0.5: "Low", 1: "Normal", 2: "High", 4: "Very high"}[v])
            budget = st.slider("Most tests allowed", 3, 12, 8)
            kit = st.multiselect("Tools you have, besides a voltmeter", ["phase", "current"], ["phase", "current"], format_func=lambda k: KIND_LABEL[k])
            with st.expander("Test costs (relative effort)"):
                cost = {k: st.number_input(KIND_LABEL[k], 0.1, 100.0, Instruments().cost[k], 0.5) for k in KINDS}
            seed = None
            if mode == "random":
                seed = st.number_input("Case number (same number, same fault)", 0, 10**6, 7)
            if st.form_submit_button("Start investigation", type="primary", width="stretch"):
                model = FaultModel(tolerance=tol / 100)
                begin(Investigation(RLCCircuit(R, L * 1e-3, C * 1e-9), model, Instruments(cost=cost, noise_scale=noise),
                                    None if seed is None else generate_scenario(int(seed), model), max_tests=budget,
                                    kinds=("gain", *[k for k in ("phase", "current") if k in kit])))

if "inv" not in S:
    st.title("Investigate")
    st.info("Choose a case in the panel on the left and press start, or begin with the hospital equipment demo.",
            icon=":material/arrow_back:")
    if st.button("Run the demo case", type="primary"):
        S.autostart = "demo"
        st.rerun()
    st.stop()

inv: Investigation = S.inv
v, post, c = inv.verdict(), inv.posterior, inv.circuit
p = post.probabilities

# ---------------------------------------------------------------- verdict
st.title("Investigate" if inv.original is None else "Check the repair")
if inv.original is not None:
    st.markdown(f"New part(s) fitted: **{', '.join(inv.replaced)}**. This check uses fresh readings only, and it can still find a remaining fault.")
    if st.button("Back to the original case", icon=":material/arrow_back:"):
        S.inv, S.revealed = inv.original, False
        st.rerun()
st.caption(f"Series RLC low-pass, output across C. R = {eng(c.R, 'Ω')}, L = {eng(c.L, 'H')}, C = {eng(c.C, 'F')}, "
           f"resonance {format_freq(c.f0)}, tolerance ±{inv.model.tolerance:.0%}. "
           + ("Repaired unit, simulated." if inv.scenario and inv.original else f"Case {inv.scenario.seed}; the true fault is hidden." if inv.scenario else "Readings typed in by you."))
if inv.circuit == PROFILE.circuit and inv.original is None:
    with st.container(border=True):
        st.markdown(f"**Work order: {PROFILE.name}**, asset {PROFILE.asset_id}. {PROFILE.subsystem}.  \n**Symptom:** {symptom(inv)}")
box = {"open": st.info, "confirmed": st.success, "ambiguous": st.warning, "budget": st.warning, "misfit": st.error}[v.status]
icon = {"open": "search", "confirmed": "check_circle", "ambiguous": "help", "budget": "help", "misfit": "error"}[v.status]
title = f"Confirmed: {v.headline}" if v.status == "confirmed" and inv.original is None else v.headline
if v.headline.startswith("Repair incomplete"):
    box, icon = st.warning, "build"
box(f"**{title}**  \n{summary_sentence(inv) if inv.original is None else v.detail}", icon=f":material/{icon}:")

left, right = st.columns([1, 1], gap="medium")
# ---------------------------------------------------------------- next test
with left.container(border=True, height="stretch"):
    can_go_on = v.status in ("open", "budget", "misfit") and bool(inv.ranking)
    if can_go_on:
        best = inv.ranking[0] if inv.log else None
        test = best.test if best else inv.first_test
        st.caption("RECOMMENDED NEXT TEST" if inv.log else "OPENING CHECK")
        st.markdown(f"### {ACTION[test.kind]} at {format_freq(test.freq)}")
        if best:
            for line in why_this_test(inv, best):
                st.markdown(line)
        else:
            st.markdown("Every case starts at the design resonance, where a healthy circuit has its peak.")
        if inv.scenario is not None:
            st.button("Take this measurement", type="primary", icon=":material/bolt:", on_click=take, args=(test, "planner"))
    else:
        st.caption("NO FURTHER TEST NEEDED" if v.status == "confirmed" else "NO USEFUL TEST LEFT")
        st.markdown(f"### {len(inv.log)} tests, total cost {inv.total_cost:g}")
        for r in component_rows(inv, int(p.argmax())):
            st.markdown(f"**{r['Part']}**: {r['Estimated value']} ({r['Drift']}), {r['Judgement'].lower()}")
        if inv.original is None:
            st.markdown("Next: open the **Repair** tab below to plan and check the fix.")
    with st.expander("Choose a different test" if inv.scenario else "Enter your reading", expanded=inv.scenario is None):
        kinds = list(inv.kinds)
        rec = inv.ranking[0].test if inv.log and inv.ranking else inv.first_test
        n = len(inv.log)
        kind = st.selectbox("Quantity", kinds, kinds.index(rec.kind), format_func=KIND_LABEL.get, key=f"k{n}")
        freq = st.number_input("Frequency (Hz)", 1e-2, 1e9, float(f"{rec.freq:.4g}"), format="%g", key=f"f{n}")
        chosen = Test(kind, freq)
        if inv.scenario is not None:
            st.button("Take my measurement", on_click=take, args=(chosen, "user"))
        else:
            if kind == "gain":
                x = st.number_input("Output voltage ÷ input voltage (0 if nothing comes out)", 0.0, 1e4, None, format="%g", key=f"v{n}")
                value = None if x is None else 20 * np.log10(max(x, inv.instruments.floor))
            elif kind == "phase":
                value = st.number_input("Phase of output against input (degrees, normally 0 to -180)", -200.0, 20.0, None, key=f"v{n}")
            else:
                x = st.number_input("Input current in mA, per volt of input (0 if none)", 0.0, 1e6, None, format="%g", key=f"v{n}")
                value = None if x is None else 20 * np.log10(max(x / 1e3, inv.instruments.floor / inv.circuit.z0))
            who = "planner" if chosen.same_as(rec) else "user"
            st.button("Add this reading", type="primary", disabled=value is None,
                      on_click=lambda: inv.record(Measurement(chosen, float(value)), who))

with right.container(border=True, height="stretch"):
    st.markdown("**How likely is each explanation?**")
    st.plotly_chart(plots.probabilities(p, post.history[-2] if len(inv.log) > 1 else None), width="stretch", key="probs",
                    config={"displayModeBar": False})
    a, b, d = st.columns(3)
    a.metric("Tests used", f"{len(inv.log)} of {inv.max_tests}")
    b.metric("Total cost", f"{inv.total_cost:g}")
    d.metric("Uncertainty left", f"{post.entropy_bits:.2f} bits", help="0 means certain. 3 bits means all eight explanations are equally likely.")

# ---------------------------------------------------------------- charts
with st.container(border=True):
    top = st.columns([5, 4], vertical_alignment="center")
    top[0].markdown("**Circuit response: what a healthy unit does, what was read, and what each explanation predicts**")
    kind = top[1].segmented_control("Show", KINDS, default="gain", format_func=lambda k: KIND_LABEL[k].split(" (")[0],
                                    label_visibility="collapsed", key="resp_kind") or "gain"
    st.plotly_chart(plots.response(inv, kind), width="stretch", key="resp", config={"displayModeBar": False})
if inv.log and inv.ranking and v.status not in ("confirmed", "ambiguous"):
    with st.container(border=True):
        st.markdown("**Value of every possible next test.** Darker means more information for its cost. The orange square is the recommendation.")
        st.plotly_chart(plots.test_map(inv), width="stretch", key="map", config={"displayModeBar": False})

# ---------------------------------------------------------------- details
if inv.log:
    r = report_rows(inv)
    names = ["Evidence", "Telling faults apart", "Plan ahead", "Repair", "Measurement history", "Service report"]
    t1, t4, t5, t6, t2, t3 = st.tabs(names)
    with t4:
        pairs = once(inv, "pairs", lambda: pair_table(post, inv.kinds))
        if not pairs:
            st.markdown("Only one explanation is still likely, so there is nothing left to tell apart.")
        else:
            st.markdown("For every pair of explanations still open: which remaining test separates them best? 100 % means one reading should settle that pair. "
                        "0 % means the test cannot help at all.")
            st.dataframe([{"Explanations": f"{HYPOTHESIS_NAMES[q.a]}  or  {HYPOTHESIS_NAMES[q.b]}",
                           "Best voltage test": f"{q.best_by_kind['gain']:.0%}", "Best phase test": f"{q.best_by_kind['phase']:.0%}" if "phase" in q.best_by_kind else "No tool",
                           "Best current test": f"{q.best_by_kind['current']:.0%}" if "current" in q.best_by_kind else "No tool", "Do this": q.test.label} for q in pairs], hide_index=True, width="stretch")
            st.caption("Hardest pair first. Values are the share of doubt between the two that a single reading is expected to remove.")
    with t5:
        if v.status not in ("open", "budget"):
            st.markdown("No further test is needed, so there is nothing to plan.")
        else:
            best_plan = once(inv, "plan", lambda: plan(post, inv.kinds, inv.ranking, width=1))[0]
            t = best_plan.first.test
            st.markdown(f"**What could happen after the recommended test, {t.label[0].lower() + t.label[1:]}?** "
                        f"Chance that this reading alone settles the case: about {best_plan.p_settled:.0%}.")
            st.dataframe([{"If the reading is": format_reading(t.kind, b.low) if b.low == b.high else f"{format_reading(t.kind, b.low)} to {format_reading(t.kind, b.high)}",
                           "Chance": f"{b.probability:.0%}", "Leading explanation": f"{HYPOTHESIS_NAMES[b.leading]} ({format_prob(b.p_leading)})",
                           "Then": "Stop, case settled" if b.next_test is None else b.next_test.label} for b in best_plan.branches], hide_index=True, width="stretch")
            st.caption("Based on 10 imagined readings, so the chances are rough and tend to be slightly optimistic.")
    with t6:
        if inv.original is not None:
            st.markdown("This page is already checking a repair. Go back to the original case to plan a different one.")
        elif v.status == "misfit":
            st.markdown("The readings do not fit the fault model, so no repair can be recommended.")
        else:
            opts, rec = repair_options(post), recommended_repair(post)
            if post.probabilities[SERIES_OPEN] > 0.5:
                st.warning("**Do this first:** with the power off, check R and L for continuity. The one with no connection is the broken part, so you may need to replace only that one.",
                           icon=":material/power_off:")
            st.markdown(f"**Smallest repair with at least a 95 % chance of working: replace {', '.join(rec.parts)}.**" +
                        ("" if v.status == "confirmed" else " More tests may allow a smaller repair."))
            a, b = st.columns([2, 3], gap="medium")
            a.dataframe([{"Replace": ", ".join(o.parts), "Chance it fixes the unit": format_prob(o.p_fixed)} for o in opts], hide_index=True, width="stretch")
            parts = b.multiselect("What if I replace…", ["R", "L", "C"], list(rec.parts), key=f"parts{len(inv.log)}")
            if parts:
                b.plotly_chart(plots.repair_preview(inv, after_repair(post, parts), "gain"), width="stretch", key="after", config={"displayModeBar": False})
                if b.button("Fit the new parts and check the repair", type="primary", icon=":material/build:"):
                    S.check, S.approval = start_verification(inv, parts), None
                    begin(S.check)
                    st.rerun()
    with t1:
        order = [int(h) for h in np.argsort(-p)]
        h = st.selectbox("Explanation", order, format_func=lambda h: f"{HYPOTHESIS_NAMES[h]} ({format_prob(p[h])})", key=f"ev{len(inv.log)}")
        st.dataframe(evidence_for(inv, h), hide_index=True, width="stretch")
        st.caption("Predictions were made before each reading was taken. “100 : 1” means the reading made this explanation 100 times more "
                   "(or less) likely compared with all the others together.")
    with t2:
        st.dataframe(r["tests"], hide_index=True, width="stretch")
    with t3:
        if v.status == "open":
            st.info("Preliminary: the investigation is still open.", icon=":material/hourglass:")
        st.markdown(f"#### {title}\n{summary_sentence(inv)}")
        st.markdown(f"**Part values if “{HYPOTHESIS_NAMES[r['best']]}” is true**")
        st.dataframe(r["parts"], hide_index=True, width="stretch")
        st.markdown("**Other explanations considered**")
        st.table(r["others"])
        st.markdown("**Limits of this result**\n" + "\n".join(f"- {x}" for x in limitations(inv)))
        service_section(inv)

    if inv.scenario is not None:
        st.divider()
        if not S.get("revealed"):
            if st.button("Reveal the hidden fault", icon=":material/visibility:",
                         help="Ends the exercise by showing what was really wrong."):
                S.revealed = True
                st.rerun()
        else:
            sc = inv.scenario
            hit = int(p.argmax()) == sc.h_index
            (st.success if hit else st.warning)(
                f"**Truth: {sc.truth_name}** ({describe_truth(sc)}).  \nThe leading explanation "
                + ("was correct." if hit else f"was {HYPOTHESIS_NAMES[int(p.argmax())]}, which is not the truth."))
