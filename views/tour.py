"""A 90-second guided story. Every number is computed live from the fixed demo case."""
import streamlit as st

from circuitclinic import plots
from circuitclinic.equipment import PROFILE, equipment_investigation, symptom
from circuitclinic.explain import ACTION, component_rows, describe_truth
from circuitclinic.faults import FULL_NAME, HYPOTHESES, HYPOTHESIS_NAMES, N_DRIFT
from circuitclinic.measurement import format_freq, format_prob, format_reading
from circuitclinic.repair import fix_probability, recommended_repair, start_verification

S = st.session_state


def words(h):
    """R + C faults -> resistor and capacitor"""
    if h == 0 or h >= N_DRIFT:
        return HYPOTHESIS_NAMES[h]
    names = [FULL_NAME[c] for c in HYPOTHESES[h]]
    return "faulty " + (names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1])


S.setdefault("tour_step", 0)


@st.cache_resource(show_spinner="Preparing the demo…")
def story():
    """The case after each reading, then the repaired unit."""
    stages, n = [], 1
    while True:
        inv = equipment_investigation()
        inv.record(inv.simulate(inv.first_test), "opening")
        for _ in range(n - 1):
            inv.record(inv.simulate(inv.ranking[0].test), "planner")
        inv.verdict()
        stages.append(inv)
        if inv.verdict().status != "open":
            break
        n += 1
    check = start_verification(inv, recommended_repair(inv.posterior).parts)
    test = check.first_test
    while check.verdict().status == "open":
        check.record(check.simulate(test), "planner")
        if check.verdict().status == "open":
            test = check.ranking[0].test
    return stages, check


stages, check = story()
final = stages[-1]
titles = ["The equipment fails", *[f"Reading {i + 1}" for i in range(len(stages))], "Plan the repair", "Check the repair", "A person decides"]
step = min(S.tour_step, len(titles) - 1)
st.caption(f"GUIDED DEMO · STEP {step + 1} OF {len(titles)}")
st.progress((step + 1) / len(titles))
st.title(titles[step])


def bars(inv, key):
    st.plotly_chart(plots.probabilities(inv.posterior.probabilities, inv.posterior.history[-2] if len(inv.log) > 1 else None),
                    width="stretch", key=key, config={"displayModeBar": False})


if step == 0:
    a, b = st.columns([3, 2], gap="large")
    a.markdown(f"**{PROFILE.name}**, asset {PROFILE.asset_id}  \n{PROFILE.location}")
    a.markdown(f"**Suspect part of the unit:** {PROFILE.subsystem}. {PROFILE.role}")
    a.markdown(f"**Symptom:** {symptom(stages[0])}")
    a.markdown("The filter has three parts: a resistor, an inductor and a capacitor. **Which one is broken? Or is it more than one?** "
               "A wrong guess wastes time and good parts.")
    b.image(plots.schematic(PROFILE.circuit), width="stretch")
elif step <= len(stages):
    inv = stages[step - 1]
    e, p = inv.log[-1], inv.posterior.probabilities
    t, best = e["measurement"].test, int(p.argmax())
    a, b = st.columns([1, 1], gap="large")
    with a:
        st.markdown(f"**The AI asked for:** {ACTION[t.kind].lower()} at {format_freq(t.freq)}  \n**Reading:** {format_reading(t.kind, e['measurement'].value)}")
        if inv is final:
            st.success(f"**Proven: {words(best)}** ({format_prob(p[best])})", icon=":material/check_circle:")
            st.markdown(f"The best guess before this reading was **{words(int(e['before'].argmax()))}**, and it was wrong. "
                        "More voltage readings could not have settled it, because these faults give the same voltage. The AI knew that and switched to **current**.")
        else:
            st.info(f"**Best guess: {words(best)}**, but only {p[best]:.0%} sure.", icon=":material/search:")
            st.markdown(f"**{int((p > 0.05).sum())} explanations** are still realistic. A tool that stops here would send the technician to replace the wrong part."
                        if len(inv.log) > 1 else "One reading is not enough. The AI keeps all the possible causes open and chooses the next test.")
            nxt = inv.ranking[0]
            st.markdown(f"**Next:** {ACTION[nxt.test.kind].lower()} at {format_freq(nxt.test.freq)}. It has the best expected information for its cost out of {len(inv.ranking)} tests.")
    with b:
        st.markdown("**How likely is each cause?** R = resistor, L = inductor, C = capacitor")
        bars(inv, f"t{step}")
elif step == len(stages) + 1:
    p = final.posterior.probabilities
    a, b = st.columns([1, 1], gap="large")
    with a:
        for r in component_rows(final, int(p.argmax())):
            st.markdown(f"**{r['Part']}**: designed {r['Design value']}, now {r['Estimated value']} ({r['Drift']}), {r['Judgement'].lower()}")
        st.markdown("**What if we replace…**")
        st.dataframe([{"Parts": n, "Chance it fixes the unit": format_prob(sum(p[h] * fix_probability(h, q) for h in range(len(p))))}
                      for n, q in (("Only the capacitor", ("C",)), ("Only the resistor", ("R",)), ("Resistor and capacitor", ("R", "C")))], hide_index=True, width="stretch")
    with b:
        from circuitclinic.repair import after_repair
        st.plotly_chart(plots.repair_preview(final, after_repair(final.posterior, ("R", "C")), "gain"), width="stretch", key="tr", config={"displayModeBar": False})
elif step == len(stages) + 2:
    a, b = st.columns([1, 1], gap="large")
    a.markdown(f"New parts fitted: **{', '.join(check.replaced)}**. The repair is checked with **{len(check.log)} fresh readings**.")
    for e in check.log:
        m = e["measurement"]
        a.markdown(f"- {m.test.label}: {format_reading(m.test.kind, m.value)}")
    a.success(f"**{check.verdict().headline}**  \n{check.verdict().detail}", icon=":material/check_circle:")
    with b:
        bars(check, "tc")
else:
    a, b = st.columns([1, 1], gap="large")
    a.markdown("**The AI never approves equipment.** A named technician must review the evidence, confirm the required safety tests, and approve the service report.")
    a.markdown(f"**The hidden truth was:** {describe_truth(final.scenario)}. The AI found it in **{len(final.log)} readings**, without ever seeing the answer.")
    b.markdown("**Now try it yourself**")
    if b.button("Beat the AI", type="primary", icon=":material/sports_score:", width="stretch"):
        st.switch_page("views/challenge.py")
    if b.button("Open this case and write the service report", icon=":material/description:", width="stretch"):
        S.autostart = "demo"
        st.switch_page("views/investigate.py")

st.divider()
x, _, y = st.columns([1, 3, 1])
if step > 0 and x.button("Back", icon=":material/arrow_back:", width="stretch"):
    S.tour_step = step - 1
    st.rerun()
if step < len(titles) - 1 and y.button("Next", type="primary", icon=":material/arrow_forward:", width="stretch"):
    S.tour_step = step + 1
    st.rerun()
