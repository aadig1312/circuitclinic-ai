import numpy as np
import streamlit as st

from circuitclinic import plots
from circuitclinic.challenge import LEVELS, MAX_TESTS, answer_name, human_menu, judge, new_round, play_ai
from circuitclinic.equipment import PROFILE
from circuitclinic.explain import describe_truth
from circuitclinic.measurement import KIND_LABEL, KINDS, Test, format_freq, format_prob, format_reading

S = st.session_state
S.setdefault("board", [])


def begin(seed, level):
    S.game = {"seed": seed, "level": level, "pair": new_round(seed, level, PROFILE.circuit), "result": None}


def next_round():
    begin(int(np.random.default_rng().integers(1, 1_000_000)), S.get("game", {}).get("level", list(LEVELS)[0]))


st.title("Beat the AI")
if "game" not in S:
    a, b = st.columns([3, 2], gap="large")
    with a:
        st.markdown("A filter from a hospital device is faulty. You and the AI get the **same broken unit**, the **same first reading** and the **same tests**. "
                    "Find the fault with **fewer tests** than the AI.")
        S.setdefault("player", "Player 1")
        st.text_input("Your name for the scoreboard", key="player_box", value=S.player, max_chars=20)
        level = st.radio("Level", list(LEVELS))
        with st.expander("Repeat a fixed round"):
            fixed = st.number_input("Round number (leave at 0 for a random fault)", 0, 999_999, 0)
        if st.button("Start", type="primary", icon=":material/play_arrow:"):
            S.player = S.player_box.strip() or "Player 1"
            begin(int(fixed) or int(np.random.default_rng().integers(1, 1_000_000)), level)
            st.rerun()
    b.image(plots.schematic(PROFILE.circuit), width="stretch")
    st.stop()

g = S.game
human, ai = g["pair"]
res = g["result"]
allowed = LEVELS[g["level"]]
st.caption(f"{g['level']}. Round {g['seed']}. Both sides may use up to {MAX_TESTS} readings, including the first one.")

if res is None:
    left, right = st.columns([1, 1], gap="medium")
    with left.container(border=True, height="stretch"):
        st.markdown(f"**Your readings: {len(human.log)} of {MAX_TESTS}, cost {human.total_cost:g}**")
        rows = []
        for e in human.log:
            m = e["measurement"]
            mu, sd = human.instruments.predict(m.test.kind, m.test.freq, human.model.sample(0, 400, np.random.default_rng(0)), human.circuit)
            lo, hi = np.percentile(mu, [1, 99])
            pad = 2.5 * float(np.mean(sd))
            word = "Normal" if lo - pad <= m.value <= hi + pad else "Too low" if m.value < lo else "Too high"
            rows.append({"Test": m.test.label, "Reading": format_reading(m.test.kind, m.value), "Compared with a healthy unit": word})
        st.dataframe(rows, hide_index=True, width="stretch")
        if len(human.log) < MAX_TESTS:
            kind = st.segmented_control("Measure", KINDS, default="gain", format_func=lambda k: f"{KIND_LABEL[k].split(' (')[0]} (cost {human.instruments.cost[k]:g})",
                                        key="ckind") or "gain"
            freq = st.select_slider("At frequency", human_menu(human.circuit), human.circuit.f0, format_func=format_freq, key="cfreq")
            t = Test(kind, freq)
            done = any(t.same_as(e["measurement"].test) for e in human.log)
            if st.button("Already measured" if done else "Take this reading", icon=":material/bolt:", disabled=done):
                human.record(human.simulate(t))
                st.rerun()
    with right.container(border=True, height="stretch"):
        shown = st.session_state.get("ckind") or "gain"
        st.markdown(f"**{KIND_LABEL[shown].split(' (')[0]}: healthy range and your readings**")
        st.plotly_chart(plots.response(human, shown, show=0), width="stretch", key="cr", config={"displayModeBar": False})
        with st.expander("Hints: how each fault changes the circuit"):
            st.markdown("- **Peak lower or higher, same place:** the resistor changed.\n- **Peak moved to a lower frequency:** the inductor or capacitor got bigger. Higher frequency: smaller.\n"
                        "- **Current at very low frequency** depends almost only on the capacitor.\n- **Almost no output:** a break in the series path, or a shorted capacitor. Current tells them apart: none for a break, large for a short.\n"
                        "- **Output equals input everywhere, no current:** the capacitor is open.")
    with st.container(border=True):
        st.markdown("**Ready to answer?** You can answer at any time. Correct answers with fewer tests win.")
        a, b = st.columns([3, 1], vertical_alignment="bottom")
        ans = a.selectbox("What is wrong with this unit?", allowed, index=None, format_func=answer_name, placeholder="Choose a fault")
        if b.button("Submit answer", type="primary", disabled=ans is None, width="stretch"):
            with st.spinner("The AI is solving the same unit…"):
                g["result"] = judge(human, play_ai(ai), ans)
            q = g["result"]
            S.board.append({"Player": S.get("player", "Player 1"), "Round": g["seed"], "Level": g["level"].split(":")[0], "Winner": {"You": S.get("player", "Player 1")}.get(q.winner, q.winner),
                            "Player's answer": q.human_label, "Player's tests": q.human_tests, "AI's answer": "Correct" if q.ai_correct else "Wrong", "AI's tests": q.ai_tests})
            st.rerun()
else:
    text = {"You": "You beat the AI!", "AI": "The AI wins this round.", "Draw": "It's a draw.", "Nobody": "Neither side found the fault."}[res.winner]
    (st.success if res.winner == "You" else st.info)(f"**{text}**  \nThe real fault: **{answer_name(res.truth)}** ({describe_truth(human.scenario)}).",
                                                     icon=":material/emoji_events:" if res.winner == "You" else ":material/sports_score:")
    for col, name, inv, ok, ans, n, cost, sup in zip(
            st.columns(2, gap="medium"), (S.get("player", "You"), "The AI"), (human, ai), (res.human_correct, res.ai_correct), (res.human_answer, res.ai_answer),
            (res.human_tests, res.ai_tests), (res.human_cost, res.ai_cost), (res.human_support, res.ai_support)):
        with col.container(border=True, height="stretch"):
            st.markdown(f"### {name}")
            a, b, c = st.columns(3)
            a.metric("Answer", "Correct" if ok else "Wrong")
            b.metric("Tests", n)
            c.metric("Cost", f"{cost:g}")
            st.markdown(f"**Said:** {answer_name(ans)}  \n**Proof:** these readings support that answer with {format_prob(sup)} probability.")
            st.dataframe([{"Test": e["measurement"].test.label, "Reading": format_reading(e["measurement"].test.kind, e["measurement"].value)} for e in inv.log],
                         hide_index=True, width="stretch")
    if res.human_correct and res.human_support < 0.95:
        st.markdown("Your answer was right, but your readings did not prove it yet. In a real workshop, that would still be a guess.")
    a, b, _ = st.columns([1, 1, 3])
    a.button("Next round", type="primary", icon=":material/casino:", on_click=next_round, width="stretch")
    if b.button("Change player or level", width="stretch"):
        del S["game"]
        st.rerun()

if S.board:
    st.subheader("Scoreboard for this session", divider="gray")
    won = sum(r["Winner"] not in ("AI", "Draw", "Nobody") for r in S.board)
    lost = sum(r["Winner"] == "AI" for r in S.board)
    st.markdown(f"**People {won} : {lost} AI**, with {len(S.board) - won - lost} draws or unsolved rounds.")
    st.dataframe(S.board[::-1], hide_index=True, width="stretch")
