"""The evidence, in one screen."""
import json
from html import escape
from pathlib import Path

import streamlit as st

from circuitclinic import ui

st.title("Does it work? We tried to break it")
path = Path(__file__).resolve().parents[1] / "results" / "supply_benchmark.json"
if not path.exists():
    st.info("Run `python scripts/run_supply_benchmark.py` to create the results.")
    st.stop()
r = json.loads(path.read_text())
m, blind = r["main"], r["blind_bench"]


def rows(items):
    """[(label, share correct, text)]; the first row is ours."""
    st.html("".join(f'<div class="cc-row"><span>{escape(a)}</span><div class="cc-bar {"top sure" if i == 0 else ""}" style="grid-template-columns:1fr 210px;margin:0">'
                    f'<span class="track"><span class="fill" style="display:block;width:{100 * x:.1f}%"></span></span><span>{escape(t)}</span></div></div>' for i, (a, x, t) in enumerate(items)))


def share(o):
    return o["correct"] / o["n"]


st.subheader("Fewer tests, same or better accuracy", divider="gray")
worst = max(m[s]["mean_tests"] for s in ("adaptive", "optimised", "fixed", "random"))
rows([(r["strategy_names"][s], m[s]["mean_tests"] / worst, f"{m[s]['mean_tests']:.2f} tests, {m[s]['confident_correct']:.1%} right") for s in ("adaptive", "optimised", "fixed", "random")])
st.caption(f"{m['adaptive']['n']} hidden units, the same for every row. Bars show the average number of tests, so shorter is better.")

st.subheader("Four attempts to break it", divider="gray")
f, s, q = blind["field_mode"], blind["standard"], r["priors"]
st.html(ui.stats([
    (f"{share(f):.0%}", f"correct on circuits built in separate software, with effects the AI was never told about. {f['wrong_part'] / f['n']:.1%} wrong, {f['undecided'] / f['n']:.0%} “not sure”"),
    (f"{r['noise']['known']['adaptive'][2]['confident_correct']:.0%}", "correct with four times the normal measurement noise"),
    (f"{share(q['10']):.0%}", "correct when we told it that the true cause was ten times rarer than we normally assume"),
    (f"{share(r['ranges']['severe']['wide']):.0%}", f"correct on extreme faults. Our earlier version managed {share(r['ranges']['severe']['narrow']):.1%}, so we fixed it"),
]))
extra = path.with_name("round3.json")
if extra.exists():
    x = json.loads(extra.read_text())
    d, g, pv, n = x["designs"], x["duel"]["guess"], x["duel"]["prove"], x["units"]
    st.subheader("New in Round 3", divider="gray")
    st.html(ui.stats([
        (f"{d['correct'] / d['units']:.1%}", f"correct on {d['circuits']} different circuits that we did not design it around. {d['wrong'] / d['units']:.1%} wrong, {d['undecided'] / d['units']:.1%} “not sure”"),
        (f"{pv['fixed_first_time'] / n:.1%}", f"of {n} broken units repaired at the first attempt. Replacing the likeliest part managed {g['fixed_first_time'] / n:.1%}"),
    ]))
st.subheader("Why capacitor ageing matters", divider="gray")
w, wo = r["ablation"]["with_ageing_model"], r["ablation"]["without_ageing_model"]
rows([("Our model, with ageing", share(w), f"{share(w):.0%} right"), ("Same AI without ageing", share(wo), f"{share(wo):.0%} right")])
st.caption(f"{w['n']} units with an aged capacitor, alone or with other faults.")
st.caption("All results are from simulation. The next step is a real bench test with known faults.")
