"""CircuitClinic AI - run with:  streamlit run app.py"""
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="CircuitClinic AI", page_icon=":material/troubleshoot:", layout="wide")
st.html("""<style>
.block-container{padding-top:4.6rem;max-width:1160px}
h1{font-size:2.1rem!important;letter-spacing:-.01em} h2{font-size:1.35rem!important} h3{font-size:1.1rem!important}
[data-testid="stMetricValue"]{font-size:1.5rem}
.cc-hero{background:#073b3a;color:#fff;border-radius:14px;padding:38px 42px;border-left:10px solid #ff6b35}
.cc-hero .big{font-size:clamp(1.7rem,3.4vw,2.7rem);line-height:1.15;font-weight:600;margin:0 0 12px;max-width:19em}
.cc-hero .big b{color:#ffb400;font-weight:600} .cc-hero p{color:#d5e0dc;font-size:1.05rem;margin:0;max-width:38em}
.cc-stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:14px}
.cc-stat{background:#f3f6f3;border-radius:12px;padding:18px 20px} .cc-stat .n{font-size:2.3rem;font-weight:600;color:#073b3a;line-height:1.1}
.cc-stat .t{color:#40595a;font-size:.95rem;margin-top:4px}
.cc-steps{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin:2px 0 4px}
.cc-steps div{border-radius:9px;padding:9px 12px;font-weight:600;font-size:.95rem;background:#eef2ef;color:#5a6f6e}
.cc-steps .done{background:#d3e6df;color:#073b3a} .cc-steps .now{background:#073b3a;color:#fff}
.cc-bar{display:grid;grid-template-columns:minmax(120px,42%) 1fr 58px;gap:10px;align-items:center;margin:11px 0;font-size:.95rem}
.cc-bar .track{background:#eef2ef;border-radius:5px;height:18px;overflow:hidden} .cc-bar .fill{height:100%;background:#a9bbb6;border-radius:5px}
.cc-bar.top{font-weight:600} .cc-bar.top .fill{background:#ff6b35} .cc-bar.top.sure .fill{background:#0b7a5b} .cc-bar .v{text-align:right;font-variant-numeric:tabular-nums}
.cc-trail{display:flex;flex-wrap:wrap;gap:10px} .cc-trail>div{flex:1 1 200px;border:1px solid #d5deda;border-radius:10px;padding:10px 14px;font-size:.9rem;color:#40595a}
.cc-trail b{color:#10302f;display:block;font-size:.98rem;margin:2px 0}
.cc-step{display:flex;gap:12px;align-items:flex-start;margin:9px 0;color:#40595a} .cc-step b{color:#10302f}
.cc-step>span{flex:0 0 26px;height:26px;border-radius:50%;background:#eef2ef;color:#073b3a;font-weight:600;text-align:center;line-height:26px;font-size:.9rem}
.cc-step.ok>span{background:#0b7a5b;color:#fff} .cc-step.ok b{color:#0b7a5b} .cc-step.bad>span{background:#b3261e;color:#fff} .cc-step.bad b{color:#b3261e}
.cc-chips{display:flex;flex-wrap:wrap;gap:8px} .cc-chip{flex:1 1 120px;border-radius:9px;padding:8px 11px;font-size:.85rem;background:#f3f6f3;color:#40595a}
.cc-chip b{color:#10302f;font-size:.95rem} .cc-chip.ok{background:#d3e6df} .cc-chip.warn{background:#ffe9b8} .cc-chip.bad{background:#f7d4d1}
.cc-row{display:grid;grid-template-columns:minmax(150px,34%) 1fr;gap:14px;align-items:center;margin:9px 0}
</style>""")
st.logo(str(Path(__file__).parent / "assets" / "logo.svg"), size="large")

page = st.navigation({
    "": [
        st.Page("views/overview.py", title="Home", icon=":material/home:", default=True),
        st.Page("views/power_supply.py", title="Find the fault", icon=":material/troubleshoot:"),
        st.Page("views/duel.py", title="Guess or prove?", icon=":material/compare_arrows:"),
        st.Page("views/challenge.py", title="Beat the AI", icon=":material/sports_score:"),
        st.Page("views/results.py", title="Does it work?", icon=":material/verified:"),
    ],
    "More tools": [
        st.Page("views/tour.py", title="Guided demo (basic filter)", icon=":material/play_circle:"),
        st.Page("views/investigate.py", title="Investigate (basic filter)", icon=":material/search:"),
        st.Page("views/tools.py", title="Your tools", icon=":material/construction:"),
        st.Page("views/lab.py", title="Circuit lab", icon=":material/show_chart:"),
        st.Page("views/real_circuit.py", title="Real circuit check", icon=":material/electrical_services:"),
        st.Page("views/benchmark.py", title="Benchmark (basic filter)", icon=":material/leaderboard:"),
        st.Page("views/method.py", title="Method and limits", icon=":material/menu_book:"),
    ],
}, position="top")
page.run()
