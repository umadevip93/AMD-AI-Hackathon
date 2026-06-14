"""Streamlit dashboard for the complaint routing engine.

    vllm serve Qwen/Qwen2-7B-Instruct --port 8000 --gpu-memory-utilization 0.3
    streamlit run dashboard.py --server.port 8501 --server.headless true \
        --server.enableCORS false --server.enableXsrfProtection false

UI: switch how complaints are grouped (by Team / by Priority / by Status).
A "Review" tab is always present, holding the low-confidence cases.
"""
import streamlit as st

from complaint_router import route, SIGNAL_WEIGHTS, PRIORITY, TEAMS, MODEL

PRI = PRIORITY

st.set_page_config(page_title="UI Routing Engine", layout="wide")
st.session_state.setdefault("queue", [])
st.session_state.setdefault("seq", 48210)

st.markdown("#### Unemployment Insurance — Complaint Routing Engine")
st.caption(f"Hybrid: **{MODEL}** classifies · rule backstops guarantee recall · "
           "low-confidence cases go to human review")

SAMPLES = [
    # Clear single-signal cases -> high model/rule agreement -> auto-route
    # Fraud & Integrity
    "Someone filed a claim with my SSN. I'm still employed and never applied.",
    "My SSN was used to collect unemployment in another state. This is identity theft.",
    "A benefits debit card I never requested arrived at my house. I think my identity was stolen.",
    # Payments & Disbursement
    "Three weeks, no payment. Rent is due tomorrow and I have nothing.",
    "I haven't been paid in over a month and I'm about to lose my apartment.",
    "My direct deposit failed and I never got a paper check. Where is my money?",
    # Eligibility & Determination
    "Am I eligible if I quit for a medical reason? I need to understand the rules.",
    "They say my base-period wages are too low, but they left out my last employer.",
    # Appeals & Adjudication
    "My claim was denied for work-search but I logged every application. I want to appeal.",
    "I missed my appeal hearing because I never got the notice. Can I reschedule?",
    "Benefits stopped with no explanation and my hearing is next week.",
    # Tax & Employer Accounts
    "Where can I download my 1099-G for last year's taxes?",
    "As an employer I think my contribution rate was miscalculated this quarter.",
    "I need to correct a wage report I submitted for one of my employees.",
    # General Inquiry & Access
    "Just checking the status of my weekly certification from Monday.",
    "How long does it usually take to get a decision after applying?",
    "How do I update my mailing address on my claim?",
    "I need a copy of my payment history statement for the past six months.",
    "My certification keeps erroring out when I submit. What should I do?",

    # Deliberately ambiguous multi-signal cases -> model may under-detect vs rules
    # -> these are the ones likely to land in human review (target ~3, up to ~6)
    "Got a notice I was overpaid $4,200, repay in 30 days. I reported correctly.",
    "They garnished my tax refund for an overpayment I already appealed and won.",
    "My payment came in but it's half of what my determination letter said.",
    "I can't log in, the reset email never arrives, and I need to certify before the deadline today.",
    "I want a waiver on the overpayment, I can't afford it, and the response deadline is in 5 days.",
    "My employer says I was fired for cause but I was laid off, and my hearing is next week.",
]

# intake row
c1, c2 = st.columns([3, 1])
txt = c1.text_area("Incoming case", height=90, placeholder="Paste a claimant complaint...")
with c2:
    st.write(""); st.write("")
    if st.button("Classify & route", type="primary", use_container_width=True) and txt.strip():
        with st.spinner("Classifying on the AMD GPU..."):
            t = route(txt.strip()); st.session_state.seq += 1
            t["id"] = f"UI-{st.session_state.seq}"; st.session_state.queue.append(t)
    if st.button(f"Load {len(SAMPLES)} samples", use_container_width=True):
        prog = st.progress(0.0, text="Classifying batch...")
        for i, s in enumerate(SAMPLES, 1):
            t = route(s); st.session_state.seq += 1
            t["id"] = f"UI-{st.session_state.seq}"; st.session_state.queue.append(t)
            prog.progress(i / len(SAMPLES), text=f"Classifying {i}/{len(SAMPLES)}...")
        prog.empty()
    if st.button("Clear", use_container_width=True):
        st.session_state.queue = []

def render_card(t):
    pcol = PRI[t["priority"]]["color"]
    tcol = TEAMS.get(t["team"], {"color": "#64748b"})["color"]
    sentiment = t.get("sentiment", "") or "—"
    scol = {"distressed": "#dc2626", "frustrated": "#d97706", "calm": "#059669"}.get(sentiment, "#64748b")
    with st.container(border=True):
        a, b = st.columns([4, 1])
        rev = (" &nbsp; <span style='background:#7c3aed;color:#fff;padding:2px 8px;"
               "border-radius:6px;font-size:12px'>REVIEW</span>") if t["review"] else ""
        sla = (" &nbsp; <span style='background:#dc2626;color:#fff;padding:2px 8px;"
               "border-radius:6px;font-size:12px'>SLA RISK</span>") if t["sla_days"] <= 1.0 else ""
        a.markdown(
            f"**{t['id']}** &nbsp; "
            f"<span style='background:{pcol};color:#fff;padding:2px 8px;border-radius:6px;font-size:12px'>"
            f"{t['priority']} {PRI[t['priority']]['name']}</span> &nbsp; "
            f"<span style='background:{tcol}22;color:{tcol};padding:2px 8px;border-radius:6px;font-size:12px'>"
            f"{t['team']}</span> &nbsp; "
            f"<span style='background:{scol}22;color:{scol};padding:2px 8px;border-radius:6px;font-size:12px'>"
            f"{sentiment}</span>{rev}{sla}", unsafe_allow_html=True)
        b.markdown(
            f"<div style='text-align:right;color:#64748b;font-size:13px'>"
            f"score {t['score']} - conf {t['confidence']:.2f}<br>due {t['due']} - {t['sla_days']}d</div>",
            unsafe_allow_html=True)
        st.markdown(f"**{t.get('summary','')}**")
        st.caption(t["text"])
        parts = []
        for s in t["signals"]:
            if s in t.get("rule_added", []):
                parts.append(f"<span style='background:#fde68a;color:#92400e;padding:1px 7px;"
                             f"border-radius:5px;font-size:12px'>{s} {SIGNAL_WEIGHTS[s]:+d} (rule)</span>")
            else:
                parts.append(f"<span style='background:#e2e8f0;color:#334155;padding:1px 7px;"
                             f"border-radius:5px;font-size:12px'>{s} {SIGNAL_WEIGHTS[s]:+d}</span>")
        if parts:
            st.markdown(" ".join(parts), unsafe_allow_html=True)
        else:
            st.markdown("<span style='color:#94a3b8;font-size:12px'>no priority signals detected</span>",
                        unsafe_allow_html=True)
        st.caption(f"{t.get('category','')} · ↳ {t.get('rationale','')}")


def render_group(items, empty_msg):
    if not items:
        st.caption(empty_msg)
        return
    for t in items:
        render_card(t)


q = sorted(st.session_state.queue, key=lambda t: (-t["score"], t["sla_days"]))

# SLA breach risk: cases whose effective SLA window is <= 1 day (tightest deadlines)
SLA_RISK_DAYS = 1.0
sla_risk = [t for t in q if t["sla_days"] <= SLA_RISK_DAYS]

# summary metrics
m = st.columns(6)
m[0].metric("Open cases", len(q))
for i, p in enumerate(["P1", "P2", "P3"]):
    m[i + 1].metric(f"{p} - {PRI[p]['name']}", sum(1 for t in q if t["priority"] == p))
m[4].metric("SLA risk (<=24h)", len(sla_risk))
m[5].metric("Human review", sum(1 for t in q if t["review"]))

# SLA-breach alert banner — clickable, styled to look exactly like the banner
if sla_risk:
    ids = ", ".join(t["id"] for t in sla_risk[:6]) + (" ..." if len(sla_risk) > 6 else "")
    open_now = st.session_state.get("show_sla", False)
    # Scope the styling to only the SLA button via a marker div directly before it
    st.markdown("<div class='sla-scope'></div>", unsafe_allow_html=True)
    st.markdown("""<style>
      div.sla-scope + div [data-testid="stButton"] > button {
        width:100%; text-align:left; background:#dc262618;
        border:1px solid #dc262655; border-radius:8px; padding:10px 14px;
        font-weight:400; white-space:normal; line-height:1.4;
      }
      div.sla-scope + div [data-testid="stButton"] > button:hover {
        background:#dc262618; border:1px solid #dc262655;
      }
      div.sla-scope + div [data-testid="stButton"] > button:active,
      div.sla-scope + div [data-testid="stButton"] > button:focus {
        background:#dc262618; border:1px solid #dc262655; box-shadow:none;
      }
      div.sla-scope + div [data-testid="stButton"] > button p {
        color:#7f1d1d; font-size:14px;
      }
    </style>""", unsafe_allow_html=True)
    label = (f"**:red[SLA RISK]**  {len(sla_risk)} case(s) due within 24 hours "
             f"and need immediate action — {ids}")
    if st.button(label, key="slabtn"):
        st.session_state["show_sla"] = not open_now
        open_now = st.session_state["show_sla"]
    if open_now:
        st.markdown("##### SLA-risk cases (due within 24 hours)")
        for t in sla_risk:
            render_card(t)
        st.divider()

# CSV export of the current routing decisions
if q:
    import csv, io
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["id", "priority", "team", "score", "confidence", "review",
                "sla_days", "due", "sentiment", "signals", "rule_added", "summary", "text"])
    for t in q:
        w.writerow([t.get("id", ""), t["priority"], t["team"], t["score"],
                    f"{t['confidence']:.2f}", t["review"], t["sla_days"], t["due"],
                    t.get("sentiment", ""), "|".join(t["signals"]),
                    "|".join(t.get("rule_added", [])), t.get("summary", ""), t["text"]])
    st.download_button("Export queue to CSV", buf.getvalue(),
                       file_name="routing_queue.csv", mime="text/csv")

st.divider()


# grouping selector + tabs
if not q:
    st.info("No cases yet. Paste a complaint or load the samples above to populate the queue.")
else:
    grouping = st.radio("Group complaints by", ["Team", "Priority", "Status"],
                        horizontal=True, label_visibility="collapsed")
    review_items = [t for t in q if t["review"]]
    review_label = f"Review ({len(review_items)})"

    if grouping == "Team":
        teams_present = [name for name in TEAMS if any(t["team"] == name for t in q)]
        labels = [f"{name.split(' ')[0]} ({sum(1 for t in q if t['team'] == name)})"
                  for name in teams_present] + [review_label]
        tabs = st.tabs(labels)
        for tab, name in zip(tabs[:-1], teams_present):
            with tab:
                render_group([t for t in q if t["team"] == name], "No cases.")
        with tabs[-1]:
            render_group(review_items, "No cases flagged for review.")

    elif grouping == "Priority":
        bands = ["P1", "P2", "P3", "P4"]
        labels = [f"{p} - {PRI[p]['name']} ({sum(1 for t in q if t['priority'] == p)})"
                  for p in bands] + [review_label]
        tabs = st.tabs(labels)
        for tab, p in zip(tabs[:-1], bands):
            with tab:
                render_group([t for t in q if t["priority"] == p],
                             f"No {PRI[p]['name'].lower()}-priority cases.")
        with tabs[-1]:
            render_group(review_items, "No cases flagged for review.")

    else:  # Status
        auto = [t for t in q if not t["review"]]
        labels = [f"Auto-routed ({len(auto)})", f"All cases ({len(q)})", review_label]
        tabs = st.tabs(labels)
        with tabs[0]:
            render_group(auto, "No auto-routed cases.")
        with tabs[1]:
            render_group(q, "No cases.")
        with tabs[2]:
            render_group(review_items, "No cases flagged for review.")
