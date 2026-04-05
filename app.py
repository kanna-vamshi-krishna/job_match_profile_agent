"""
JobMatch AI — Streamlit UI
Basic frontend for the Resume Screening Agent.
Run with: streamlit run app.py
"""

import streamlit as st
import sys
import os
from dotenv import load_dotenv

load_dotenv()

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="JobMatch AI",
    page_icon="🤖",
    layout="centered"
)

# ── Title ─────────────────────────────────────────────────────────────────────
st.title("🤖 JobMatch AI")
st.caption("Resume Screening Agent — Powered by Groq + LangGraph")
st.divider()

# ── API Key Check ─────────────────────────────────────────────────────────────
groq_key = os.getenv("GROQ_API_KEY", "")
tavily_key = os.getenv("TAVILY_API_KEY", "")

if not groq_key or not tavily_key:
    st.warning("⚠️ API keys not found in .env file. Please set GROQ_API_KEY and TAVILY_API_KEY.")
    st.code("GROQ_API_KEY=gsk_...\nTAVILY_API_KEY=tvly-...", language="bash")
    st.stop()

# ── Quick Command Buttons ─────────────────────────────────────────────────────
st.subheader("Quick Commands")

col1, col2 = st.columns(2)

with col1:
    if st.button("📋 Show All Candidates", use_container_width=True):
        st.session_state["prefill"] = "Show all evaluated candidates."
    if st.button("🏆 Top 3 Candidates", use_container_width=True):
        st.session_state["prefill"] = "Who are the top 3 candidates?"

with col2:
    if st.button("🔍 Score Rahul Sharma (Demo)", use_container_width=True):
        st.session_state["prefill"] = "Score Rahul Sharma for our Python backend role and save results."
    if st.button("🗑️ Remove Rahul Sharma", use_container_width=True):
        st.session_state["prefill"] = "Remove Rahul Sharma from the database."

st.divider()

# ── Command Input ─────────────────────────────────────────────────────────────
st.subheader("Recruiter Command")

prefill_value = st.session_state.get("prefill", "")

command = st.text_area(
    label="Type your command below:",
    value=prefill_value,
    height=80,
    placeholder='e.g. "Score Rahul Sharma for our Python backend role and save results."',
    key="command_input"
)

# Clear prefill after use
if "prefill" in st.session_state:
    del st.session_state["prefill"]

run_button = st.button("▶ Run Agent", type="primary", use_container_width=True)

# ── Agent Execution ───────────────────────────────────────────────────────────
if run_button and command.strip():

    st.divider()
    st.subheader("Agent Trace")

    # Import agent here so errors show in UI
    try:
        from agent import build_graph
        from langchain_core.messages import HumanMessage, SystemMessage
        from agent import SYSTEM_PROMPT
    except Exception as e:
        st.error(f"Failed to load agent: {e}")
        st.stop()

    app = build_graph()
    inputs = {"messages": [HumanMessage(content=command.strip())]}

    final_answer = ""
    iteration = 0
    max_iterations = 8

    # Streaming trace display
    trace_container = st.container()

    with trace_container:
        for step in app.stream(inputs, stream_mode="values"):
            if iteration >= max_iterations:
                st.warning("⚠️ Max iterations (8) reached.")
                break

            messages = step.get("messages", [])
            if not messages:
                continue

            last = messages[-1]
            msg_type = type(last).__name__

            if msg_type == "AIMessage":
                if hasattr(last, "tool_calls") and last.tool_calls:
                    for tc in last.tool_calls:
                        with st.expander(f"🔧 Tool Call: `{tc['name']}`", expanded=True):
                            st.json(tc["args"])

                elif last.content:
                    final_answer = last.content

            elif msg_type == "ToolMessage":
                with st.expander(f"📥 Observation from `{last.name}`", expanded=True):
                    st.text(last.content)

            iteration += 1

    # ── Final Answer ──────────────────────────────────────────────────────────
    if final_answer:
        st.divider()
        st.subheader("✅ Final Answer")
        st.success(final_answer)

elif run_button and not command.strip():
    st.warning("Please enter a command first.")

# ── Sidebar Help ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("📖 Example Commands")

    st.markdown("**Evaluate a Candidate**")
    st.code('Score Rahul Sharma for our Python backend role and save results.')
    st.code('Evaluate Priya Mehta for our Python backend role and save.')
    st.code('Evaluate Priya Mehta — she knows FastAPI and PostgreSQL. Save results.')

    st.markdown("**Database Queries**")
    st.code('Show all evaluated candidates.')
    st.code('Who are the top 3 candidates?')
    st.code('Show me Rahul Sharma\'s record.')
    st.code('Remove Rahul Sharma from the database.')

    st.divider()
    st.markdown("**Stack**")
    st.markdown("- LLM: Groq llama-3.1-8b-instant")
    st.markdown("- Search: Tavily API")
    st.markdown("- DB: SQLite (candidates.db)")
    st.markdown("- Agent: LangGraph ReAct")
