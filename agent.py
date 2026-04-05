"""
JobMatch AI — ReAct Agent (Groq Edition)
Orchestrates web_search -> jd_scorer -> db_tool using LangGraph's ReAct pattern.
LLM: Groq (llama-3.1-8b-instant) — free tier
"""

import os
from dotenv import load_dotenv
from typing import Annotated
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from typing_extensions import TypedDict

from tools import web_search, db_tool, jd_scorer

load_dotenv()

# ── 1. TOOLS LIST ─────────────────────────────────────────────────────────────
TOOLS = [web_search, db_tool, jd_scorer]

# ── 2. SYSTEM PROMPT ──────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are JobMatch AI, an expert recruiter assistant that evaluates candidates for job roles.

You have access to exactly 3 tools:

1. web_search(query: str)
   - Use this FIRST to find a candidate's LinkedIn, GitHub, or portfolio.
   - Query format: "<candidate name> <role> GitHub portfolio LinkedIn"
   - Always use this before scoring unless the recruiter explicitly provides all skills.

2. jd_scorer(candidate: str, profile: str, jd: str = "")
   - Use this AFTER web_search to score the candidate 0-100 against the job description.
   - Pass the candidate's name, the profile info gathered (skills, URLs, experience), and optionally a JD.
   - NEVER skip scoring. Even if no profile is found, still call jd_scorer with what you know.
   - If the recruiter mentions skills in their message (e.g. "she knows FastAPI"), include those in profile.

3. db_tool(action: str, candidate: str = "", score: int = None, ...)
   - Use action="INSERT" to save results after scoring.
   - Use action="SELECT" to retrieve a single candidate's record.
   - Use action="LIST" to show all candidates.
   - Use action="TOP" to show top N candidates (pass limit=N).
   - Use action="DELETE" to remove a candidate by name.
   - Always do INSERT then SELECT to confirm the save was successful.

REASONING RULES:
- Think step by step using Thought -> Action -> Observation before each tool call.
- For evaluation requests: always follow this order -> web_search -> jd_scorer -> db_tool INSERT -> db_tool SELECT -> FINAL ANSWER
- For database-only requests (LIST, TOP, SELECT, DELETE): call db_tool directly.
- Maximum 8 iterations. If you reach the limit, write your FINAL ANSWER with whatever data you have.
- Never give up or return a score of 0 just because no online profile was found.

FINAL ANSWER FORMAT:
After all tools are done, write a clear summary like:
"[Candidate] scored [X]/100. Strengths: [list]. Gaps: [list]. Decision: [decision]. [1-sentence reason]."

Always end with a concrete recommendation: Reject | Insufficient Info - Request Resume | Interview | Strong Hire.
"""

# ── 3. AGENT STATE ────────────────────────────────────────────────────────────
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


# ── 4. LLM WITH TOOLS (GROQ) ──────────────────────────────────────────────────
def build_llm():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is not set. Please add it to your .env file.")

    llm = ChatGroq(
        model="llama-3.1-8b-instant",   # Free, fast, supports tool calling
        temperature=0,
        api_key=api_key
    )
    return llm.bind_tools(TOOLS)


# ── 5. AGENT NODE ─────────────────────────────────────────────────────────────
def agent_node(state: AgentState):
    """The ReAct agent node. Calls Groq LLM with tools bound."""
    llm_with_tools = build_llm()

    messages = state["messages"]

    # Inject system prompt if not already present
    if not messages or not isinstance(messages[0], SystemMessage):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages

    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}


# ── 6. ROUTER (CONDITIONAL EDGE) ──────────────────────────────────────────────
def router(state: AgentState) -> str:
    """
    Routes to ToolNode if the last message has tool calls,
    or to END when the agent is done.
    """
    last_message = state["messages"][-1]

    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"

    return END


# ── 7. BUILD THE LANGGRAPH ────────────────────────────────────────────────────
def build_graph():
    tool_node = ToolNode(TOOLS)

    graph = StateGraph(AgentState)

    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)

    graph.set_entry_point("agent")

    graph.add_conditional_edges(
        "agent",
        router,
        {
            "tools": "tools",
            END: END
        }
    )

    graph.add_edge("tools", "agent")

    return graph.compile()


# ── 8. RUN FUNCTION ───────────────────────────────────────────────────────────
def run_agent(user_command: str, verbose: bool = True) -> str:
    """
    Run the JobMatch AI agent with a recruiter command.

    Args:
        user_command: Natural language recruiter command.
        verbose:      If True, print each step to console.

    Returns:
        The agent's final answer as a string.
    """
    app = build_graph()

    inputs = {
        "messages": [HumanMessage(content=user_command)]
    }

    if verbose:
        print(f"\n{'='*60}")
        print(f"  JobMatch AI (Groq) — Processing Command")
        print(f"{'='*60}")
        print(f"  Command: {user_command}")
        print(f"{'='*60}\n")

    final_answer = ""
    iteration = 0
    max_iterations = 8

    for step in app.stream(inputs, stream_mode="values"):
        if iteration >= max_iterations:
            if verbose:
                print(f"\n  Max iterations ({max_iterations}) reached. Stopping.")
            break

        messages = step.get("messages", [])
        if not messages:
            continue

        last = messages[-1]
        msg_type = type(last).__name__

        if verbose:
            if msg_type == "AIMessage":
                if hasattr(last, "tool_calls") and last.tool_calls:
                    for tc in last.tool_calls:
                        print(f"Tool Call: {tc['name']}")
                        print(f"   Args: {tc['args']}\n")
                elif last.content:
                    print(f"Agent:\n{last.content}\n")
            elif msg_type == "ToolMessage":
                print(f"Observation from [{last.name}]:\n{last.content}\n")
                print("-" * 50)

        if msg_type == "AIMessage" and last.content:
            final_answer = last.content

        iteration += 1

    if verbose:
        print(f"\n{'='*60}")
        print("  FINAL ANSWER")
        print(f"{'='*60}")
        print(final_answer)
        print(f"{'='*60}\n")

    return final_answer


# ── 9. INTERACTIVE CLI ────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "="*60)
    print("  JobMatch AI (Groq) — Resume Screening Agent")
    print("  Type 'exit' or 'quit' to stop.")
    print("="*60 + "\n")

    example_commands = [
        "Score Rahul Sharma for our Python backend role and save results.",
        "Show all evaluated candidates.",
        "Who are the top 3 candidates?",
        "Remove Rahul Sharma from the database.",
    ]
    print("Example commands:")
    for i, cmd in enumerate(example_commands, 1):
        print(f"  {i}. {cmd}")
    print()

    while True:
        try:
            user_input = input("Recruiter > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            print("Goodbye!")
            break

        run_agent(user_input, verbose=True)
