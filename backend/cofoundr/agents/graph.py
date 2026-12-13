"""LangGraph multi-agent copilot: Supervisor -> Analytics / Knowledge -> Synthesizer -> Verifier.
Also contains the single-agent ReAct baseline used for the ablation study."""
from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from cofoundr.agents.llm import get_llm, langfuse_callbacks, load_prompt
from cofoundr.agents.tool_client import call_tool, langchain_tools
from cofoundr.agents.verification import compact, verify_answer
from cofoundr.config import get_settings
from cofoundr.ml.features import today
from cofoundr.rag.chunking import guess_language
from cofoundr.tools.business import monthly_table

ANALYTICS_TOOLS = ["get_business_metrics", "calculate_cash_runway", "predict_customer_churn", "generate_business_report"]
KNOWLEDGE_TOOLS = ["search_documents", "compare_documents"]
MAX_STEPS = 6


class AgentTask(BaseModel):
    agent: Literal["analytics", "knowledge"]
    task: str = Field(description="Precise sub-task for this agent")


class Plan(BaseModel):
    agents: list[AgentTask] = Field(default_factory=list, description="Agents to call, in order")
    reasoning: str = Field("", description="One sentence explaining the routing")


class CopilotState(TypedDict, total=False):
    question: str
    language: str
    plan: list[dict]
    findings: Annotated[list, operator.add]
    tool_results: Annotated[list, operator.add]
    trace: Annotated[list, operator.add]
    ai_messages: Annotated[list, operator.add]
    answer: str
    verification: dict
    attempts: int


def _ctx() -> dict:
    s = get_settings()
    return {"company_name": s.get("company", "name"), "today": today().isoformat(), "last_month": str(monthly_table().index[-1])}


def run_react(system: str, task: str, tool_names: list[str], agent: str) -> dict:
    """Minimal ReAct loop: the LLM calls tools until it can write its findings."""
    llm = get_llm().bind_tools(langchain_tools(tool_names))
    messages = [SystemMessage(system), HumanMessage(task)]
    tool_results, trace, ais = [], [], []
    content = ""
    for _ in range(MAX_STEPS):
        ai: AIMessage = llm.invoke(messages, config={"callbacks": langfuse_callbacks()})
        ais.append(ai)
        messages.append(ai)
        if not ai.tool_calls:
            content = ai.content if isinstance(ai.content, str) else str(ai.content)
            break
        for tc in ai.tool_calls:
            if tc["name"] not in tool_names:
                result, tr = None, {"tool": tc["name"], "args": tc.get("args", {}), "ok": False, "error": "tool not allowed for this agent", "latency_ms": 0}
            else:
                result, tr = call_tool(tc["name"], tc.get("args", {}))
            tr["agent"] = agent
            trace.append(tr)
            if result is not None:
                tool_results.append({"tool": tc["name"], "args": tr["args"], "result": result, "agent": agent})
            messages.append(ToolMessage(content=compact(result) if result is not None else f"ERROR: {tr['error']}", tool_call_id=tc["id"]))
    else:
        content = "Maximum number of steps reached."
    return {"finding": content, "tool_results": tool_results, "trace": trace, "ai_messages": ais}


def collect_sources(tool_results: list[dict]) -> list[dict]:
    seen, sources = set(), []
    for tr in tool_results:
        if tr["tool"] == "search_documents":
            for r in tr["result"]["results"]:
                if r["chunk_id"] not in seen:
                    seen.add(r["chunk_id"])
                    sources.append(r)
    return sources


# --------------------------------------------------------------------- nodes
def supervisor(state: CopilotState) -> dict:
    ctx = _ctx()
    try:
        planner = get_llm().with_structured_output(Plan)
        plan: Plan = planner.invoke([SystemMessage(load_prompt("supervisor").format(**ctx)), HumanMessage(state["question"])],
                                    config={"callbacks": langfuse_callbacks()})
        steps = [t.model_dump() for t in plan.agents]
        reasoning = plan.reasoning
    except Exception as exc:  # noqa: BLE001 — fall back to the deterministic router
        from cofoundr.agents.offline import route

        steps = [{"agent": a, "task": state["question"]} for a in route(state["question"])["agents"]]
        reasoning = f"fallback router ({type(exc).__name__})"
    return {"plan": steps, "language": guess_language(state["question"]),
            "trace": [{"agent": "supervisor", "tool": None, "plan": steps, "reasoning": reasoning, "ok": True}]}


def _agent_node(agent: str, tools: list[str]):
    def node(state: CopilotState) -> dict:
        task = next((p["task"] for p in state.get("plan", []) if p["agent"] == agent), state["question"])
        out = run_react(load_prompt(agent).format(**_ctx()), f"User question: {state['question']}\nYour sub-task: {task}", tools, agent)
        return {"findings": [{"agent": agent, "text": out["finding"]}], "tool_results": out["tool_results"], "trace": out["trace"],
                "ai_messages": out["ai_messages"]}
    return node


def synthesize(state: CopilotState) -> dict:
    sources = collect_sources(state.get("tool_results", []))
    feedback = ""
    v = state.get("verification")
    if v and not v["verified"]:
        feedback = (f"\nIMPORTANT — your previous answer contained unsupported numbers {v['unsupported_numbers']} "
                    f"or invalid citations {v['invalid_citations']}. Use only numbers present in the tool results.\n")
    prompt = load_prompt("synthesizer").format(
        company_name=get_settings().get("company", "name"), language="French" if state.get("language") == "fr" else "English",
        feedback=feedback, question=state["question"],
        findings="\n\n".join(f"[{f['agent']}] {f['text']}" for f in state.get("findings", [])) or "(no agent was needed)",
        tool_results="\n".join(f"- {t['tool']}({t['args']}): {compact(t['result'], 3500)}" for t in state.get("tool_results", []) if t["tool"] != "search_documents") or "(none)",
        sources="\n".join(f"[{i}] {s['title']}, p. {s['page']} ({s['collection']}): {s['text'][:700]}" for i, s in enumerate(sources, start=1)) or "(none)",
    )
    ai = get_llm().invoke([HumanMessage(prompt)], config={"callbacks": langfuse_callbacks()})
    return {"answer": ai.content, "ai_messages": [ai], "attempts": state.get("attempts", 0) + 1,
            "trace": [{"agent": "synthesizer", "tool": None, "ok": True}]}


def verify(state: CopilotState) -> dict:
    sources = collect_sources(state.get("tool_results", []))
    v = verify_answer(state["answer"], [t["result"] for t in state.get("tool_results", [])], sources, state["question"])
    return {"verification": v, "trace": [{"agent": "verifier", "tool": None, "ok": v["verified"], "details": v}]}


def _after_supervisor(state: CopilotState) -> str:
    agents = [p["agent"] for p in state.get("plan", [])]
    return "analytics" if "analytics" in agents else ("knowledge" if "knowledge" in agents else "synthesize")


def _after_analytics(state: CopilotState) -> str:
    return "knowledge" if "knowledge" in [p["agent"] for p in state.get("plan", [])] else "synthesize"


def _after_verify(state: CopilotState) -> str:
    return END if state["verification"]["verified"] or state.get("attempts", 0) >= 2 else "synthesize"


def build_graph():
    g = StateGraph(CopilotState)
    g.add_node("supervisor", supervisor)
    g.add_node("analytics", _agent_node("analytics", ANALYTICS_TOOLS))
    g.add_node("knowledge", _agent_node("knowledge", KNOWLEDGE_TOOLS))
    g.add_node("synthesize", synthesize)
    g.add_node("verify", verify)
    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", _after_supervisor, ["analytics", "knowledge", "synthesize"])
    g.add_conditional_edges("analytics", _after_analytics, ["knowledge", "synthesize"])
    g.add_edge("knowledge", "synthesize")
    g.add_edge("synthesize", "verify")
    g.add_conditional_edges("verify", _after_verify, ["synthesize", END])
    return g.compile()


def run_multi_agent(question: str) -> dict:
    state = build_graph().invoke({"question": question, "attempts": 0}, config={"recursion_limit": 30})
    return {"answer": state["answer"], "plan": state.get("plan", []), "tool_results": state.get("tool_results", []),
            "trace": state.get("trace", []), "ai_messages": state.get("ai_messages", []), "verification": state["verification"]}


def run_single_agent(question: str) -> dict:
    """Ablation baseline: one ReAct agent with every tool and no supervisor/synthesizer."""
    out = run_react(load_prompt("single_agent").format(**_ctx()), question, ANALYTICS_TOOLS + KNOWLEDGE_TOOLS, "single_agent")
    sources = collect_sources(out["tool_results"])
    v = verify_answer(out["finding"], [t["result"] for t in out["tool_results"]], sources, question)
    return {"answer": out["finding"], "plan": [], "tool_results": out["tool_results"], "trace": out["trace"] +
            [{"agent": "verifier", "tool": None, "ok": v["verified"], "details": v}], "ai_messages": out["ai_messages"], "verification": v}
