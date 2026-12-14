"""The graph.

    START -> agent -> (tool calls?) -> gate -> (approved?) -> tools -> agent
                             |                     |
                             +-> END               +-> deny -> agent

Two things make this more than the tutorial loop:

1. The checkpointer writes every step to SQLite, so a thread can be resumed
   after the process dies, not just after a graph pause.
2. The gate node calls ``interrupt()`` before any tool that changes the
   machine, so the human answer is part of the checkpointed state. Kill the
   CLI at the prompt and the question is still waiting when you come back.
"""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt

from .config import get_model
from .tools import APPROVAL_REQUIRED, TOOLS

REFUSAL = (
    "Refused by the user. This call did not run and its result does not exist. "
    "Do not retry it unchanged: ask what to change, or stop and say what is left."
)


class RewindState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    steps: int
    approved: bool | None
    refusals: int


def agent_node(state: RewindState) -> dict:
    model = get_model().bind_tools(TOOLS)
    reply = model.invoke(state["messages"])
    return {"messages": [reply], "steps": state.get("steps", 0) + 1}


def gate_node(state: RewindState, config: RunnableConfig) -> dict:
    last = state["messages"][-1]
    risky = [call for call in getattr(last, "tool_calls", []) if call["name"] in APPROVAL_REQUIRED]
    if not risky:
        return {"approved": None}

    thread_id = config.get("configurable", {}).get("thread_id", "?")
    decision = interrupt(
        {
            "thread_id": thread_id,
            "calls": [{"tool": call["name"], "args": call["args"]} for call in risky],
        }
    )
    if isinstance(decision, dict):
        approved = bool(decision.get("approve"))
    else:
        approved = bool(decision)
    return {"approved": approved}


def deny_node(state: RewindState) -> dict:
    last = state["messages"][-1]
    refusals = [
        ToolMessage(content=REFUSAL, tool_call_id=call["id"], name=call["name"])
        for call in getattr(last, "tool_calls", [])
    ]
    return {"messages": refusals, "refusals": state.get("refusals", 0) + 1}


def _after_agent(state: RewindState) -> str:
    return "gate" if getattr(state["messages"][-1], "tool_calls", None) else END


def _after_gate(state: RewindState) -> str:
    return "deny" if state.get("approved") is False else "tools"


def build_graph(checkpointer: BaseCheckpointSaver | None = None):
    graph = StateGraph(RewindState)
    graph.add_node("agent", agent_node)
    graph.add_node("gate", gate_node)
    graph.add_node("tools", ToolNode(TOOLS))
    graph.add_node("deny", deny_node)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", _after_agent, {"gate": "gate", END: END})
    graph.add_conditional_edges("gate", _after_gate, {"tools": "tools", "deny": "deny"})
    graph.add_edge("tools", "agent")
    graph.add_edge("deny", "agent")
    return graph.compile(checkpointer=checkpointer)
