"""Tests run with no model and no network: the graph uses ScriptedChatModel."""

from __future__ import annotations

import os
import sqlite3
import sys
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_rewind.config import set_model  # noqa: E402
from agent_rewind.graph import build_graph  # noqa: E402
from agent_rewind.scripted import ScriptedChatModel, demo_script  # noqa: E402
from agent_rewind.trace import TraceWriter, read_trace  # noqa: E402


@pytest.fixture()
def workspace(tmp_path, monkeypatch):
    root = tmp_path / "ws"
    root.mkdir()
    (root / "hello.txt").write_text("hello world\n", encoding="utf-8")
    monkeypatch.setenv("REWIND_ROOT", str(root))
    monkeypatch.chdir(root)
    set_model(ScriptedChatModel(script=demo_script()))
    return root


def _open(tmp_path):
    connection = sqlite3.connect(tmp_path / "checkpoints.db", check_same_thread=False)
    return connection, SqliteSaver(connection)


def _config(thread_id, writer=None):
    return {
        "configurable": {"thread_id": thread_id},
        "callbacks": [writer] if writer else [],
        "recursion_limit": 40,
    }


def test_demo_completes_with_approval(workspace, tmp_path):
    connection, saver = _open(tmp_path)
    graph = build_graph(saver)
    config = _config("t-approve")

    state = graph.invoke({"messages": [HumanMessage("go")]}, config)
    assert state["__interrupt__"], "the write should have paused for approval"
    assert not (workspace / "notes.md").exists()

    state = graph.invoke(Command(resume={"approve": True}), config)
    connection.close()

    assert (workspace / "notes.md").read_text(encoding="utf-8").startswith("# demo")
    assert state["messages"][-1].content.startswith("Demo finished")


def test_refusal_blocks_the_write(workspace, tmp_path):
    connection, saver = _open(tmp_path)
    graph = build_graph(saver)
    config = _config("t-refuse")

    graph.invoke({"messages": [HumanMessage("go")]}, config)
    state = graph.invoke(Command(resume={"approve": False}), config)
    connection.close()

    assert not (workspace / "notes.md").exists()
    tool_messages = [m for m in state["messages"] if getattr(m, "name", None) == "write_file"]
    assert tool_messages and "Refused by the user" in tool_messages[0].content


def test_thread_resumes_after_the_process_dies(workspace, tmp_path):
    """The whole point: close the database mid-pause, reopen it, carry on."""
    connection, saver = _open(tmp_path)
    graph = build_graph(saver)
    config = _config("t-crash")
    graph.invoke({"messages": [HumanMessage("go")]}, config)
    connection.close()

    connection, saver = _open(tmp_path)
    graph = build_graph(saver)
    snapshot = graph.get_state(config)
    assert snapshot.next, "the thread should still be paused"
    assert snapshot.interrupts, "the approval question should have survived"

    state = graph.invoke(Command(resume={"approve": True}), config)
    connection.close()

    assert (workspace / "notes.md").exists()
    assert state["messages"][-1].content.startswith("Demo finished")


def test_paths_outside_the_workspace_are_refused(workspace, tmp_path):
    from agent_rewind.tools import read_file

    with pytest.raises(ValueError):
        read_file.invoke({"path": "../../etc/passwd"})


def test_trace_records_tool_calls_and_approvals(workspace, tmp_path):
    connection, saver = _open(tmp_path)
    graph = build_graph(saver)
    writer = TraceWriter(tmp_path / "trace.jsonl", "t-trace")
    config = _config("t-trace", writer)

    graph.invoke({"messages": [HumanMessage("go")]}, config)
    writer.log_decision(True, [{"tool": "write_file"}])
    graph.invoke(Command(resume={"approve": True}), config)
    connection.close()

    records = read_trace(tmp_path / "trace.jsonl", "t-trace")
    events = [record["event"] for record in records]
    assert "tool_start" in events and "tool_end" in events and "approval" in events


def test_history_has_one_checkpoint_per_step(workspace, tmp_path):
    connection, saver = _open(tmp_path)
    graph = build_graph(saver)
    config = _config("t-history")
    graph.invoke({"messages": [HumanMessage("go")]}, config)
    graph.invoke(Command(resume={"approve": True}), config)
    snapshots = list(graph.get_state_history(config))
    connection.close()

    assert len(snapshots) >= 4
    assert snapshots[-1].metadata.get("step") == -1 or snapshots[-1].metadata.get("step") == 0
