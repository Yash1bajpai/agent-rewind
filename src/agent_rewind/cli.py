"""Command line interface.

    rewind run "summarise every .md file in this folder"
    rewind resume <thread-id>
    rewind threads
    rewind trace <thread-id>
    rewind history <thread-id>
    rewind demo
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import tempfile
import uuid
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from .config import build_model, set_model
from .graph import build_graph
from .trace import TraceWriter, read_trace

STATE_DIR = ".rewind"


def state_dir() -> Path:
    return Path(os.environ.get("REWIND_STATE", STATE_DIR)).resolve()


def db_path() -> Path:
    return state_dir() / "checkpoints.db"


def trace_path() -> Path:
    return state_dir() / "trace.jsonl"


def _open(args):
    """Open the checkpoint database and build the graph against it."""
    state_dir().mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path(), check_same_thread=False)
    saver = SqliteSaver(connection)
    graph = build_graph(saver)
    return connection, saver, graph


def _config(thread_id: str, writer: TraceWriter, max_steps: int) -> dict:
    return {
        "configurable": {"thread_id": thread_id},
        "callbacks": [writer],
        "recursion_limit": max_steps * 4,
    }


def _interrupts(state) -> tuple:
    return tuple(state.get("__interrupt__") or ())


def _policy(args):
    if getattr(args, "read_only", False):
        return lambda _value: False
    if getattr(args, "auto_approve", False):
        return lambda _value: True

    def ask(value) -> bool:
        print("\nApproval needed:")
        for call in value.get("calls", []):
            print(f"  {call['tool']}({json.dumps(call['args'])[:500]})")
        if not sys.stdin.isatty():
            print("  no terminal to answer on, refusing")
            return False
        try:
            answer = input("  run it? [y/N] ").strip().lower()
        except EOFError:
            return False
        return answer in {"y", "yes"}

    return ask


def _drive(graph, config, payload, policy, writer):
    state = graph.invoke(payload, config)
    while True:
        pending = _interrupts(state)
        if not pending:
            return state
        value = pending[0].value
        approve = policy(value)
        writer.log_decision(approve, value.get("calls"))
        state = graph.invoke(Command(resume={"approve": approve}), config)


def _print_reply(state) -> None:
    for message in reversed(state.get("messages", [])):
        if isinstance(message, AIMessage) and isinstance(message.content, str) and message.content.strip():
            print("\n" + message.content.strip())
            return
    print("\n(no reply)")


def _prepare_model(args) -> None:
    provider = getattr(args, "provider", None)
    if provider == "scripted" or os.environ.get("REWIND_PROVIDER") == "scripted":
        set_model(build_model(provider="scripted"))
    else:
        set_model(build_model(provider, getattr(args, "model", None), getattr(args, "base_url", None)))


def cmd_run(args) -> int:
    _prepare_model(args)
    thread_id = args.thread or f"run-{uuid.uuid4().hex[:8]}"
    writer = TraceWriter(trace_path(), thread_id)
    connection, _saver, graph = _open(args)
    config = _config(thread_id, writer, args.max_steps)
    provider = args.provider or os.environ.get("REWIND_PROVIDER") or "ollama"
    print(f"thread {thread_id}  (provider {provider})")
    try:
        state = _drive(
            graph,
            config,
            {"messages": [HumanMessage(args.task)]},
            _policy(args),
            writer,
        )
    except KeyboardInterrupt:
        print(f"\nstopped. the run is saved; continue with: rewind resume {thread_id}")
        return 130
    finally:
        connection.close()
    _print_reply(state)
    return 0


def cmd_resume(args) -> int:
    _prepare_model(args)
    writer = TraceWriter(trace_path(), args.thread)
    connection, _saver, graph = _open(args)
    config = _config(args.thread, writer, args.max_steps)
    try:
        snapshot = graph.get_state(config)
        if not snapshot.values:
            print(f"no thread {args.thread} in {db_path()}")
            return 1

        interrupts = tuple(getattr(snapshot, "interrupts", ()) or ())
        if interrupts:
            print(f"thread {args.thread} is waiting on an approval")
            value = interrupts[0].value
            approve = _policy(args)(value)
            writer.log_decision(approve, value.get("calls"))
            state = _drive(
                graph, config, Command(resume={"approve": approve}), _policy(args), writer
            )
        elif snapshot.next:
            print("thread was mid-step; continuing from the last checkpoint")
            state = _drive(graph, config, None, _policy(args), writer)
        else:
            print("thread already finished")
            _print_reply(snapshot.values if isinstance(snapshot.values, dict) else {})
            return 0
    except KeyboardInterrupt:
        print(f"\nstopped. the run is saved; continue with: rewind resume {args.thread}")
        return 130
    finally:
        connection.close()
    _print_reply(state)
    return 0


def cmd_threads(args) -> int:
    connection, saver, graph = _open(args)
    try:
        # Materialise first: iterating the saver's cursor while querying the
        # same SQLite connection for state deadlocks.
        checkpoints = list(saver.list(None))
        seen: dict[str, dict] = {}
        for checkpoint in checkpoints:
            thread_id = checkpoint.config["configurable"]["thread_id"]
            if thread_id in seen:
                continue
            snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
            messages = snapshot.values.get("messages", [])
            last = ""
            for message in reversed(messages):
                if isinstance(message, AIMessage) and isinstance(message.content, str) and message.content.strip():
                    last = message.content.strip().splitlines()[0][:60]
                    break
            seen[thread_id] = {
                "step": checkpoint.metadata.get("step"),
                "messages": len(messages),
                "pending": bool(snapshot.next),
                "last": last,
            }
    finally:
        connection.close()

    if not seen:
        print(f"no threads in {db_path()}")
        return 0
    for thread_id, info in seen.items():
        flag = "paused" if info["pending"] else "done  "
        print(f"{thread_id}  {flag}  step {info['step']:>3}  {info['messages']:>3} msgs  {info['last']}")
    return 0


def cmd_trace(args) -> int:
    records = read_trace(trace_path(), args.thread)
    if not records:
        print(f"no trace records for {args.thread} in {trace_path()}")
        return 0
    for record in records:
        event = record.get("event", "?")
        if event == "approval":
            print(f"{record['ts']}  approval   approve={record.get('approve')}")
        elif event == "tool_start":
            print(f"{record['ts']}  tool_start {record.get('tool')}  {json.dumps(record.get('input'))[:300]}")
        elif event == "tool_end":
            print(f"{record['ts']}  tool_end   {str(record.get('output'))[:300]}")
        else:
            print(f"{record['ts']}  {event:<10} {json.dumps({k: v for k, v in record.items() if k not in {'ts', 'thread', 'event'}})[:300]}")
    return 0


def cmd_history(args) -> int:
    connection, _saver, graph = _open(args)
    try:
        config = {"configurable": {"thread_id": args.thread}}
        rows = list(graph.get_state_history(config))
    finally:
        connection.close()
    if not rows:
        print(f"no checkpoints for {args.thread}")
        return 0
    for snapshot in rows:
        step = snapshot.metadata.get("step")
        next_node = ",".join(snapshot.next) or "end"
        messages = snapshot.values.get("messages", []) if isinstance(snapshot.values, dict) else []
        print(f"step {step:>3}  next={next_node:<12} messages={len(messages)}")
    return 0


def cmd_demo(args) -> int:
    workspace = tempfile.mkdtemp(prefix="rewind-demo-")
    os.environ["REWIND_ROOT"] = workspace
    (Path(workspace) / "todo.txt").write_text("buy milk\nfix the resume\n", encoding="utf-8")
    set_model(build_model(provider="scripted"))
    thread_id = f"demo-{uuid.uuid4().hex[:6]}"
    writer = TraceWriter(trace_path(), thread_id)
    connection, _saver, graph = _open(args)
    config = _config(thread_id, writer, args.max_steps)
    print(f"thread {thread_id}  workspace {workspace}")
    try:
        state = _drive(
            graph,
            config,
            {"messages": [HumanMessage("look around, then write notes.md")]},
            _policy(args),
            writer,
        )
    except KeyboardInterrupt:
        print(f"\nstopped. the run is saved; continue with: rewind resume {thread_id} --provider scripted")
        return 130
    finally:
        connection.close()
    _print_reply(state)
    print(f"\nfiles in the demo workspace: {sorted(os.listdir(workspace))}")
    print(f"trace: rewind trace {thread_id}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rewind", description="A LangGraph CLI agent that survives Ctrl-C.")
    sub = parser.add_subparsers(dest="command", required=True)

    def model_flags(p: argparse.ArgumentParser) -> None:
        p.add_argument("--provider", help="ollama (default), groq, openrouter, openai, scripted")
        p.add_argument("--model", help="model name for the provider")
        p.add_argument("--base-url", help="OpenAI-compatible base URL")
        p.add_argument("--max-steps", type=int, default=12, help="model turns before the run stops")

    run = sub.add_parser("run", help="start a run")
    run.add_argument("task", help="what the agent should do")
    run.add_argument("--thread", help="thread id to write into (default: new)")
    run.add_argument("--auto-approve", action="store_true", help="answer yes to every approval")
    run.add_argument("--read-only", action="store_true", help="answer no to every approval")
    model_flags(run)
    run.set_defaults(func=cmd_run)

    resume = sub.add_parser("resume", help="continue a thread after a crash or a pause")
    resume.add_argument("thread")
    resume.add_argument("--auto-approve", action="store_true")
    resume.add_argument("--read-only", action="store_true")
    model_flags(resume)
    resume.set_defaults(func=cmd_resume)

    threads = sub.add_parser("threads", help="list threads in the checkpoint database")
    threads.set_defaults(func=cmd_threads)

    trace = sub.add_parser("trace", help="print the tool trace for a thread")
    trace.add_argument("thread")
    trace.set_defaults(func=cmd_trace)

    history = sub.add_parser("history", help="print every checkpoint of a thread")
    history.add_argument("thread")
    history.set_defaults(func=cmd_history)

    demo = sub.add_parser("demo", help="run the scripted demo with no model and no key")
    demo.add_argument("--auto-approve", action="store_true")
    demo.add_argument("--read-only", action="store_true")
    demo.add_argument("--max-steps", type=int, default=12)
    demo.set_defaults(func=cmd_demo)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except Exception as error:  # noqa: BLE001 - the CLI should not dump a traceback
        if os.environ.get("REWIND_DEBUG"):
            raise
        message = str(error).splitlines()[0] if str(error) else ""
        print(f"error: {type(error).__name__}: {message}", file=sys.stderr)
        print(
            "hint: is the model server running? default is a local Ollama at "
            "http://localhost:11434/v1; use --provider groq|openrouter|openai|scripted, "
            "or REWIND_DEBUG=1 for the full traceback",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
