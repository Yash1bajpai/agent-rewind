# agent-rewind

A small LangGraph CLI agent built around one idea: **the run is durable.**

Every step is checkpointed to SQLite as it happens. Kill the process mid-task, close the laptop, come back tomorrow, and `rewind resume <thread-id>` carries on from the exact step it stopped on - including a question it was waiting to ask you.

```
$ rewind demo
thread demo-4332d2  workspace /tmp/rewind-demo-eqnwm2q2

Approval needed:
  write_file({"path": "notes.md", "content": "# demo\n\nWritten by agent-rewind after a human said yes.\n"})

^C
stopped. the run is saved; continue with: rewind resume demo-4332d2 --provider scripted

$ rewind threads
demo-4332d2  paused  step   4    4 msgs

$ rewind resume demo-4332d2 --provider scripted
thread demo-4332d2 is waiting on an approval
  run it? [y/N] y

Demo finished. notes.md exists only if the write was approved.
```

## What makes it more than the tutorial loop

- **Resumable runs.** `SqliteSaver` checkpoints every node. The approval question is part of the checkpointed state, so a `Ctrl-C` at the prompt does not lose the pending tool call - the next process picks it up.
- **Approval gate on anything that writes.** `write_file` and `run_python` pause the graph with `interrupt()` and wait for a yes. `--read-only` turns the agent into a pure read/answer mode without touching the code.
- **Replayable trace.** Every tool call, its arguments and its result go to `.rewind/trace.jsonl`. `rewind trace <thread>` shows what actually ran, in order, separate from what the model said.
- **Six tools, one workspace jail.** Every path resolves inside `REWIND_ROOT`; `../../etc/passwd` is refused before the tool runs.
- **No key needed to see it work.** `rewind demo` runs the whole graph - tools, gate, checkpoint, trace - against a scripted model, offline.

## Quickstart

No model, no key, nothing to install beyond the package:

```bash
pip install -e .
rewind demo            # scripted run in a throwaway folder, asks before writing
rewind threads         # the thread is in the checkpoint database
rewind history <id>    # every checkpoint, step by step
rewind trace <id>      # every tool call, in order
```

With a local model (free, no key). [Ollama](https://ollama.com) serving any tool-calling model:

```bash
ollama pull qwen2.5:7b
rewind run "read every .md file here and summarise the project in 5 lines"
```

With a hosted OpenAI-compatible API:

```bash
export GROQ_API_KEY=...            # or OPENROUTER_API_KEY / OPENAI_API_KEY
rewind run "List the files in this folder, then read todo.txt and tell me how many lines it has." --provider groq
```

```
thread run-d63b9bfa  (provider groq)

The file **todo.txt** contains **3 lines**.
```

Any OpenAI-compatible server works through `--base-url` + `--model`, including llama.cpp and vLLM.

## Commands

| Command | What it does |
| --- | --- |
| `rewind run "<task>"` | Start a thread. Prints its id. |
| `rewind resume <id>` | Continue a thread that crashed, was killed, or is waiting on approval. |
| `rewind threads` | Every thread in `.rewind/checkpoints.db`, with step count and last answer. |
| `rewind history <id>` | Every checkpoint of one thread: step number, next node, message count. |
| `rewind trace <id>` | The JSONL tool trace: calls, arguments, results, approvals. |
| `rewind demo` | Scripted end-to-end run with no model and no key. |

Flags on `run` and `resume`: `--provider`, `--model`, `--base-url`, `--thread`, `--auto-approve`, `--read-only`, `--max-steps`.

Environment: `REWIND_PROVIDER`, `REWIND_MODEL`, `REWIND_BASE_URL`, `REWIND_API_KEY`, `REWIND_ROOT` (workspace the tools are jailed to), `REWIND_STATE` (where checkpoints and the trace live, default `.rewind`).

## The graph

```
START -> agent -> (tool calls?) -> gate -> (approved?) -> tools -> agent
                      |                      |
                      +--------------------> END
                                             +-> deny -> agent
```

- `agent` calls the model with the six tools bound.
- `gate` calls `interrupt()` if any pending call is in `APPROVAL_REQUIRED`, and records the answer in state.
- `tools` is LangGraph's `ToolNode`. `deny` answers the pending calls with a refusal the model can read and react to.

## Tools

| Tool | Changes something | What it does |
| --- | --- | --- |
| `list_files` | no | List a directory in the workspace |
| `read_file` | no | Read a text file (binary refused, output truncated) |
| `search_text` | no | Regex search across the workspace |
| `fetch_url` | no | GET an http(s) URL |
| `write_file` | **yes** | Create or overwrite a file |
| `run_python` | **yes** | Run a short Python snippet in the workspace |

## Crash test

The interesting property is that a run survives the process, not just a pause:

```
$ rewind demo                       # pauses at the approval prompt; the terminal is closed
stopped. the run is saved; continue with: rewind resume demo-4332d2 --provider scripted

$ rewind threads
demo-4332d2  paused  step   4    4 msgs

$ rewind resume demo-4332d2 --provider scripted
thread demo-4332d2 is waiting on an approval
  run it? [y/N] y
```

`tests/test_rewind.py::test_thread_resumes_after_the_process_dies` does exactly this in CI: it pauses a run, closes the SQLite connection, opens a new one, and finishes the run.

## Tests

```bash
pip install -e ".[dev]"
pytest -q
```

Six tests, all offline: the graph runs against a scripted chat model, so there is no API key and no network in CI. They cover the approval path, the refusal path, path jailing, the trace, checkpoint history, and the cross-process resume.

## Limits

- One agent, no subagents, no streaming output.
- `run_python` is not a security sandbox. The approval gate is the boundary; if you need real isolation, run the whole thing in a container.
- Tools are jailed by path, not by OS permissions.
- Tested on Linux and in GitHub Actions on Python 3.10-3.12. Windows is untested.
- SQLite checkpoints are for one local user, not concurrent writers.

## Background

Built on LangGraph, after completing LangChain Academy's *Introduction to LangChain*. The point was to write the loop by hand - nodes, conditional edges, `interrupt`, a real checkpointer - rather than copy `create_react_agent`, so every part of it can be explained and changed.

MIT licensed.
