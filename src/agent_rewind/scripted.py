"""A scripted chat model: no network, no key, same graph.

This is what ``rewind demo`` and the tests use. It returns pre-written
AIMessages in order, so the loop, the gate, the checkpointer and the trace can
all be exercised without a model server.
"""

from __future__ import annotations

from typing import Any, Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class ScriptedChatModel(BaseChatModel):
    script: list[AIMessage]

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "ScriptedChatModel":
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        already = sum(1 for message in messages if isinstance(message, AIMessage))
        index = min(already, len(self.script) - 1)
        return ChatResult(generations=[ChatGeneration(message=self.script[index])])


def demo_script() -> list[AIMessage]:
    """Three steps: look around, write a file (needs approval), report."""
    return [
        AIMessage(
            content="",
            tool_calls=[{"name": "list_files", "args": {"path": "."}, "id": "call_list"}],
        ),
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "write_file",
                    "args": {
                        "path": "notes.md",
                        "content": "# demo\n\nWritten by agent-rewind after a human said yes.\n",
                    },
                    "id": "call_write",
                }
            ],
        ),
        AIMessage(content="Demo finished. notes.md exists only if the write was approved."),
    ]
