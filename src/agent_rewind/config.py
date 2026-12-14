"""Model configuration.

Any OpenAI-compatible endpoint works. The default is a local Ollama server,
so a fresh clone needs no paid key to run.
"""

from __future__ import annotations

import os

from langchain_core.language_models import BaseChatModel

# provider -> (base_url, default model, env var holding the key)
PROVIDERS: dict[str, tuple[str, str, str]] = {
    "ollama": ("http://localhost:11434/v1", "qwen2.5:7b", "OLLAMA_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "openai/gpt-oss-120b", "GROQ_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "openrouter/auto", "OPENROUTER_API_KEY"),
    "openai": ("https://api.openai.com/v1", "gpt-4.1-mini", "OPENAI_API_KEY"),
}

_model: BaseChatModel | None = None


def build_model(
    provider: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
) -> BaseChatModel:
    """Build the chat model from flags, then environment, then defaults."""
    provider = (provider or os.environ.get("REWIND_PROVIDER") or "ollama").lower()

    if provider == "scripted":
        from .scripted import ScriptedChatModel, demo_script

        return ScriptedChatModel(script=demo_script())

    if provider not in PROVIDERS:
        raise SystemExit(
            f"unknown provider {provider!r}; pick one of {', '.join(PROVIDERS)} or 'scripted'"
        )

    default_base, default_model, key_env = PROVIDERS[provider]
    resolved_base = base_url or os.environ.get("REWIND_BASE_URL") or default_base
    resolved_model = model or os.environ.get("REWIND_MODEL") or default_model
    api_key = os.environ.get("REWIND_API_KEY") or os.environ.get(key_env) or ""

    if provider != "ollama" and not api_key:
        raise SystemExit(
            f"{provider} needs an API key: set {key_env} or REWIND_API_KEY, "
            "or use --provider ollama for a local model"
        )

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=resolved_model,
        base_url=resolved_base,
        api_key=api_key or "ollama",
        temperature=0.0,
        timeout=120,
        max_retries=2,
    )


def set_model(model: BaseChatModel) -> None:
    global _model
    _model = model


def get_model() -> BaseChatModel:
    global _model
    if _model is None:
        _model = build_model()
    return _model
