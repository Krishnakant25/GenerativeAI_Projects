"""Build the set of live providers from the environment.

A provider is registered only if its credentials are present, so the gateway runs with
whatever subset of free tiers you've configured. Ollama needs no key and is always
registered (it may still fail at call time if the daemon is down — that's a normal
fallback event, not a config error).
"""

from __future__ import annotations

import os

from gateway.providers.base import Provider
from gateway.providers.gemini import GeminiProvider
from gateway.providers.ollama import OllamaProvider
from gateway.providers.openai_compat import OpenAICompatProvider

_GROQ_BASE = "https://api.groq.com/openai/v1"
_OPENROUTER_BASE = "https://openrouter.ai/api/v1"


def build_default_registry(env: dict[str, str] | None = None) -> dict[str, Provider]:
    env = env if env is not None else dict(os.environ)
    registry: dict[str, Provider] = {}

    if env.get("GROQ_API_KEY"):
        registry["groq"] = OpenAICompatProvider("groq", _GROQ_BASE, env["GROQ_API_KEY"])
    if env.get("OPENROUTER_API_KEY"):
        registry["openrouter"] = OpenAICompatProvider(
            "openrouter", _OPENROUTER_BASE, env["OPENROUTER_API_KEY"]
        )
    if env.get("GEMINI_API_KEY"):
        registry["gemini"] = GeminiProvider(env["GEMINI_API_KEY"])

    registry["ollama"] = OllamaProvider(
        env.get("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    return registry
