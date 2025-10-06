from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, Literal, Dict

ProviderType = Literal["openai", "ollama"]


@dataclass
class Config:
    provider: ProviderType
    model: str
    temperature: float = 0.2
    max_tokens: Optional[int] = None
    openai_api_key: Optional[str] = None
    openai_base_url: Optional[str] = None
    ollama_host: str = "http://localhost:11434"
    memory_dir: str = os.path.expanduser("~/.ai_agent")
    session: str = "default"
    system_prompt: Optional[str] = None


def _get_env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, "").strip() or default)
    except ValueError:
        return default


def _get_env_int(name: str, default: Optional[int]) -> Optional[int]:
    val = os.getenv(name, "")
    if val.strip() == "":
        return default
    try:
        return int(val)
    except ValueError:
        return default


def load_config(overrides: Optional[Dict[str, Optional[str]]] = None) -> Config:
    overrides = overrides or {}

    env_provider = os.getenv("LLM_PROVIDER")
    provider = (overrides.get("provider") or env_provider or "").lower()

    openai_api_key = overrides.get("openai_api_key") or os.getenv("OPENAI_API_KEY")

    if provider not in ("openai", "ollama"):
        provider = "openai" if openai_api_key else "ollama"

    model = overrides.get("model") or os.getenv("LLM_MODEL")
    if not model:
        model = "gpt-4o-mini" if provider == "openai" else "llama3.1"

    temperature = _get_env_float("LLM_TEMPERATURE", 0.2)
    if "temperature" in overrides and overrides["temperature"] is not None:
        try:
            temperature = float(overrides["temperature"])
        except ValueError:
            pass

    max_tokens = _get_env_int("LLM_MAX_TOKENS", None)
    if "max_tokens" in overrides and overrides["max_tokens"] is not None:
        try:
            max_tokens = int(overrides["max_tokens"])
        except ValueError:
            pass

    cfg = Config(
        provider=provider,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        openai_api_key=openai_api_key,
        openai_base_url=overrides.get("openai_base_url") or os.getenv("OPENAI_BASE_URL"),
        ollama_host=overrides.get("ollama_host") or os.getenv("OLLAMA_HOST", "http://localhost:11434"),
        memory_dir=overrides.get("memory_dir") or os.getenv("AI_AGENT_MEMORY_DIR", os.path.expanduser("~/.ai_agent")),
        session=overrides.get("session") or os.getenv("AI_AGENT_SESSION", "default"),
        system_prompt=overrides.get("system_prompt") or os.getenv("AI_AGENT_SYSTEM_PROMPT") or None,
    )
    return cfg
