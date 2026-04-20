from __future__ import annotations

from typing import List, Dict, Optional, Protocol, Any

Message = Dict[str, str]


class LLMClient(Protocol):
    def generate(self, messages: List[Message], temperature: float = 0.2, max_tokens: Optional[int] = None) -> str:  # noqa: E501
        ...


class OpenAIChatClient:
    def __init__(self, api_key: str, model: str, base_url: Optional[str] = None):
        from openai import OpenAI

        kwargs: Dict[str, Any] = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self.client = OpenAI(**kwargs)
        self.model = model

    def generate(self, messages: List[Message], temperature: float = 0.2, max_tokens: Optional[int] = None) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        choice = response.choices[0].message
        content = (choice.content or "").strip()
        return content


class OllamaChatClient:
    def __init__(self, host: str, model: str):
        self.host = host.rstrip("/")
        self.model = model

    def generate(self, messages: List[Message], temperature: float = 0.2, max_tokens: Optional[int] = None) -> str:
        import requests

        url = f"{self.host}/api/chat"
        options: Dict[str, Any] = {"temperature": temperature}
        if max_tokens is not None:
            options["num_predict"] = max_tokens
        payload = {"model": self.model, "messages": messages, "stream": False, "options": options}
        r = requests.post(url, json=payload, timeout=600)
        r.raise_for_status()
        data = r.json()
        message = data.get("message") or {}
        content = message.get("content") or data.get("response") or ""
        return str(content).strip()
