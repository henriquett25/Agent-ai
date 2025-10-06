from __future__ import annotations

import sys
from typing import Optional, List, Dict

import click

from .config import load_config, Config
from .llm import OpenAIChatClient, OllamaChatClient
from .memory import ConversationMemory


def _make_client(cfg: Config):
    if cfg.provider == "openai":
        if not cfg.openai_api_key:
            raise click.ClickException("OPENAI_API_KEY is required when provider=openai")
        return OpenAIChatClient(api_key=cfg.openai_api_key, model=cfg.model, base_url=cfg.openai_base_url)
    elif cfg.provider == "ollama":
        return OllamaChatClient(host=cfg.ollama_host, model=cfg.model)
    else:
        raise click.ClickException(f"Unsupported provider: {cfg.provider}")


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(package_name="ai-agent")
def main():
    """AI Agent CLI with provider-agnostic LLM support (OpenAI or Ollama)."""


def _common_options(f):
    f = click.option("--provider", type=click.Choice(["openai", "ollama"], case_sensitive=False), help="LLM provider")(f)
    f = click.option("--model", type=str, help="Model name to use")(f)
    f = click.option("--temperature", type=float, help="Sampling temperature")(f)
    f = click.option("--max-tokens", type=int, help="Max tokens to generate")(f)
    f = click.option("--openai-api-key", type=str, envvar="OPENAI_API_KEY", help="OpenAI API key")(f)
    f = click.option("--openai-base-url", type=str, envvar="OPENAI_BASE_URL", help="OpenAI base URL")(f)
    f = click.option("--ollama-host", type=str, envvar="OLLAMA_HOST", help="Ollama host URL")(f)
    f = click.option("--session", type=str, help="Conversation session id")(f)
    f = click.option("--memory-dir", type=str, help="Directory for persisted memory")(f)
    f = click.option("--system-prompt", type=str, help="Optional system prompt")(f)
    return f


@main.command()
@_common_options
@click.option("--message", "-m", type=str, required=True, help="Prompt to send")
def ask(**kwargs):
    """Send a single-turn prompt and print the response."""
    cfg = load_config(kwargs)
    memory = ConversationMemory(cfg.memory_dir, cfg.session)
    messages: List[Dict[str, str]] = memory.build_prompt_messages(cfg.system_prompt)
    messages.append({"role": "user", "content": kwargs["message"]})
    client = _make_client(cfg)
    reply = client.generate(messages, temperature=cfg.temperature, max_tokens=cfg.max_tokens)
    click.echo(reply)
    memory.append_message("user", kwargs["message"])
    memory.append_message("assistant", reply)


@main.command()
@_common_options
def chat(**kwargs):
    """Start an interactive chat REPL."""
    cfg = load_config(kwargs)
    memory = ConversationMemory(cfg.memory_dir, cfg.session)
    client = _make_client(cfg)
    click.echo("AI Agent REPL. Type 'exit' or 'quit' to leave.")
    messages: List[Dict[str, str]] = memory.build_prompt_messages(cfg.system_prompt)

    while True:
        try:
            user_input = input("> ").strip()
        except (KeyboardInterrupt, EOFError):
            click.echo("\nBye.")
            sys.exit(0)

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            click.echo("Bye.")
            return

        messages.append({"role": "user", "content": user_input})
        memory.append_message("user", user_input)
        try:
            reply = client.generate(messages, temperature=cfg.temperature, max_tokens=cfg.max_tokens)
        except Exception as e:
            raise click.ClickException(str(e))
        click.echo(reply)
        messages.append({"role": "assistant", "content": reply})
        memory.append_message("assistant", reply)
