from __future__ import annotations

from typing import List, Dict, Optional
from pathlib import Path
import json
from datetime import datetime, timezone

Message = Dict[str, str]


class ConversationMemory:
    def __init__(self, memory_dir: str, session: str) -> None:
        self.root_dir = Path(memory_dir).expanduser()
        self.sessions_dir = self.root_dir / "sessions"
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self.file_path = self.sessions_dir / f"{session}.jsonl"

    def load_messages(self, max_messages: Optional[int] = 50) -> List[Message]:
        if not self.file_path.exists():
            return []
        messages: List[Message] = []
        with self.file_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    role = record.get("role")
                    content = record.get("content")
                    if role and content:
                        messages.append({"role": role, "content": content})
                except json.JSONDecodeError:
                    continue
        if max_messages is not None and len(messages) > max_messages:
            messages = messages[-max_messages:]
        return messages

    def append_message(self, role: str, content: str) -> None:
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "role": role,
            "content": content,
        }
        with self.file_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def build_prompt_messages(self, system_prompt: Optional[str], max_messages: Optional[int] = 50) -> List[Message]:
        messages: List[Message] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.extend(self.load_messages(max_messages=max_messages))
        return messages
