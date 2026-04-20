from __future__ import annotations

import base64
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from google_auth_oauthlib.flow import InstalledAppFlow

GMAIL_SCOPES = [
    "https://www.googleapis.com/auth/gmail.modify",
]


@dataclass
class GmailConfig:
    credentials_file: Optional[str]
    token_file: str


class GmailClient:
    def __init__(self, memory_dir: str, credentials_file: Optional[str] = None, token_file: Optional[str] = None):
        google_dir = Path(memory_dir).expanduser() / "google"
        google_dir.mkdir(parents=True, exist_ok=True)
        self.credentials_file = credentials_file or str(google_dir / "credentials.json")
        self.token_file = token_file or str(google_dir / "token.json")
        self._creds: Optional[Credentials] = None
        self._service = None

    # ---- Auth ----
    def ensure_auth(self) -> None:
        creds: Optional[Credentials] = None
        if os.path.exists(self.token_file):
            creds = Credentials.from_authorized_user_file(self.token_file, GMAIL_SCOPES)
        # Refresh or obtain new token
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        if creds is None or not creds.valid:
            if not os.path.exists(self.credentials_file):
                raise FileNotFoundError(
                    f"Google OAuth client secrets not found at {self.credentials_file}. "
                    f"Provide it via --credentials-file or place it there."
                )
            flow = InstalledAppFlow.from_client_secrets_file(self.credentials_file, GMAIL_SCOPES)
            creds = flow.run_local_server(port=0)
        # Persist token
        Path(self.token_file).parent.mkdir(parents=True, exist_ok=True)
        with open(self.token_file, "w", encoding="utf-8") as token:
            token.write(creds.to_json())
        self._creds = creds
        self._service = build("gmail", "v1", credentials=creds, cache_discovery=False)

    def _service_or_auth(self):
        if self._service is None:
            self.ensure_auth()
        return self._service

    # ---- Labels ----
    def get_or_create_label(self, name: str) -> str:
        svc = self._service_or_auth()
        labels_resp = svc.users().labels().list(userId="me").execute()
        for label in labels_resp.get("labels", []):
            if label.get("name") == name:
                return label.get("id")
        body = {
            "name": name,
            "labelListVisibility": "labelShow",
            "messageListVisibility": "show",
        }
        created = svc.users().labels().create(userId="me", body=body).execute()
        return created.get("id")

    # ---- Messages ----
    def list_messages(self, q: Optional[str] = None, label_ids: Optional[List[str]] = None, max_results: int = 10) -> List[Dict[str, Any]]:
        svc = self._service_or_auth()
        resp = svc.users().messages().list(userId="me", q=q, labelIds=label_ids, maxResults=max_results).execute()
        messages = resp.get("messages", [])
        out: List[Dict[str, Any]] = []
        for m in messages:
            out.append(self.get_message(m["id"]))
        return out

    def get_message(self, message_id: str) -> Dict[str, Any]:
        svc = self._service_or_auth()
        msg = svc.users().messages().get(userId="me", id=message_id, format="full").execute()
        return msg

    # ---- Helpers ----
    @staticmethod
    def _extract_headers(payload: Dict[str, Any]) -> Dict[str, str]:
        headers_list = payload.get("headers", [])
        headers: Dict[str, str] = {}
        for h in headers_list:
            name = h.get("name")
            value = h.get("value")
            if name and value:
                headers[name.lower()] = value
        return headers

    @staticmethod
    def _decode_part_body(part: Dict[str, Any]) -> str:
        data = part.get("body", {}).get("data")
        if not data:
            return ""
        decoded = base64.urlsafe_b64decode(data.encode("utf-8")).decode("utf-8", errors="replace")
        return decoded

    @classmethod
    def extract_text_content(cls, payload: Dict[str, Any]) -> str:
        mime_type = payload.get("mimeType", "")
        if "parts" in payload:
            texts: List[str] = []
            for p in payload.get("parts", []):
                if p.get("mimeType", "").startswith("text/plain"):
                    texts.append(cls._decode_part_body(p))
                elif p.get("mimeType", "").startswith("multipart/"):
                    texts.append(cls.extract_text_content(p))
            if texts:
                return "\n".join([t for t in texts if t])
        # Fallback to body
        if mime_type.startswith("text/plain"):
            return cls._decode_part_body(payload)
        return ""

    def modify_labels(self, message_id: str, add_label_ids: Optional[List[str]] = None, remove_label_ids: Optional[List[str]] = None) -> None:
        svc = self._service_or_auth()
        body = {"addLabelIds": add_label_ids or [], "removeLabelIds": remove_label_ids or []}
        svc.users().messages().modify(userId="me", id=message_id, body=body).execute()

    def mark_as_read(self, message_id: str) -> None:
        self.modify_labels(message_id, remove_label_ids=["UNREAD"])

    # ---- Summarization ----
    @staticmethod
    def build_summary_prompt(subject: str, sender: str, snippet: str, body_text: str) -> List[Dict[str, str]]:
        system = (
            "Você é um assistente que resume emails de forma clara e objetiva. "
            "Retorne um resumo curto com: contexto, pontos principais, e próximos passos recomendados."
        )
        user = (
            f"Remetente: {sender}\n"
            f"Assunto: {subject}\n"
            f"Snippet: {snippet}\n\n"
            f"Corpo:\n{body_text}"
        )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

