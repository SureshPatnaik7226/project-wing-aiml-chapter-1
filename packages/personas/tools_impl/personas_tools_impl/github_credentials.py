"""GitHub App / Bot & per-user PAT credential storage for github_pr (Issue #15).

Owner: C4

Provides safe token resolution:
1. Per-user encrypted/encoded personal GitHub PAT linked to ``canonical_user_id``.
2. Server-level ``GITHUB_TOKEN`` / ``GITHUB_APP_TOKEN`` environment variables.
Never logs or exposes raw token values.
"""

from __future__ import annotations

import base64
import hashlib
import os
from pathlib import Path
from typing import Dict, Optional

import yaml
from filelock import FileLock


def _derive_key_bytes(secret_key: str) -> bytes:
    return hashlib.sha256(secret_key.encode("utf-8")).digest()


def _xor_cipher(data: bytes, key: bytes) -> bytes:
    return bytes(b ^ key[i % len(key)] for i, b in enumerate(data))


class GitHubCredentialStore:
    """Encrypted YAML store mapping ``canonical_user_id -> GitHub PAT``.

    Falls back to ``GITHUB_TOKEN`` or ``GITHUB_APP_TOKEN`` environment variables
    when no per-user token is linked.
    """

    def __init__(
        self,
        store_path: str | Path = "config/github_credentials.yaml",
        encryption_key: Optional[str] = None,
    ) -> None:
        self._path = Path(store_path)
        self._lock = FileLock(str(self._path) + ".lock")
        key_str = (
            encryption_key
            if encryption_key is not None
            else (os.getenv("GITHUB_CREDENTIAL_KEY") or "local-dev-credential-key")
        )
        self._key = _derive_key_bytes(key_str)

    def _encrypt(self, token: str) -> str:
        raw = token.encode("utf-8")
        cipher = _xor_cipher(raw, self._key)
        return base64.urlsafe_b64encode(cipher).decode("ascii")

    def _decrypt(self, encoded: str) -> str:
        cipher = base64.urlsafe_b64decode(encoded.encode("ascii"))
        return _xor_cipher(cipher, self._key).decode("utf-8")

    def _load_unlocked(self) -> Dict[str, str]:
        if not self._path.exists():
            return {}
        content = self._path.read_text(encoding="utf-8")
        if not content.strip():
            return {}
        data = yaml.safe_load(content)
        if not isinstance(data, dict):
            return {}
        creds = data.get("credentials", {})
        if not isinstance(creds, dict):
            return {}
        return {str(k): str(v) for k, v in creds.items()}

    def _save_unlocked(self, creds: Dict[str, str]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        dumped = yaml.safe_dump({"credentials": creds}, sort_keys=True)
        self._path.write_text(dumped, encoding="utf-8")

    def link_token(self, canonical_user_id: str, token: str) -> None:
        """Encrypt and persist a personal GitHub PAT for *canonical_user_id*."""
        clean_user = canonical_user_id.strip()
        clean_token = token.strip()
        if not clean_user:
            raise ValueError("canonical_user_id must not be empty.")
        if not clean_token:
            raise ValueError("GitHub token must not be empty.")
        with self._lock:
            creds = self._load_unlocked()
            creds[clean_user] = self._encrypt(clean_token)
            self._save_unlocked(creds)

    def revoke_token(self, canonical_user_id: str) -> bool:
        """Remove a stored PAT for *canonical_user_id*. Returns True if removed."""
        with self._lock:
            creds = self._load_unlocked()
            if canonical_user_id not in creds:
                return False
            del creds[canonical_user_id]
            self._save_unlocked(creds)
            return True

    def get_user_token(self, canonical_user_id: str) -> Optional[str]:
        """Return decrypted PAT for *canonical_user_id*, or None if not linked."""
        with self._lock:
            creds = self._load_unlocked()
            encoded = creds.get(canonical_user_id)
            if not encoded:
                return None
            return self._decrypt(encoded)

    def resolve_token(self, canonical_user_id: Optional[str] = None) -> Optional[str]:
        """Resolve per-user PAT first, then server-level GITHUB_TOKEN / GITHUB_APP_TOKEN."""
        if canonical_user_id:
            user_tok = self.get_user_token(canonical_user_id)
            if user_tok:
                return user_tok
        return os.getenv("GITHUB_TOKEN") or os.getenv("GITHUB_APP_TOKEN") or None
