"""Redis-backed session state management implementation.

Owner: B3
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import redis.asyncio
from contracts.models import SessionState
from redis.exceptions import RedisError, WatchError


class RedisSessionManager:
    """Redis-backed implementation of SessionManager for distributed conversational state."""

    def __init__(
        self,
        url: str = "redis://localhost:6379",
        ttl_seconds: int = 86400,
        key_prefix: str = "session:",
    ) -> None:
        """Initialize Redis session manager.

        Args:
            url: Redis connection URL (must start with redis:// or rediss://).
            ttl_seconds: Session expiration time-to-live in seconds.
            key_prefix: Prefix used for all session keys in Redis.

        Raises:
            ValueError: If URL does not start with redis:// or rediss://.
        """
        if not (url.startswith("redis://") or url.startswith("rediss://")):
            raise ValueError(
                f"Invalid Redis URL '{url}'. Must start with 'redis://' or 'rediss://'"
            )
        self._url = url
        self._ttl = ttl_seconds
        self._prefix = key_prefix
        self._client: redis.asyncio.Redis = redis.asyncio.Redis.from_url(url)

    def _create_default_session(self, session_id: str) -> Dict[str, Any]:
        """Create initial state dict for a new session."""
        return {
            "session_id": session_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "history": [],
            "active_persona": None,
            "metadata": {},
        }

    async def get_session(self, session_id: str) -> SessionState:
        """Fetch session state by session ID, creating a default session if missing."""
        key = f"{self._prefix}{session_id}"
        try:
            raw = await self._client.get(key)
            if raw is None:
                data = self._create_default_session(session_id)
                await self._client.set(key, json.dumps(data), ex=self._ttl)
            else:
                data = json.loads(raw)
            return SessionState(
                session_id=session_id,
                history=list(data.get("history", [])),
                active_persona=data.get("active_persona"),
                metadata=dict(data.get("metadata", {})),
            )
        except RedisError as e:
            raise RuntimeError(f"Redis error while getting session '{session_id}': {e}") from e

    async def update_session(self, session_id: str, updates: Dict[str, Any]) -> None:
        """Update session key-values with metadata merge in a transaction."""
        key = f"{self._prefix}{session_id}"
        max_retries = 3
        for attempt in range(max_retries):
            try:
                async with self._client.pipeline(transaction=True) as pipe:
                    await pipe.watch(key)
                    raw = await pipe.get(key)
                    if raw is None:
                        data = self._create_default_session(session_id)
                    else:
                        data = json.loads(raw)

                    if "metadata" in updates and isinstance(updates["metadata"], dict):
                        data.setdefault("metadata", {}).update(updates["metadata"])
                    for k, v in updates.items():
                        if k != "metadata":
                            data[k] = v

                    pipe.multi()
                    pipe.set(key, json.dumps(data), ex=self._ttl)
                    await pipe.execute()
                    return
            except WatchError as e:
                if attempt == max_retries - 1:
                    raise RuntimeError(
                        f"Failed to update session '{session_id}' after {max_retries} attempts due to WatchError"
                    ) from e
                continue
            except RedisError as e:
                raise RuntimeError(f"Redis error while updating session '{session_id}': {e}") from e

    async def append_turn(
        self,
        session_id: str,
        user_text: str,
        persona: str,
        reply_text: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Append an interaction turn to the session history in a transaction."""
        key = f"{self._prefix}{session_id}"
        max_retries = 3
        for attempt in range(max_retries):
            try:
                async with self._client.pipeline(transaction=True) as pipe:
                    await pipe.watch(key)
                    raw = await pipe.get(key)
                    if raw is None:
                        data = self._create_default_session(session_id)
                    else:
                        data = json.loads(raw)

                    data["active_persona"] = persona
                    history: List[Dict[str, Any]] = data.setdefault("history", [])
                    history.append(
                        {
                            "user_text": user_text,
                            "persona": persona,
                            "reply_text": reply_text,
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                            "metadata": metadata or {},
                        }
                    )

                    pipe.multi()
                    pipe.set(key, json.dumps(data), ex=self._ttl)
                    await pipe.execute()
                    return
            except WatchError as e:
                if attempt == max_retries - 1:
                    raise RuntimeError(
                        f"Failed to append turn to session '{session_id}' after {max_retries} attempts due to WatchError"
                    ) from e
                continue
            except RedisError as e:
                raise RuntimeError(
                    f"Redis error while appending turn to session '{session_id}': {e}"
                ) from e

    async def delete_session(self, session_id: str) -> None:
        """Delete a session from Redis, forcing a fresh state on next access."""
        key = f"{self._prefix}{session_id}"
        try:
            await self._client.delete(key)
        except RedisError as e:
            raise RuntimeError(f"Redis error while deleting session '{session_id}': {e}") from e

    async def close(self) -> None:
        """Close the underlying Redis client connection."""
        if hasattr(self, "_client") and self._client is not None:
            await self._client.aclose()
