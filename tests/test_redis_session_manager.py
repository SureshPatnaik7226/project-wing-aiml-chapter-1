"""Tests for RedisSessionManager using fakeredis."""

from __future__ import annotations

import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import fakeredis.aioredis
import pytest
import redis
from contracts.models import SessionState
from routing_session.manager import SessionManagerRegistry
from routing_session.redis_manager import RedisSessionManager


async def _make_manager(ttl: int = 86400) -> RedisSessionManager:
    """Helper to construct RedisSessionManager backed by FakeRedis without real network connections."""
    mgr = RedisSessionManager.__new__(RedisSessionManager)
    mgr._client = fakeredis.aioredis.FakeRedis()
    mgr._ttl = ttl
    mgr._prefix = "session:"
    return mgr


@pytest.mark.asyncio
class TestRedisSessionManagerGetSession:
    """Tests for get_session behavior."""

    async def test_creates_default_session_for_missing_id(self) -> None:
        mgr = await _make_manager()
        session = await mgr.get_session("sess-missing")

        assert isinstance(session, SessionState)
        assert session.session_id == "sess-missing"
        assert session.history == []
        assert session.active_persona is None
        assert session.metadata == {}

        # Verify Redis key was created with default payload
        raw = await mgr._client.get("session:sess-missing")
        assert raw is not None
        stored = json.loads(raw)
        assert stored["session_id"] == "sess-missing"
        assert stored["history"] == []
        assert stored["active_persona"] is None
        assert stored["metadata"] == {}
        assert "created_at" in stored

    async def test_returns_existing_session_state(self) -> None:
        mgr = await _make_manager()
        existing_data = {
            "session_id": "sess-existing",
            "created_at": "2026-01-01T00:00:00+00:00",
            "history": [
                {
                    "user_text": "hello",
                    "persona": "coder",
                    "reply_text": "world",
                    "timestamp": "2026-01-01T00:01:00+00:00",
                    "metadata": {"step": 1},
                }
            ],
            "active_persona": "coder",
            "metadata": {"user": "alice"},
        }
        await mgr._client.set("session:sess-existing", json.dumps(existing_data))

        session = await mgr.get_session("sess-existing")
        assert session.session_id == "sess-existing"
        assert len(session.history) == 1
        assert session.history[0]["user_text"] == "hello"
        assert session.active_persona == "coder"
        assert session.metadata == {"user": "alice"}


@pytest.mark.asyncio
class TestRedisSessionManagerUpdateSession:
    """Tests for update_session functionality and metadata merge semantics."""

    async def test_update_session_merges_metadata(self) -> None:
        mgr = await _make_manager()
        await mgr.get_session("sess-merge")
        await mgr.update_session("sess-merge", {"metadata": {"env": "prod", "lang": "en"}})
        await mgr.update_session("sess-merge", {"metadata": {"lang": "fr", "theme": "dark"}})

        session = await mgr.get_session("sess-merge")
        assert session.metadata == {"env": "prod", "lang": "fr", "theme": "dark"}

    async def test_update_session_sets_other_keys(self) -> None:
        mgr = await _make_manager()
        await mgr.get_session("sess-keys")
        await mgr.update_session(
            "sess-keys",
            {"active_persona": "researcher", "custom_flag": True},
        )

        session = await mgr.get_session("sess-keys")
        assert session.active_persona == "researcher"

        raw = await mgr._client.get("session:sess-keys")
        assert raw is not None
        stored = json.loads(raw)
        assert stored["custom_flag"] is True

    async def test_update_session_creates_if_missing(self) -> None:
        mgr = await _make_manager()
        await mgr.update_session("sess-unseen", {"metadata": {"created_via": "update"}})

        session = await mgr.get_session("sess-unseen")
        assert session.session_id == "sess-unseen"
        assert session.metadata == {"created_via": "update"}


@pytest.mark.asyncio
class TestRedisSessionManagerAppendTurn:
    """Tests for append_turn functionality, ordering, and persona updates."""

    async def test_append_single_turn(self) -> None:
        mgr = await _make_manager()
        await mgr.append_turn(
            session_id="sess-turn",
            user_text="What is 2+2?",
            persona="math_agent",
            reply_text="4",
            metadata={"confidence": 0.99},
        )

        session = await mgr.get_session("sess-turn")
        assert session.active_persona == "math_agent"
        assert len(session.history) == 1
        turn = session.history[0]
        assert turn["user_text"] == "What is 2+2?"
        assert turn["persona"] == "math_agent"
        assert turn["reply_text"] == "4"
        assert turn["metadata"] == {"confidence": 0.99}
        assert "timestamp" in turn

    async def test_append_multiple_turns_ordered(self) -> None:
        mgr = await _make_manager()
        turns = [
            ("turn 1", "coder", "reply 1"),
            ("turn 2", "researcher", "reply 2"),
            ("turn 3", "ops", "reply 3"),
        ]
        for user_text, persona, reply_text in turns:
            await mgr.append_turn("sess-order", user_text, persona, reply_text)

        session = await mgr.get_session("sess-order")
        assert len(session.history) == 3
        for idx, (expected_user, expected_persona, expected_reply) in enumerate(turns):
            assert session.history[idx]["user_text"] == expected_user
            assert session.history[idx]["persona"] == expected_persona
            assert session.history[idx]["reply_text"] == expected_reply

    async def test_append_turn_sets_active_persona(self) -> None:
        mgr = await _make_manager()
        await mgr.append_turn("sess-persona", "first", "coder", "r1")
        session = await mgr.get_session("sess-persona")
        assert session.active_persona == "coder"

        await mgr.append_turn("sess-persona", "second", "writer", "r2")
        session = await mgr.get_session("sess-persona")
        assert session.active_persona == "writer"


@pytest.mark.asyncio
class TestRedisSessionManagerTTL:
    """Tests for TTL setting and expiration refresh."""

    async def test_ttl_set_on_create(self) -> None:
        mgr = await _make_manager(ttl=3600)
        await mgr.get_session("sess-ttl")
        ttl = await mgr._client.ttl("session:sess-ttl")
        assert ttl == 3600

    async def test_ttl_refreshed_on_update(self) -> None:
        mgr = await _make_manager(ttl=3600)
        await mgr.get_session("sess-ttl-upd")
        await mgr._client.expire("session:sess-ttl-upd", 100)
        assert await mgr._client.ttl("session:sess-ttl-upd") <= 100

        await mgr.update_session("sess-ttl-upd", {"active_persona": "coder"})
        assert await mgr._client.ttl("session:sess-ttl-upd") == 3600

    async def test_ttl_refreshed_on_append_turn(self) -> None:
        mgr = await _make_manager(ttl=3600)
        await mgr.get_session("sess-ttl-turn")
        await mgr._client.expire("session:sess-ttl-turn", 50)
        assert await mgr._client.ttl("session:sess-ttl-turn") <= 50

        await mgr.append_turn("sess-ttl-turn", "hi", "coder", "hello")
        assert await mgr._client.ttl("session:sess-ttl-turn") == 3600


@pytest.mark.asyncio
class TestRedisSessionManagerRegistry:
    """Tests for registration in SessionManagerRegistry."""

    def test_redis_registered_in_defaults(self) -> None:
        SessionManagerRegistry.reset()
        SessionManagerRegistry.register_defaults()

        with patch("redis.asyncio.Redis.from_url") as mock_from_url:
            mock_client = MagicMock()
            mock_from_url.return_value = mock_client

            manager = SessionManagerRegistry.get(
                "redis",
                url="redis://localhost:6379",
                ttl_seconds=7200,
            )
            assert isinstance(manager, RedisSessionManager)
            assert manager._ttl == 7200
            assert manager._url == "redis://localhost:6379"


@pytest.mark.asyncio
class TestRedisSessionManagerSerialization:
    """Tests for roundtrip serialization."""

    async def test_roundtrip_serialization(self) -> None:
        mgr = await _make_manager()
        complex_metadata = {
            "nested": {"key": "val", "tags": ["a", "b", "c"]},
            "is_active": True,
            "count": 42,
            "score": 3.14,
            "empty": None,
        }

        await mgr.append_turn(
            session_id="sess-roundtrip",
            user_text="turn 1",
            persona="coder",
            reply_text="reply 1",
            metadata=complex_metadata,
        )
        await mgr.update_session("sess-roundtrip", {"metadata": {"added_key": "added_val"}})

        session = await mgr.get_session("sess-roundtrip")
        assert session.session_id == "sess-roundtrip"
        assert session.history[0]["metadata"]["nested"] == {"key": "val", "tags": ["a", "b", "c"]}
        assert session.history[0]["metadata"]["is_active"] is True
        assert session.history[0]["metadata"]["count"] == 42
        assert session.history[0]["metadata"]["score"] == 3.14
        assert session.history[0]["metadata"]["empty"] is None
        assert session.metadata["added_key"] == "added_val"

        # Check raw JSON string in Redis
        raw = await mgr._client.get("session:sess-roundtrip")
        assert raw is not None
        parsed = json.loads(raw)
        assert parsed["session_id"] == "sess-roundtrip"


@pytest.mark.asyncio
class TestRedisSessionManagerErrors:
    """Tests for Redis error wrapping and cancelled error handling."""

    async def test_redis_error_wrapped_on_get(self, monkeypatch: pytest.MonkeyPatch) -> None:
        mgr = await _make_manager()
        monkeypatch.setattr(
            mgr._client, "get", AsyncMock(side_effect=redis.RedisError("Connection reset"))
        )

        with pytest.raises(RuntimeError) as exc_info:
            await mgr.get_session("sess-err")
        assert "Redis error" in str(exc_info.value)
        assert isinstance(exc_info.value.__cause__, redis.RedisError)

    async def test_redis_error_wrapped_on_update(self, monkeypatch: pytest.MonkeyPatch) -> None:
        mgr = await _make_manager()
        mock_pipe = MagicMock()
        mock_pipe.__aenter__.side_effect = redis.RedisError("Pipeline execution failed")
        monkeypatch.setattr(mgr._client, "pipeline", MagicMock(return_value=mock_pipe))

        with pytest.raises(RuntimeError) as exc_info:
            await mgr.update_session("sess-err", {"active_persona": "coder"})
        assert "Redis error" in str(exc_info.value)
        assert isinstance(exc_info.value.__cause__, redis.RedisError)

    async def test_redis_error_wrapped_on_append_turn(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mgr = await _make_manager()
        mock_pipe = MagicMock()
        mock_pipe.__aenter__.side_effect = redis.RedisError("Append failed")
        monkeypatch.setattr(mgr._client, "pipeline", MagicMock(return_value=mock_pipe))

        with pytest.raises(RuntimeError) as exc_info:
            await mgr.append_turn("sess-err", "hi", "coder", "reply")
        assert "Redis error" in str(exc_info.value)
        assert isinstance(exc_info.value.__cause__, redis.RedisError)

    async def test_watch_error_retries_and_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        mgr = await _make_manager()
        attempts = 0

        class WatchErrorPipeline:
            async def __aenter__(self) -> WatchErrorPipeline:
                return self

            async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
                pass

            async def watch(self, *keys: Any) -> None:
                pass

            async def get(self, key: Any) -> bytes | None:
                return None

            def multi(self) -> None:
                pass

            def set(self, key: Any, val: Any, ex: Any = None) -> None:
                pass

            async def execute(self) -> list[Any]:
                nonlocal attempts
                attempts += 1
                raise redis.WatchError("Watched key changed")

        monkeypatch.setattr(mgr._client, "pipeline", MagicMock(return_value=WatchErrorPipeline()))

        with pytest.raises(RuntimeError) as exc_info:
            await mgr.update_session("sess-conflict", {"active_persona": "coder"})

        assert attempts == 3
        assert "WatchError" in str(exc_info.value)
        assert isinstance(exc_info.value.__cause__, redis.WatchError)

    async def test_cancelled_error_not_wrapped(self, monkeypatch: pytest.MonkeyPatch) -> None:
        mgr = await _make_manager()
        monkeypatch.setattr(
            mgr._client, "get", AsyncMock(side_effect=asyncio.CancelledError("Task cancelled"))
        )

        with pytest.raises(asyncio.CancelledError):
            await mgr.get_session("sess-cancel")


class TestRedisSessionManagerValidation:
    """Tests for constructor URL validation."""

    def test_invalid_url_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="Invalid Redis URL"):
            RedisSessionManager(url="http://localhost:6379")

        with pytest.raises(ValueError, match="Invalid Redis URL"):
            RedisSessionManager(url="postgres://localhost:5432")

        with pytest.raises(ValueError, match="Invalid Redis URL"):
            RedisSessionManager(url="")

    def test_valid_url_accepted(self) -> None:
        with patch("redis.asyncio.Redis.from_url") as mock_from_url:
            mgr1 = RedisSessionManager(url="redis://localhost:6379")
            assert mgr1._url == "redis://localhost:6379"
            mock_from_url.assert_called_with("redis://localhost:6379")

            mgr2 = RedisSessionManager(
                url="rediss://localhost:6379",
                ttl_seconds=3600,
                key_prefix="custom:",
            )
            assert mgr2._url == "rediss://localhost:6379"
            assert mgr2._ttl == 3600
            assert mgr2._prefix == "custom:"
