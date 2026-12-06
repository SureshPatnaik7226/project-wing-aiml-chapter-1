"""Memory writer interface and stub.

Owner: E2
"""

import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Protocol

from contracts.models import MemoryNode, RequestEnvelope, RouteDecision
from memory_store.base import MemoryRepository


class MemoryWriter(Protocol):
    """Protocol for recording interaction turns into memory nodes."""

    async def write_interaction(
        self,
        envelope: RequestEnvelope,
        decision: RouteDecision,
        reply_text: str,
        extra_metadata: Dict[str, Any] | None = None,
    ) -> MemoryNode:
        """Extract memory facts and persist to repository."""
        ...


class StubMemoryWriter:
    """Working stub memory writer creating a concise summary and saving to repository."""

    def __init__(
        self,
        repository: MemoryRepository,
        embedding_provider: Optional[Any] = None,
    ) -> None:
        self.repository = repository
        self.embedding_provider = embedding_provider

    async def write_interaction(
        self,
        envelope: RequestEnvelope,
        decision: RouteDecision,
        reply_text: str,
        extra_metadata: Dict[str, Any] | None = None,
    ) -> MemoryNode:
        # Extract summary and compute embedding if provider is injected
        summary = f"User asked: '{envelope.raw_text[:60]}...' | Handled by {decision.persona}"
        embedding: Optional[List[float]] = None
        if self.embedding_provider:
            try:
                vectors = await self.embedding_provider.embed([summary])
                if vectors:
                    embedding = vectors[0]
            except Exception:
                embedding = None

        node = MemoryNode(
            node_id=f"mem-{uuid.uuid4().hex[:10]}",
            user_id=envelope.user_id,
            surface=envelope.surface_context.surface_type,
            project_tag=envelope.metadata.get("project_tag"),
            persona=decision.persona,
            summary=summary,
            embedding=embedding,
            timestamp=datetime.now(timezone.utc),
            metadata={
                "message_id": envelope.message_id,
                "session_id": envelope.session_id,
                "confidence": decision.confidence,
                **(extra_metadata or {}),
            },
        )
        await self.repository.save(node)
        return node


class MemoryWriterRegistry:
    """Registry allowing memory writer implementations to be selected."""

    _registry: Dict[str, Callable[..., MemoryWriter]] = {}

    @classmethod
    def register(cls, name: str, factory: Callable[..., MemoryWriter]) -> None:
        cls._registry[name.lower()] = factory

    @classmethod
    def get(cls, name: str, **kwargs: Any) -> MemoryWriter:
        lowered = name.lower()
        if lowered not in cls._registry:
            raise KeyError(
                f"MemoryWriter '{name}' not found. Available writers: {list(cls._registry.keys())}"
            )
        return cls._registry[lowered](**kwargs)

    @classmethod
    def reset(cls) -> None:
        cls._registry.clear()

    @classmethod
    def register_defaults(cls) -> None:
        from memory_writer.llm_writer import LLMMemoryWriter

        cls.register("stub", lambda **kwargs: StubMemoryWriter(**kwargs))
        cls.register("llm", lambda **kwargs: LLMMemoryWriter(**kwargs))
        cls.register("default", lambda **kwargs: StubMemoryWriter(**kwargs))
        cls.register("unset", lambda **kwargs: StubMemoryWriter(**kwargs))
