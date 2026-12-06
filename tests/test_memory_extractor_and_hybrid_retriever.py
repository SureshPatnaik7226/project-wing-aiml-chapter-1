"""Tests for LLMMemoryWriter and HybridMemoryRetriever (Issue #12)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Type

import pytest
from contracts.models import (
    LLMResponse,
    MemoryNode,
    RequestEnvelope,
    RouteDecision,
    SurfaceContext,
)
from memory_retriever import HybridMemoryRetriever, MemoryRetrieverRegistry
from memory_store.in_memory import InMemoryMemoryRepository
from memory_writer import LLMMemoryWriter, MemoryWriterRegistry


class FakeExtractionLLM:
    def __init__(self, response: Any = None, raise_exc: Exception | None = None) -> None:
        self._response = response
        self._raise_exc = raise_exc

    async def complete(self, prompt: str, **kwargs: Any) -> LLMResponse:
        return LLMResponse(text="unused")

    async def structured(
        self,
        prompt: str,
        schema: Type[Any] | Dict[str, Any],
        system: str = "",
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> LLMResponse:
        if self._raise_exc:
            raise self._raise_exc
        if isinstance(self._response, LLMResponse):
            return self._response
        return LLMResponse(parsed=self._response)


class FakeEmbeddingProvider:
    def __init__(self, mapping: Dict[str, List[float]] | None = None, fail: bool = False) -> None:
        self._mapping = mapping or {}
        self._fail = fail

    async def embed(self, texts: List[str]) -> List[List[float]]:
        if self._fail:
            raise RuntimeError("Embedding API unavailable")
        out: List[List[float]] = []
        for t in texts:
            matched = None
            for k, vec in self._mapping.items():
                if k.lower() in t.lower():
                    matched = vec
                    break
            out.append(matched or [0.1, 0.9])
        return out


def _make_envelope(text: str = "I prefer pytest and dark mode on project-wing") -> RequestEnvelope:
    return RequestEnvelope(
        message_id="msg-mem-1",
        session_id="sess-mem-1",
        user_id="usr-1",
        raw_text=text,
        surface_context=SurfaceContext(surface_type="slack", client_id="slack-1"),
    )


def _make_decision() -> RouteDecision:
    return RouteDecision(
        persona="coder",
        tool_scope=["echo"],
        autonomy="semi",
        confidence=0.9,
        reasoning="Coding task",
    )


class TestLLMMemoryWriter:
    @pytest.mark.asyncio
    async def test_extracts_facts_preferences_project_tag_and_embeds(self) -> None:
        repo = InMemoryMemoryRepository()
        llm = FakeExtractionLLM(
            response={
                "summary": "User prefers pytest and dark mode for project-wing.",
                "facts": ["Uses pytest for testing"],
                "preferences": ["dark mode", "pytest"],
                "project_tag": "project-wing",
                "importance": 0.85,
            }
        )
        embedder = FakeEmbeddingProvider({"project-wing": [0.9, 0.1]})
        writer = LLMMemoryWriter(repository=repo, llm_provider=llm, embedding_provider=embedder)

        node = await writer.write_interaction(
            envelope=_make_envelope(),
            decision=_make_decision(),
            reply_text="Noted, I will use pytest.",
        )
        assert node.project_tag == "project-wing"
        assert node.embedding == [0.9, 0.1]
        assert node.metadata["facts"] == ["Uses pytest for testing"]
        assert node.metadata["preferences"] == ["dark mode", "pytest"]
        assert node.metadata["importance"] == 0.85

        saved = await repo.search(query="pytest", user_id="usr-1", limit=5)
        assert len(saved) == 1
        assert saved[0].node_id == node.node_id

    @pytest.mark.asyncio
    async def test_falls_back_gracefully_on_llm_or_embedding_error(self) -> None:
        repo = InMemoryMemoryRepository()
        writer = LLMMemoryWriter(
            repository=repo,
            llm_provider=FakeExtractionLLM(raise_exc=RuntimeError("LLM down")),
            embedding_provider=FakeEmbeddingProvider(fail=True),
        )
        node = await writer.write_interaction(
            envelope=_make_envelope("Check auth"),
            decision=_make_decision(),
            reply_text="Checked.",
        )
        assert "Check auth" in node.summary
        assert node.embedding is None

    def test_registered_as_llm_in_registry(self) -> None:
        MemoryWriterRegistry.reset()
        MemoryWriterRegistry.register_defaults()
        writer = MemoryWriterRegistry.get("llm", repository=InMemoryMemoryRepository())
        assert isinstance(writer, LLMMemoryWriter)
        MemoryWriterRegistry.reset()


class TestHybridMemoryRetriever:
    @pytest.mark.asyncio
    async def test_hybrid_ranks_vector_and_lexical_matches(self) -> None:
        repo = InMemoryMemoryRepository()
        now = datetime.now(timezone.utc)
        await repo.save(
            MemoryNode(
                node_id="n-unrelated",
                user_id="usr-1",
                surface="cli",
                persona="coder",
                summary="Grocery list apples and bananas",
                embedding=[0.0, 1.0],
                timestamp=now,
            )
        )
        await repo.save(
            MemoryNode(
                node_id="n-semantic",
                user_id="usr-1",
                surface="slack",
                persona="ops",
                summary="JWT middleware token validation",
                embedding=[1.0, 0.0],
                timestamp=now - timedelta(hours=2),
                metadata={"facts": ["authentication service uses JWT"]},
            )
        )

        embedder = FakeEmbeddingProvider({"auth": [1.0, 0.0]})
        retriever = HybridMemoryRetriever(repository=repo, embedding_provider=embedder)

        results = await retriever.retrieve(query="auth", user_id="usr-1", limit=2)
        assert len(results) == 2
        assert results[0].node_id == "n-semantic"

    @pytest.mark.asyncio
    async def test_lexical_and_recency_fallback_without_embeddings(self) -> None:
        repo = InMemoryMemoryRepository()
        now = datetime.now(timezone.utc)
        await repo.save(
            MemoryNode(
                node_id="n-old",
                user_id="usr-1",
                surface="cli",
                persona="coder",
                summary="Deploy redis cluster",
                timestamp=now - timedelta(days=10),
            )
        )
        await repo.save(
            MemoryNode(
                node_id="n-fresh",
                user_id="usr-1",
                surface="telegram",
                persona="ops",
                summary="Deploy redis cluster with TLS",
                timestamp=now - timedelta(minutes=5),
            )
        )

        retriever = HybridMemoryRetriever(repository=repo, embedding_provider=None)
        results = await retriever.retrieve(query="deploy redis", user_id="usr-1", limit=2)
        assert [r.node_id for r in results] == ["n-fresh", "n-old"]

    def test_registered_as_hybrid_in_registry(self) -> None:
        MemoryRetrieverRegistry.reset()
        MemoryRetrieverRegistry.register_defaults()
        retriever = MemoryRetrieverRegistry.get("hybrid", repository=InMemoryMemoryRepository())
        assert isinstance(retriever, HybridMemoryRetriever)
        MemoryRetrieverRegistry.reset()

