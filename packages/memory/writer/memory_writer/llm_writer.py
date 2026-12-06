"""LLM-powered MemoryWriter extracting facts, preferences, and project tags (Issue #12).

Owner: E2
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from contracts.models import LLMResponse, MemoryNode, RequestEnvelope, RouteDecision
from memory_store.base import MemoryRepository
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class _ExtractedFacts(BaseModel):
    """Structured facts extracted from a completed conversation turn."""

    summary: str = Field(..., description="Concise factual summary of the turn.")
    facts: List[str] = Field(default_factory=list, description="Key factual statements.")
    preferences: List[str] = Field(default_factory=list, description="User preferences.")
    project_tag: Optional[str] = Field(default=None, description="Inferred project/repo tag.")
    importance: float = Field(default=0.5, ge=0.0, le=1.0, description="Importance 0.0-1.0.")


_EXTRACTION_SYSTEM_PROMPT = """\
Extract durable cross-surface facts, user preferences, and an optional project tag
from the conversation turn. Return ONLY valid JSON matching:
{
  "summary": string,
  "facts": [string, ...],
  "preferences": [string, ...],
  "project_tag": string | null,
  "importance": float (0.0 to 1.0)
}
"""


class LLMMemoryWriter:
    """MemoryWriter using an LLMProvider for structured fact extraction and embeddings."""

    def __init__(
        self,
        repository: MemoryRepository,
        llm_provider: Optional[Any] = None,
        embedding_provider: Optional[Any] = None,
    ) -> None:
        self.repository = repository
        self.llm_provider = llm_provider
        self.embedding_provider = embedding_provider

    async def write_interaction(
        self,
        envelope: RequestEnvelope,
        decision: RouteDecision,
        reply_text: str,
        extra_metadata: Dict[str, Any] | None = None,
    ) -> MemoryNode:
        """Extract facts, preferences, and project tag, embed summary, and persist."""
        extracted = await self._extract_facts(envelope, decision, reply_text)

        embedding: Optional[List[float]] = None
        if self.embedding_provider is not None:
            try:
                vectors = await self.embedding_provider.embed([extracted.summary])
                if vectors:
                    embedding = vectors[0]
            except Exception as exc:  # noqa: BLE001
                logger.warning("LLMMemoryWriter: embedding generation failed: %s", exc)
                embedding = None

        project_tag = envelope.metadata.get("project_tag") or extracted.project_tag
        node = MemoryNode(
            node_id=f"mem-{uuid.uuid4().hex[:10]}",
            user_id=envelope.user_id,
            surface=envelope.surface_context.surface_type,
            project_tag=project_tag,
            persona=decision.persona,
            summary=extracted.summary,
            embedding=embedding,
            timestamp=datetime.now(timezone.utc),
            metadata={
                "message_id": envelope.message_id,
                "session_id": envelope.session_id,
                "confidence": decision.confidence,
                "facts": extracted.facts,
                "preferences": extracted.preferences,
                "importance": extracted.importance,
                **(extra_metadata or {}),
            },
        )
        await self.repository.save(node)
        return node

    async def _extract_facts(
        self,
        envelope: RequestEnvelope,
        decision: RouteDecision,
        reply_text: str,
    ) -> _ExtractedFacts:
        fallback = _ExtractedFacts(
            summary=f"User asked: '{envelope.raw_text[:80]}' | Handled by {decision.persona}",
            facts=[],
            preferences=[],
            project_tag=envelope.metadata.get("project_tag"),
            importance=0.5,
        )

        if self.llm_provider is None:
            return fallback

        prompt = (
            f"Surface: {envelope.surface_context.surface_type}\n"
            f"Persona: {decision.persona}\n"
            f"User message: {envelope.raw_text}\n"
            f"Assistant reply: {reply_text}\n"
        )
        try:
            raw = await self.llm_provider.structured(
                prompt=prompt,
                schema=_ExtractedFacts,
                system=_EXTRACTION_SYSTEM_PROMPT,
                temperature=0.0,
            )
            payload: Any = raw
            if isinstance(raw, LLMResponse):
                payload = raw.parsed if raw.parsed is not None else raw.payload
            if isinstance(payload, _ExtractedFacts):
                return payload
            if isinstance(payload, dict) and "summary" in payload:
                return _ExtractedFacts(**payload)
            if isinstance(payload, str):
                data = json.loads(payload.strip())
                if isinstance(data, dict) and "summary" in data:
                    return _ExtractedFacts(**data)
        except Exception as exc:  # noqa: BLE001
            logger.warning("LLMMemoryWriter: structured extraction failed, using fallback: %s", exc)

        return fallback

