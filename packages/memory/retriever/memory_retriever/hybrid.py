"""Hybrid lexical + vector MemoryRetriever implementation (Issue #12).

Owner: E3
"""

from __future__ import annotations

import logging
import math
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

from contracts.models import MemoryNode
from memory_store.base import MemoryRepository

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _lexical_score(query: str, node: MemoryNode) -> float:
    q_tokens = set(_TOKEN_RE.findall(query.lower()))
    if not q_tokens:
        return 0.0
    meta = node.metadata or {}
    facts_text = " ".join(str(x) for x in meta.get("facts", []))
    prefs_text = " ".join(str(x) for x in meta.get("preferences", []))
    searchable = f"{node.summary} {node.project_tag or ''} {facts_text} {prefs_text}"
    n_tokens = set(_TOKEN_RE.findall(searchable.lower()))
    if not n_tokens:
        return 0.0
    return len(q_tokens & n_tokens) / len(q_tokens)


class HybridMemoryRetriever:
    """Cross-surface MemoryRetriever combining dense vector similarity, lexical overlap, and recency."""

    def __init__(
        self,
        repository: MemoryRepository,
        embedding_provider: Optional[Any] = None,
        lexical_weight: float = 0.45,
        vector_weight: float = 0.45,
        recency_weight: float = 0.10,
    ) -> None:
        self.repository = repository
        self.embedding_provider = embedding_provider
        self._lexical_weight = lexical_weight
        self._vector_weight = vector_weight
        self._recency_weight = recency_weight

    async def retrieve(
        self,
        query: str,
        user_id: Optional[str] = None,
        surface: Optional[str] = None,
        limit: int = 3,
        context: Optional[Dict[str, Any]] = None,
        project_tag: Optional[str] = None,
    ) -> List[MemoryNode]:
        """Retrieve and hybrid-rank cross-surface memories."""
        if limit <= 0:
            return []

        query_embedding: Optional[List[float]] = None
        if self.embedding_provider is not None:
            try:
                vectors = await self.embedding_provider.embed([query])
                if vectors:
                    query_embedding = vectors[0]
            except Exception as exc:  # noqa: BLE001
                logger.warning("HybridMemoryRetriever: query embedding failed: %s", exc)
                query_embedding = None

        candidate_limit = max(limit * 4, 20)
        candidates: List[MemoryNode] = await self.repository.search(
            query=query,
            user_id=user_id,
            surface=surface,
            limit=candidate_limit,
            query_embedding=query_embedding,
            project_tag=project_tag,
        )

        # Also fetch broad candidates when query_embedding is present so semantic
        # matches without exact substring overlap are included in re-ranking.
        if query_embedding is not None and query:
            broad = await self.repository.search(
                query="",
                user_id=user_id,
                surface=surface,
                limit=candidate_limit,
                query_embedding=query_embedding,
                project_tag=project_tag,
            )
            seen_ids = {n.node_id for n in candidates}
            for node in broad:
                if node.node_id not in seen_ids:
                    candidates.append(node)
                    seen_ids.add(node.node_id)

        if not candidates:
            return []

        now = datetime.now(timezone.utc)
        scored: List[tuple[float, MemoryNode]] = []
        for node in candidates:
            lex = _lexical_score(query, node)
            ts = (
                node.timestamp
                if node.timestamp.tzinfo
                else node.timestamp.replace(tzinfo=timezone.utc)
            )
            age_hours = max(0.0, (now - ts).total_seconds() / 3600.0)
            recency = 1.0 / (1.0 + age_hours / 24.0)

            if query_embedding is not None and node.embedding is not None:
                vec = max(0.0, _cosine_similarity(query_embedding, node.embedding))
                score = (
                    self._vector_weight * vec
                    + self._lexical_weight * lex
                    + self._recency_weight * recency
                )
            else:
                # Redistribute vector weight to lexical + recency when embeddings unavailable
                total_non_vec = self._lexical_weight + self._recency_weight
                if total_non_vec > 0:
                    lw = self._lexical_weight / total_non_vec
                    rw = self._recency_weight / total_non_vec
                else:
                    lw, rw = 0.8, 0.2
                score = lw * lex + rw * recency

            scored.append((score, node))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [node for _, node in scored[:limit]]
