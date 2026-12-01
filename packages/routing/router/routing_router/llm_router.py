"""LLM-based structured router implementing the Router protocol.

Issue: #21 – [B2-Ext] Few-Shot Exemplar LLM Router
Owner: B2

This module replaces keyword heuristics with an LLM structured completion call.
The router formats a rich prompt that includes:
  - The user's raw message.
  - The originating surface context (type, markdown support, token budget).
  - The surface policy evaluation (urgency, autonomy baseline).
  - The active session history (last N turns for few-shot grounding).
  - Retrieved cross-surface episodic memory nodes.
  - A static set of few-shot routing exemplars showing ideal decisions.

The LLM is then asked to respond in strict JSON conforming to ``RouteDecision``.
The router enforces ``surface_policy.default_autonomy`` as a ceiling: if the LLM
proposes ``"full"`` autonomy on a ``"supervised"`` surface, the response is
downgraded to respect the policy baseline.

Registration
------------
Registered as ``"llm"`` in ``RouterRegistry`` by calling
``RouterRegistry.register_defaults()`` (which now calls
``LLMRouter.register()``).  Select it by setting ``router: llm`` in
``config/pipeline.yaml``.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from contracts.models import (
    Autonomy,
    LLMResponse,
    MemoryNode,
    PolicyEvaluation,
    RequestEnvelope,
    RouteDecision,
    SessionState,
)
from personas_runtime.base import LLMProvider, LLMProviderRegistry

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Autonomy ordering (used to enforce policy ceiling)
# ---------------------------------------------------------------------------

_AUTONOMY_RANK: Dict[str, int] = {
    "read_only": 0,
    "supervised": 1,
    "semi": 2,
    "full": 3,
}


def _cap_autonomy(proposed: Autonomy, ceiling: Autonomy) -> Autonomy:
    """Return *proposed* autonomy, but never exceed *ceiling*.

    >>> _cap_autonomy("full", "supervised")
    'supervised'
    >>> _cap_autonomy("semi", "full")
    'semi'
    """
    if _AUTONOMY_RANK.get(proposed, 2) > _AUTONOMY_RANK.get(ceiling, 2):
        return ceiling
    return proposed


# ---------------------------------------------------------------------------
# Static few-shot exemplars
# ---------------------------------------------------------------------------

#: A curated set of routing examples shown verbatim in the prompt so the LLM
#: can calibrate persona / autonomy selection by analogy.
_FEW_SHOT_EXEMPLARS: List[Dict[str, Any]] = [
    {
        "surface": "cli",
        "message": "Refactor the authentication middleware to use async/await",
        "decision": {
            "persona": "coder",
            "tool_scope": ["echo", "github_pr"],
            "autonomy": "semi",
            "urgency": "normal",
            "confidence": 0.95,
            "reasoning": "Software engineering task on a trusted CLI surface.",
        },
    },
    {
        "surface": "slack",
        "message": "URGENT: production database is down – rollback the last migration NOW",
        "decision": {
            "persona": "ops",
            "tool_scope": ["echo", "destructive_wipe"],
            "autonomy": "supervised",
            "urgency": "high",
            "confidence": 0.98,
            "reasoning": "Critical production incident on Slack requires human-supervised ops persona.",
        },
    },
    {
        "surface": "web",
        "message": "Find recent papers on diffusion models for protein structure prediction",
        "decision": {
            "persona": "researcher",
            "tool_scope": ["echo"],
            "autonomy": "semi",
            "urgency": "low",
            "confidence": 0.92,
            "reasoning": "Academic literature search — researcher persona with no destructive tools.",
        },
    },
    {
        "surface": "cli",
        "message": "Write release notes and update the README for the v2.0 launch",
        "decision": {
            "persona": "writer",
            "tool_scope": ["echo"],
            "autonomy": "full",
            "urgency": "normal",
            "confidence": 0.90,
            "reasoning": "Documentation drafting task; writer persona with full autonomy is appropriate.",
        },
    },
    {
        "surface": "telegram",
        "message": "Can you deploy the staging environment and run smoke tests?",
        "decision": {
            "persona": "ops",
            "tool_scope": ["echo"],
            "autonomy": "supervised",
            "urgency": "normal",
            "confidence": 0.88,
            "reasoning": (
                "Deployment request on Telegram — low-trust surface enforces supervised autonomy "
                "even though the task is routine."
            ),
        },
    },
]

# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are an intelligent routing engine for a multi-agent AI system.
Your task is to analyse an incoming user request and decide which specialist \
persona should handle it, which tools should be available, and at what autonomy \
level the agent should operate.

Available personas:
  • coder      – software engineering, code review, refactoring, debugging, PRs.
  • researcher – literature search, data analysis, academic inquiry.
  • ops        – infrastructure, deployments, incident response, CI/CD.
  • writer     – documentation, release notes, blog posts, communication drafts.

Available autonomy levels (ordered from most restricted to least):
  read_only → supervised → semi → full

Rules:
1. Never exceed the autonomy ceiling set by the surface policy.
2. Default to "semi" if uncertain.
3. Use "supervised" for any destructive or irreversible action.
4. Return ONLY valid JSON conforming exactly to the RouteDecision schema below – \
no markdown, no explanation, no preamble.

RouteDecision JSON schema:
{
  "persona":    string,        // one of: coder, researcher, ops, writer
  "tool_scope": [string, ...], // subset of: echo, github_pr, destructive_wipe
  "autonomy":   string,        // one of: read_only, supervised, semi, full
  "urgency":    string,        // one of: low, normal, high
  "confidence": float,         // 0.0 – 1.0
  "reasoning":  string         // one concise sentence explaining the decision
}
"""


def _build_prompt(
    envelope: RequestEnvelope,
    session_state: SessionState,
    surface_policy: PolicyEvaluation,
    memory_context: List[MemoryNode],
) -> str:
    """Assemble the full routing prompt from context components."""
    lines: List[str] = []

    # 1. Few-shot exemplars
    lines.append("=== FEW-SHOT ROUTING EXAMPLES ===")
    for i, ex in enumerate(_FEW_SHOT_EXEMPLARS, 1):
        lines.append(
            f'Example {i}: surface={ex["surface"]} | message="{ex["message"]}"\n'
            f"Decision: {json.dumps(ex['decision'])}"
        )
    lines.append("")

    # 2. Surface context
    ctx = envelope.surface_context
    lines.append("=== CURRENT REQUEST ===")
    lines.append(
        f"Surface: {ctx.surface_type} | "
        f"markdown_supported={ctx.supports_markdown} | "
        f"interactive={ctx.is_interactive}"
    )

    # 3. Surface policy evaluation
    lines.append(
        f"Surface Policy: urgency={surface_policy.urgency} | "
        f"is_urgent={surface_policy.is_urgent} | "
        f"autonomy_ceiling={surface_policy.default_autonomy} | "
        f"token_budget={surface_policy.max_tokens_budget}"
    )

    # 4. Session history (last 3 turns for context)
    if session_state.history:
        recent = session_state.history[-3:]
        lines.append("Recent session turns:")
        for turn in recent:
            lines.append(
                f"  [{turn.get('persona', '?')}] user: {str(turn.get('user_text', ''))[:80]}"
            )
    if session_state.active_persona:
        lines.append(f"Previously active persona: {session_state.active_persona}")

    # 5. Episodic memory context
    if memory_context:
        lines.append("Relevant past memories:")
        for node in memory_context[:3]:
            lines.append(f"  [{node.surface}/{node.persona}]: {node.summary[:100]}")

    # 6. The actual user message
    lines.append(f'\nUser message: "{envelope.raw_text}"')
    lines.append(
        "\nRespond with ONLY a valid JSON RouteDecision object. "
        "Do not include any explanation, markdown fences, or extra text."
    )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# LLMRouter
# ---------------------------------------------------------------------------

#: Fallback RouteDecision used when LLM output cannot be parsed.
_FALLBACK_DECISION = RouteDecision(
    persona="coder",
    tool_scope=["echo"],
    autonomy="semi",
    urgency="normal",
    confidence=0.0,
    reasoning="LLMRouter fallback: structured parse failed; defaulting to coder/semi.",
)


class LLMRouter:
    """Router that delegates persona selection to an LLM structured completion.

    Parameters
    ----------
    llm_provider:
        Any object satisfying the ``LLMProvider`` protocol.  Defaults to the
        provider registered as ``"default"`` in ``LLMProviderRegistry``.
    temperature:
        Sampling temperature forwarded to the LLM.  Defaults to ``0.0`` for
        deterministic structured output.
    fallback_router:
        Optional callable ``(envelope, ...) -> RouteDecision`` invoked when the
        LLM returns unparseable output and ``raise_on_parse_error`` is
        ``False``.  When ``None``, a static fallback decision is returned.
    raise_on_parse_error:
        If ``True``, re-raise ``ValueError`` when the LLM response cannot be
        parsed.  Useful for integration tests; keep ``False`` in production.
    """

    def __init__(
        self,
        llm_provider: Optional[LLMProvider] = None,
        temperature: float = 0.0,
        raise_on_parse_error: bool = False,
    ) -> None:
        self._llm: LLMProvider = llm_provider or LLMProviderRegistry.get("default")
        self._temperature = temperature
        self._raise_on_parse_error = raise_on_parse_error

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    async def route(
        self,
        envelope: RequestEnvelope,
        session_state: SessionState,
        surface_policy: PolicyEvaluation,
        memory_context: List[MemoryNode],
    ) -> RouteDecision:
        """Produce a ``RouteDecision`` via LLM structured completion.

        Steps
        -----
        1. Build a rich prompt from the request context.
        2. Call ``LLMProvider.structured(prompt, schema=RouteDecision)``.
        3. Parse the response into a ``RouteDecision``.
        4. Enforce ``surface_policy.default_autonomy`` as autonomy ceiling.
        5. On any failure, log a warning and return the fallback decision.
        """
        prompt = _build_prompt(envelope, session_state, surface_policy, memory_context)

        try:
            raw_response: Any = await self._llm.structured(
                prompt=prompt,
                schema=RouteDecision,
                system=_SYSTEM_PROMPT,
                temperature=self._temperature,
            )
            decision = self._parse_response(raw_response, surface_policy)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "LLMRouter: structured completion failed for message %r: %s",
                envelope.raw_text[:60],
                exc,
            )
            if self._raise_on_parse_error:
                raise
            decision = _FALLBACK_DECISION

        return decision

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _parse_response(
        self,
        raw: Any,
        surface_policy: PolicyEvaluation,
    ) -> RouteDecision:
        """Convert the LLM output to a validated ``RouteDecision``.

        The LLM may return:
        - An ``LLMResponse`` instance (ADR-012) whose ``parsed``, ``payload``,
          or ``text`` holds a ``RouteDecision``, ``dict``, or JSON ``str``.
        - A ``RouteDecision`` instance directly.
        - A ``dict`` (when a provider returns parsed JSON directly).
        - A ``str`` containing raw JSON.

        In all cases, autonomy is capped by the surface policy ceiling.
        """
        if isinstance(raw, LLMResponse):
            extracted = raw.parsed if raw.parsed is not None else raw.payload
            if extracted is None:
                raise ValueError("LLMRouter: LLMResponse contains no parsed, payload, or text data")
            raw = extracted

        if isinstance(raw, RouteDecision):
            decision = raw
        elif isinstance(raw, dict):
            decision = RouteDecision(**raw)
        elif isinstance(raw, str):
            parsed_dict = json.loads(raw.strip())
            if not isinstance(parsed_dict, dict):
                raise ValueError(f"LLMRouter: expected JSON object, got {type(parsed_dict)}")
            decision = RouteDecision(**parsed_dict)
        else:
            raise ValueError(f"LLMRouter: unexpected response type from LLMProvider: {type(raw)}")

        # Enforce autonomy ceiling from surface policy
        capped_autonomy = _cap_autonomy(decision.autonomy, surface_policy.default_autonomy)
        if capped_autonomy != decision.autonomy:
            logger.info(
                "LLMRouter: autonomy downgraded from '%s' to '%s' (surface policy ceiling)",
                decision.autonomy,
                capped_autonomy,
            )
            # RouteDecision is frozen — reconstruct with corrected autonomy
            decision = RouteDecision(
                persona=decision.persona,
                tool_scope=decision.tool_scope,
                autonomy=capped_autonomy,
                urgency=decision.urgency,
                confidence=decision.confidence,
                reasoning=decision.reasoning,
            )

        return decision

    # ------------------------------------------------------------------
    # Registry helper
    # ------------------------------------------------------------------

    @classmethod
    def register(cls) -> None:
        """Register ``LLMRouter`` as ``"llm"`` in ``RouterRegistry``."""
        from routing_router.base import RouterRegistry

        RouterRegistry.register("llm", lambda **kwargs: cls(**kwargs))
        logger.debug("LLMRouter registered as 'llm' in RouterRegistry.")
