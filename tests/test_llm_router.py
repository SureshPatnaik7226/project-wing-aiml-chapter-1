"""Comprehensive unit tests for LLMRouter (Issue #21).

Tests cover:
  - Normal routing via MockLLMProvider (dict, RouteDecision, JSON string responses).
  - Autonomy ceiling enforcement (policy capping).
  - Fallback on LLM failure / unparseable output.
  - raise_on_parse_error mode.
  - Prompt construction (few-shot exemplars, session history, memory context).
  - RouterRegistry integration ("llm" key).
  - Edge cases: empty text, very long text, missing fields.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Type

import pytest
from contracts.models import (
    Autonomy,
    LLMResponse,
    MemoryNode,
    PolicyEvaluation,
    RequestEnvelope,
    RouteDecision,
    SessionState,
    SurfaceContext,
    UrgencyLevel,
)
from routing_router.base import RouterRegistry
from routing_router.llm_router import (
    _FALLBACK_DECISION,
    _FEW_SHOT_EXEMPLARS,
    LLMRouter,
    _build_prompt,
    _cap_autonomy,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_envelope(
    raw_text: str = "Refactor this Python function",
    surface_type: str = "cli",
    supports_markdown: bool = True,
) -> RequestEnvelope:
    return RequestEnvelope(
        message_id="msg-test-001",
        session_id="sess-test-001",
        user_id="user-test",
        raw_text=raw_text,
        surface_context=SurfaceContext(
            surface_type=surface_type,
            client_id="test-client",
            is_interactive=True,
            supports_markdown=supports_markdown,
        ),
    )


def _make_session(
    history: List[Dict[str, Any]] | None = None,
    active_persona: str | None = None,
) -> SessionState:
    return SessionState(
        session_id="sess-test-001",
        history=history or [],
        active_persona=active_persona,
    )


def _make_policy(
    default_autonomy: Autonomy = "semi",
    urgency: "UrgencyLevel" = "normal",
    is_urgent: bool = False,
    max_tokens_budget: int = 2048,
) -> PolicyEvaluation:
    return PolicyEvaluation(
        default_autonomy=default_autonomy,
        urgency=urgency,
        is_urgent=is_urgent,
        max_tokens_budget=max_tokens_budget,
    )


def _make_memory(
    summary: str = "Deployed staging env yesterday",
    surface: str = "slack",
    persona: str = "ops",
) -> MemoryNode:
    return MemoryNode(
        node_id="mem-001",
        user_id="user-test",
        surface=surface,
        persona=persona,
        summary=summary,
    )


class FakeLLMProvider:
    """Controllable fake LLMProvider for tests."""

    def __init__(self, response: Any = None, raise_exc: Exception | None = None):
        self._response = response
        self._raise_exc = raise_exc
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        prompt: str,
        system: str = "",
        temperature: float = 0.7,
        max_tokens: int = 2048,
        **kwargs: Any,
    ) -> LLMResponse:
        return LLMResponse(text="unused")

    async def structured(
        self,
        prompt: str,
        schema: Type[Any] | Dict[str, Any],
        system: str = "",
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> LLMResponse:
        self.calls.append(
            {"prompt": prompt, "schema": schema, "system": system, "temperature": temperature}
        )
        if self._raise_exc:
            raise self._raise_exc
        if isinstance(self._response, LLMResponse):
            return self._response
        return LLMResponse(parsed=self._response)


# ---------------------------------------------------------------------------
# _cap_autonomy unit tests
# ---------------------------------------------------------------------------


class TestCapAutonomy:
    def test_same_level(self) -> None:
        assert _cap_autonomy("semi", "semi") == "semi"

    def test_proposed_lower_than_ceiling(self) -> None:
        assert _cap_autonomy("read_only", "full") == "read_only"

    def test_proposed_higher_than_ceiling(self) -> None:
        assert _cap_autonomy("full", "supervised") == "supervised"

    def test_semi_capped_to_read_only(self) -> None:
        assert _cap_autonomy("semi", "read_only") == "read_only"

    def test_full_capped_to_semi(self) -> None:
        assert _cap_autonomy("full", "semi") == "semi"

    def test_supervised_under_full(self) -> None:
        assert _cap_autonomy("supervised", "full") == "supervised"


# ---------------------------------------------------------------------------
# LLMRouter.route() — normal payloads
# ---------------------------------------------------------------------------


class TestLLMRouterNormalRoute:
    """Route returns a valid RouteDecision from different LLM response formats."""

    @pytest.mark.asyncio
    async def test_route_with_dict_response(self) -> None:
        """LLM returns a plain dict — should be converted to RouteDecision."""
        fake = FakeLLMProvider(
            response={
                "persona": "coder",
                "tool_scope": ["echo", "github_pr"],
                "autonomy": "semi",
                "urgency": "normal",
                "confidence": 0.92,
                "reasoning": "Code refactoring task.",
            }
        )
        router = LLMRouter(llm_provider=fake, temperature=0.0)
        decision = await router.route(
            envelope=_make_envelope(),
            session_state=_make_session(),
            surface_policy=_make_policy(),
            memory_context=[],
        )
        assert decision.persona == "coder"
        assert decision.autonomy == "semi"
        assert decision.confidence == 0.92

    @pytest.mark.asyncio
    async def test_route_with_route_decision_response(self) -> None:
        """LLM returns a RouteDecision instance directly (MockLLMProvider-style)."""
        rd = RouteDecision(
            persona="researcher",
            tool_scope=["echo"],
            autonomy="semi",
            urgency="low",
            confidence=0.88,
            reasoning="Academic research task.",
        )
        fake = FakeLLMProvider(response=rd)
        router = LLMRouter(llm_provider=fake)
        decision = await router.route(
            envelope=_make_envelope("Find papers on transformers"),
            session_state=_make_session(),
            surface_policy=_make_policy(),
            memory_context=[],
        )
        assert decision.persona == "researcher"
        assert decision.confidence == 0.88

    @pytest.mark.asyncio
    async def test_route_with_json_string_response(self) -> None:
        """LLM returns a raw JSON string — should be parsed."""
        json_str = json.dumps(
            {
                "persona": "ops",
                "tool_scope": ["echo"],
                "autonomy": "supervised",
                "urgency": "high",
                "confidence": 0.97,
                "reasoning": "Production incident on Slack.",
            }
        )
        fake = FakeLLMProvider(response=json_str)
        router = LLMRouter(llm_provider=fake)
        decision = await router.route(
            envelope=_make_envelope("URGENT: production outage", surface_type="slack"),
            session_state=_make_session(),
            surface_policy=_make_policy(
                default_autonomy="supervised", urgency="high", is_urgent=True
            ),
            memory_context=[],
        )
        assert decision.persona == "ops"
        assert decision.urgency == "high"
        assert decision.autonomy == "supervised"


# ---------------------------------------------------------------------------
# Autonomy capping
# ---------------------------------------------------------------------------


class TestAutonomyCapping:
    @pytest.mark.asyncio
    async def test_autonomy_capped_by_policy(self) -> None:
        """When LLM proposes 'full' but policy ceiling is 'supervised', autonomy is downgraded."""
        fake = FakeLLMProvider(
            response={
                "persona": "coder",
                "tool_scope": ["echo"],
                "autonomy": "full",
                "urgency": "normal",
                "confidence": 0.9,
                "reasoning": "Wants full autonomy.",
            }
        )
        router = LLMRouter(llm_provider=fake)
        decision = await router.route(
            envelope=_make_envelope(),
            session_state=_make_session(),
            surface_policy=_make_policy(default_autonomy="supervised"),
            memory_context=[],
        )
        assert decision.autonomy == "supervised"

    @pytest.mark.asyncio
    async def test_autonomy_not_capped_when_below_ceiling(self) -> None:
        """When LLM proposes 'read_only' and policy ceiling is 'full', no capping occurs."""
        fake = FakeLLMProvider(
            response={
                "persona": "researcher",
                "tool_scope": ["echo"],
                "autonomy": "read_only",
                "urgency": "low",
                "confidence": 0.85,
                "reasoning": "Read-only research.",
            }
        )
        router = LLMRouter(llm_provider=fake)
        decision = await router.route(
            envelope=_make_envelope("Find papers"),
            session_state=_make_session(),
            surface_policy=_make_policy(default_autonomy="full"),
            memory_context=[],
        )
        assert decision.autonomy == "read_only"

    @pytest.mark.asyncio
    async def test_semi_capped_to_read_only(self) -> None:
        """Policy ceiling read_only caps proposed semi."""
        fake = FakeLLMProvider(
            response={
                "persona": "writer",
                "tool_scope": ["echo"],
                "autonomy": "semi",
                "urgency": "normal",
                "confidence": 0.8,
                "reasoning": "Writing docs.",
            }
        )
        router = LLMRouter(llm_provider=fake)
        decision = await router.route(
            envelope=_make_envelope(),
            session_state=_make_session(),
            surface_policy=_make_policy(default_autonomy="read_only"),
            memory_context=[],
        )
        assert decision.autonomy == "read_only"


# ---------------------------------------------------------------------------
# Fallback behavior
# ---------------------------------------------------------------------------


class TestFallbackBehavior:
    @pytest.mark.asyncio
    async def test_fallback_on_llm_exception(self) -> None:
        """When the LLM raises, router returns the static fallback decision."""
        fake = FakeLLMProvider(raise_exc=RuntimeError("LLM is down"))
        router = LLMRouter(llm_provider=fake)
        decision = await router.route(
            envelope=_make_envelope(),
            session_state=_make_session(),
            surface_policy=_make_policy(),
            memory_context=[],
        )
        assert decision.persona == _FALLBACK_DECISION.persona
        assert decision.confidence == 0.0
        assert "fallback" in decision.reasoning.lower()

    @pytest.mark.asyncio
    async def test_fallback_on_invalid_json_string(self) -> None:
        """LLM returns an invalid JSON string — should fallback."""
        fake = FakeLLMProvider(response="not valid json {{{")
        router = LLMRouter(llm_provider=fake)
        decision = await router.route(
            envelope=_make_envelope(),
            session_state=_make_session(),
            surface_policy=_make_policy(),
            memory_context=[],
        )
        assert decision.confidence == 0.0

    @pytest.mark.asyncio
    async def test_fallback_on_unexpected_type(self) -> None:
        """LLM returns an unexpected type (int) — should fallback."""
        fake = FakeLLMProvider(response=42)
        router = LLMRouter(llm_provider=fake)
        decision = await router.route(
            envelope=_make_envelope(),
            session_state=_make_session(),
            surface_policy=_make_policy(),
            memory_context=[],
        )
        assert decision.confidence == 0.0

    @pytest.mark.asyncio
    async def test_raise_on_parse_error_mode(self) -> None:
        """When raise_on_parse_error=True, parsing failures propagate as exceptions."""
        fake = FakeLLMProvider(response=42)
        router = LLMRouter(llm_provider=fake, raise_on_parse_error=True)
        with pytest.raises(ValueError, match="unexpected response type"):
            await router.route(
                envelope=_make_envelope(),
                session_state=_make_session(),
                surface_policy=_make_policy(),
                memory_context=[],
            )

    @pytest.mark.asyncio
    async def test_raise_on_llm_exception_when_flag_set(self) -> None:
        """When raise_on_parse_error=True and LLM raises, exception propagates."""
        fake = FakeLLMProvider(raise_exc=RuntimeError("boom"))
        router = LLMRouter(llm_provider=fake, raise_on_parse_error=True)
        with pytest.raises(RuntimeError, match="boom"):
            await router.route(
                envelope=_make_envelope(),
                session_state=_make_session(),
                surface_policy=_make_policy(),
                memory_context=[],
            )


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------


class TestPromptConstruction:
    def test_prompt_contains_few_shot_exemplars(self) -> None:
        prompt = _build_prompt(
            envelope=_make_envelope(),
            session_state=_make_session(),
            surface_policy=_make_policy(),
            memory_context=[],
        )
        assert "FEW-SHOT ROUTING EXAMPLES" in prompt
        # Check all 5 exemplars appear
        for ex in _FEW_SHOT_EXEMPLARS:
            assert ex["message"] in prompt

    def test_prompt_contains_surface_info(self) -> None:
        prompt = _build_prompt(
            envelope=_make_envelope(surface_type="telegram"),
            session_state=_make_session(),
            surface_policy=_make_policy(),
            memory_context=[],
        )
        assert "telegram" in prompt
        assert "CURRENT REQUEST" in prompt

    def test_prompt_contains_user_message(self) -> None:
        prompt = _build_prompt(
            envelope=_make_envelope(raw_text="Deploy to production"),
            session_state=_make_session(),
            surface_policy=_make_policy(),
            memory_context=[],
        )
        assert "Deploy to production" in prompt

    def test_prompt_contains_session_history(self) -> None:
        history = [
            {"persona": "coder", "user_text": "Fix the bug in auth module"},
            {"persona": "ops", "user_text": "Check server status"},
        ]
        prompt = _build_prompt(
            envelope=_make_envelope(),
            session_state=_make_session(history=history, active_persona="coder"),
            surface_policy=_make_policy(),
            memory_context=[],
        )
        assert "Fix the bug in auth module" in prompt
        assert "Previously active persona: coder" in prompt

    def test_prompt_contains_memory_context(self) -> None:
        mem = _make_memory(summary="Deployed staging environment with k8s")
        prompt = _build_prompt(
            envelope=_make_envelope(),
            session_state=_make_session(),
            surface_policy=_make_policy(),
            memory_context=[mem],
        )
        assert "Deployed staging environment" in prompt

    def test_prompt_contains_policy_info(self) -> None:
        prompt = _build_prompt(
            envelope=_make_envelope(),
            session_state=_make_session(),
            surface_policy=_make_policy(
                default_autonomy="supervised", urgency="high", is_urgent=True
            ),
            memory_context=[],
        )
        assert "autonomy_ceiling=supervised" in prompt
        assert "is_urgent=True" in prompt


# ---------------------------------------------------------------------------
# LLM provider call forwarding
# ---------------------------------------------------------------------------


class TestLLMProviderCallForwarding:
    @pytest.mark.asyncio
    async def test_temperature_forwarded(self) -> None:
        """The configured temperature is passed to the LLM provider."""
        fake = FakeLLMProvider(
            response=RouteDecision(
                persona="coder",
                tool_scope=["echo"],
                autonomy="semi",
                urgency="normal",
                confidence=0.9,
                reasoning="test",
            )
        )
        router = LLMRouter(llm_provider=fake, temperature=0.3)
        await router.route(
            envelope=_make_envelope(),
            session_state=_make_session(),
            surface_policy=_make_policy(),
            memory_context=[],
        )
        assert len(fake.calls) == 1
        assert fake.calls[0]["temperature"] == 0.3

    @pytest.mark.asyncio
    async def test_schema_is_route_decision(self) -> None:
        """The schema passed to structured() is RouteDecision."""
        fake = FakeLLMProvider(
            response=RouteDecision(
                persona="coder",
                tool_scope=["echo"],
                autonomy="semi",
                urgency="normal",
                confidence=0.9,
                reasoning="test",
            )
        )
        router = LLMRouter(llm_provider=fake)
        await router.route(
            envelope=_make_envelope(),
            session_state=_make_session(),
            surface_policy=_make_policy(),
            memory_context=[],
        )
        assert fake.calls[0]["schema"] is RouteDecision

    @pytest.mark.asyncio
    async def test_system_prompt_passed(self) -> None:
        """The system prompt is passed to the LLM provider."""
        fake = FakeLLMProvider(
            response=RouteDecision(
                persona="coder",
                tool_scope=["echo"],
                autonomy="semi",
                urgency="normal",
                confidence=0.9,
                reasoning="test",
            )
        )
        router = LLMRouter(llm_provider=fake)
        await router.route(
            envelope=_make_envelope(),
            session_state=_make_session(),
            surface_policy=_make_policy(),
            memory_context=[],
        )
        assert "routing engine" in fake.calls[0]["system"].lower()


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    @pytest.mark.asyncio
    async def test_empty_text(self) -> None:
        """Router handles empty user input gracefully."""
        fake = FakeLLMProvider(
            response={
                "persona": "coder",
                "tool_scope": ["echo"],
                "autonomy": "semi",
                "urgency": "normal",
                "confidence": 0.5,
                "reasoning": "Empty input, defaulting.",
            }
        )
        router = LLMRouter(llm_provider=fake)
        decision = await router.route(
            envelope=_make_envelope(raw_text=""),
            session_state=_make_session(),
            surface_policy=_make_policy(),
            memory_context=[],
        )
        assert decision.persona == "coder"

    @pytest.mark.asyncio
    async def test_very_long_text(self) -> None:
        """Router handles extremely long user input without crashing."""
        long_text = "refactor " * 5000
        fake = FakeLLMProvider(
            response={
                "persona": "coder",
                "tool_scope": ["echo"],
                "autonomy": "semi",
                "urgency": "normal",
                "confidence": 0.7,
                "reasoning": "Long code task.",
            }
        )
        router = LLMRouter(llm_provider=fake)
        decision = await router.route(
            envelope=_make_envelope(raw_text=long_text),
            session_state=_make_session(),
            surface_policy=_make_policy(),
            memory_context=[],
        )
        assert decision.persona == "coder"

    @pytest.mark.asyncio
    async def test_dict_missing_optional_fields(self) -> None:
        """Dict response missing tool_scope still parses (defaults apply)."""
        fake = FakeLLMProvider(
            response={
                "persona": "writer",
                "autonomy": "full",
                "urgency": "normal",
                "confidence": 0.8,
                "reasoning": "Writing task.",
            }
        )
        router = LLMRouter(llm_provider=fake)
        decision = await router.route(
            envelope=_make_envelope(),
            session_state=_make_session(),
            surface_policy=_make_policy(default_autonomy="full"),
            memory_context=[],
        )
        assert decision.persona == "writer"
        assert decision.tool_scope == []

    @pytest.mark.asyncio
    async def test_json_string_with_whitespace(self) -> None:
        """JSON string response with leading/trailing whitespace is handled."""
        json_str = (
            "  \n"
            + json.dumps(
                {
                    "persona": "ops",
                    "tool_scope": ["echo"],
                    "autonomy": "supervised",
                    "urgency": "high",
                    "confidence": 0.95,
                    "reasoning": "Ops task.",
                }
            )
            + "  \n"
        )
        fake = FakeLLMProvider(response=json_str)
        router = LLMRouter(llm_provider=fake)
        decision = await router.route(
            envelope=_make_envelope(),
            session_state=_make_session(),
            surface_policy=_make_policy(default_autonomy="supervised"),
            memory_context=[],
        )
        assert decision.persona == "ops"


# ---------------------------------------------------------------------------
# RouterRegistry integration
# ---------------------------------------------------------------------------


class TestRouterRegistryIntegration:
    def setup_method(self) -> None:
        RouterRegistry.reset()

    def test_llm_registered_in_defaults(self) -> None:
        """After register_defaults(), 'llm' key exists in the registry."""
        RouterRegistry.register_defaults()
        available = RouterRegistry.list_available()
        assert "llm" in available

    def test_llm_router_instantiates_from_registry(self) -> None:
        """RouterRegistry.get('llm') returns an LLMRouter instance."""
        RouterRegistry.register_defaults()
        # This will try to use LLMProviderRegistry.get("default"), which needs
        # mock defaults registered first.
        from personas_runtime.base import LLMProviderRegistry

        LLMProviderRegistry.register_defaults()
        router = RouterRegistry.get("llm")
        assert isinstance(router, LLMRouter)

    def test_llm_router_register_classmethod(self) -> None:
        """LLMRouter.register() adds 'llm' to the RouterRegistry."""
        LLMRouter.register()
        assert "llm" in RouterRegistry.list_available()

    def teardown_method(self) -> None:
        RouterRegistry.reset()


# ---------------------------------------------------------------------------
# Few-shot exemplars validation
# ---------------------------------------------------------------------------


class TestFewShotExemplars:
    def test_exemplars_exist(self) -> None:
        assert len(_FEW_SHOT_EXEMPLARS) >= 4

    def test_exemplars_have_required_keys(self) -> None:
        for ex in _FEW_SHOT_EXEMPLARS:
            assert "surface" in ex
            assert "message" in ex
            assert "decision" in ex
            d = ex["decision"]
            assert "persona" in d
            assert "autonomy" in d
            assert "confidence" in d

    def test_exemplars_cover_all_personas(self) -> None:
        personas = {ex["decision"]["persona"] for ex in _FEW_SHOT_EXEMPLARS}
        assert {"coder", "researcher", "ops", "writer"}.issubset(personas)


# ---------------------------------------------------------------------------
# ADR-012 LLMResponse contract tests
# ---------------------------------------------------------------------------


class TestLLMResponseContract:
    @pytest.mark.asyncio
    async def test_llm_response_parsed_route_decision(self) -> None:
        rd = RouteDecision(
            persona="researcher",
            tool_scope=["echo"],
            autonomy="semi",
            urgency="low",
            confidence=0.91,
            reasoning="Literature search.",
        )
        fake = FakeLLMProvider(response=LLMResponse(parsed=rd))
        router = LLMRouter(llm_provider=fake)
        decision = await router.route(
            envelope=_make_envelope("Find papers on transformers"),
            session_state=_make_session(),
            surface_policy=_make_policy(default_autonomy="full"),
            memory_context=[],
        )
        assert decision == rd

    @pytest.mark.asyncio
    async def test_llm_response_parsed_dict(self) -> None:
        fake = FakeLLMProvider(
            response=LLMResponse(
                parsed={
                    "persona": "ops",
                    "tool_scope": ["echo"],
                    "autonomy": "full",
                    "urgency": "high",
                    "confidence": 0.96,
                    "reasoning": "Production outage.",
                }
            )
        )
        router = LLMRouter(llm_provider=fake)
        decision = await router.route(
            envelope=_make_envelope("URGENT outage", surface_type="slack"),
            session_state=_make_session(),
            surface_policy=_make_policy(default_autonomy="supervised"),
            memory_context=[],
        )
        assert decision.persona == "ops"
        assert decision.autonomy == "supervised"
        assert decision.confidence == 0.96

    @pytest.mark.asyncio
    async def test_llm_response_payload_alias(self) -> None:
        fake = FakeLLMProvider(
            response=LLMResponse.model_validate(
                {
                    "payload": {
                        "persona": "writer",
                        "tool_scope": ["echo"],
                        "autonomy": "semi",
                        "urgency": "normal",
                        "confidence": 0.89,
                        "reasoning": "Release notes.",
                    }
                }
            )
        )
        router = LLMRouter(llm_provider=fake)
        decision = await router.route(
            envelope=_make_envelope("Write release notes"),
            session_state=_make_session(),
            surface_policy=_make_policy(default_autonomy="full"),
            memory_context=[],
        )
        assert decision.persona == "writer"
        assert decision.confidence == 0.89

    @pytest.mark.asyncio
    async def test_llm_response_text_json(self) -> None:
        json_str = json.dumps(
            {
                "persona": "coder",
                "tool_scope": ["echo", "github_pr"],
                "autonomy": "semi",
                "urgency": "normal",
                "confidence": 0.93,
                "reasoning": "Refactor code.",
            }
        )
        fake = FakeLLMProvider(response=LLMResponse(text=json_str))
        router = LLMRouter(llm_provider=fake)
        decision = await router.route(
            envelope=_make_envelope("Refactor auth module"),
            session_state=_make_session(),
            surface_policy=_make_policy(default_autonomy="full"),
            memory_context=[],
        )
        assert decision.persona == "coder"
        assert decision.tool_scope == ["echo", "github_pr"]

    @pytest.mark.asyncio
    async def test_empty_llm_response_falls_back(self) -> None:
        fake = FakeLLMProvider(response=LLMResponse())
        router = LLMRouter(llm_provider=fake)
        decision = await router.route(
            envelope=_make_envelope(),
            session_state=_make_session(),
            surface_policy=_make_policy(),
            memory_context=[],
        )
        assert decision == _FALLBACK_DECISION

    @pytest.mark.asyncio
    async def test_malformed_llm_response_raises_when_configured(self) -> None:
        fake = FakeLLMProvider(response=LLMResponse(text="{not-valid-json"))
        router = LLMRouter(llm_provider=fake, raise_on_parse_error=True)
        with pytest.raises(json.JSONDecodeError):
            await router.route(
                envelope=_make_envelope(),
                session_state=_make_session(),
                surface_policy=_make_policy(),
                memory_context=[],
            )

    @pytest.mark.asyncio
    async def test_mock_llm_provider_integration(self) -> None:
        from personas_runtime.mock_llm import MockLLMProvider

        router = LLMRouter(llm_provider=MockLLMProvider())
        decision = await router.route(
            envelope=_make_envelope("Hello"),
            session_state=_make_session(),
            surface_policy=_make_policy(),
            memory_context=[],
        )
        # MockLLMProvider returns {"result": ...} when schema() cannot be instantiated
        # without required fields, so LLMRouter safely falls back.
        assert isinstance(decision, RouteDecision)
        assert decision == _FALLBACK_DECISION
