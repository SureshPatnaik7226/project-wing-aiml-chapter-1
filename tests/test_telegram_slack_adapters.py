"""Unit tests for the Telegram and Slack surface adapters (Issue #2 – A1).

Tests are grouped by adapter and cover:
- Normal / happy-path payloads.
- Missing fields (safe defaults must be returned).
- Malformed/empty payloads.
- Telegram bot-command detection (/start, /reset, unknown commands).
- Slack URL-verification challenge handling.
- Slack mention / event-callback payloads.
- supports_markdown flag correctness per surface.
- adapter_registry lookup (valid and invalid surface names).

All tests are pure-Python; no network calls or external services are needed.
"""

from __future__ import annotations

from typing import Any, Dict

import pytest
from contracts.models import (
    ActionRequest,
    ApprovalRequest,
    Response,
    RouteDecision,
    SurfaceContext,
)
from surfaces_telegram_slack.adapter import SlackAdapter, TelegramAdapter, _extract_telegram_command
from surfaces_telegram_slack.adapter_registry import ADAPTERS, get_adapter, get_adapter_instance

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_TELEGRAM = TelegramAdapter()
_SLACK = SlackAdapter()


def _make_telegram_payload(
    update_id: int = 1,
    user_id: int = 42,
    chat_id: int = 777,
    text: str = "hello",
) -> dict:
    return {
        "update_id": update_id,
        "message": {
            "message_id": 1,
            "from": {"id": user_id, "username": "testuser"},
            "chat": {"id": chat_id, "type": "private"},
            "date": 1730000000,
            "text": text,
        },
    }


def _make_slack_event_payload(
    user: str = "U111",
    text: str = "hello slack",
    channel: str = "C222",
    event_id: str = "EV123",
) -> dict:
    return {
        "type": "event_callback",
        "event_id": event_id,
        "event": {
            "type": "message",
            "user": user,
            "text": text,
            "ts": "1730000000.000200",
            "channel": channel,
        },
    }


# ===========================================================================
# _extract_telegram_command (module-level helper)
# ===========================================================================


class TestExtractTelegramCommand:
    def test_start_command(self) -> None:
        assert _extract_telegram_command("/start") == "/start"

    def test_reset_command(self) -> None:
        assert _extract_telegram_command("/reset") == "/reset"

    def test_command_with_arguments(self) -> None:
        assert _extract_telegram_command("/reset please do it") == "/reset"

    def test_command_with_at_suffix(self) -> None:
        # Telegram sometimes includes the bot username: /start@mybot
        assert _extract_telegram_command("/start@mybot") == "/start"

    def test_unknown_command_still_extracted(self) -> None:
        # Any leading / text is treated as a command token.
        assert _extract_telegram_command("/help") == "/help"

    def test_non_command_text_returns_none(self) -> None:
        assert _extract_telegram_command("hello world") is None

    def test_empty_string_returns_none(self) -> None:
        assert _extract_telegram_command("") is None


# ===========================================================================
# TelegramAdapter
# ===========================================================================


class TestTelegramAdapterParseInbound:
    # ── happy path ──────────────────────────────────────────────────────────

    def test_normal_payload_required_keys(self) -> None:
        result = _TELEGRAM.parse_inbound(_make_telegram_payload())
        assert result["surface_type"] == "telegram"
        assert result["external_user_id"] == "42"
        assert result["text"] == "hello"
        assert result["client_id"] == "telegram-bot-gateway"
        assert result["channel_id"] == "777"
        assert result["is_interactive"] is True
        assert result["supports_markdown"] is False

    def test_normal_payload_no_command(self) -> None:
        result = _TELEGRAM.parse_inbound(_make_telegram_payload(text="just some text"))
        assert result["command"] is None

    def test_start_command_detected(self) -> None:
        result = _TELEGRAM.parse_inbound(_make_telegram_payload(text="/start"))
        assert result["command"] == "/start"

    def test_reset_command_detected(self) -> None:
        result = _TELEGRAM.parse_inbound(_make_telegram_payload(text="/reset"))
        assert result["command"] == "/reset"

    def test_command_with_trailing_args(self) -> None:
        result = _TELEGRAM.parse_inbound(_make_telegram_payload(text="/reset now please"))
        assert result["command"] == "/reset"
        assert result["text"] == "/reset now please"

    def test_raw_update_preserved(self) -> None:
        payload = _make_telegram_payload()
        result = _TELEGRAM.parse_inbound(payload)
        assert result["raw_update"] is payload

    # ── missing / malformed fields ───────────────────────────────────────────

    def test_missing_from_field_uses_default_user(self) -> None:
        payload: Dict[str, Any] = {"message": {"text": "hi"}}
        result = _TELEGRAM.parse_inbound(payload)
        assert result["external_user_id"] == "telegram-user"

    def test_missing_chat_field_uses_default_channel(self) -> None:
        payload: Dict[str, Any] = {"message": {"text": "hi"}}
        result = _TELEGRAM.parse_inbound(payload)
        assert result["channel_id"] == "chat-001"

    def test_missing_text_field_uses_empty_string(self) -> None:
        payload: Dict[str, Any] = {"message": {}}
        result = _TELEGRAM.parse_inbound(payload)
        assert result["text"] == ""
        assert result["command"] is None

    def test_empty_payload_returns_safe_defaults(self) -> None:
        result = _TELEGRAM.parse_inbound({})
        # When no ``message`` key, the adapter treats payload as msg.
        assert result["surface_type"] == "telegram"
        assert result["client_id"] == "telegram-bot-gateway"
        assert result["supports_markdown"] is False

    def test_bare_message_dict_accepted(self) -> None:
        """Telegram legacy: payload IS the message (no ``update_id`` wrapper)."""
        bare = {
            "from": {"id": 99},
            "chat": {"id": 55},
            "text": "bare",
        }
        result = _TELEGRAM.parse_inbound(bare)
        assert result["external_user_id"] == "99"
        assert result["channel_id"] == "55"
        assert result["text"] == "bare"

    # ── supports_markdown constant ───────────────────────────────────────────

    def test_supports_markdown_is_false(self) -> None:
        result = _TELEGRAM.parse_inbound(_make_telegram_payload())
        assert result["supports_markdown"] is False


# ===========================================================================
# SlackAdapter
# ===========================================================================


class TestSlackAdapterParseInbound:
    # ── URL verification challenge ───────────────────────────────────────────

    def test_challenge_payload_returns_challenge_key(self) -> None:
        payload = {"type": "url_verification", "challenge": "abc123XYZ"}
        result = _SLACK.parse_inbound(payload)
        assert result["challenge"] == "abc123XYZ"
        assert result["surface_type"] == "slack"

    def test_challenge_payload_text_is_empty(self) -> None:
        payload = {"type": "url_verification", "challenge": "token"}
        result = _SLACK.parse_inbound(payload)
        assert result["text"] == ""

    def test_challenge_payload_is_not_interactive(self) -> None:
        payload = {"type": "url_verification", "challenge": "token"}
        result = _SLACK.parse_inbound(payload)
        assert result["is_interactive"] is False

    def test_challenge_payload_has_client_id(self) -> None:
        payload = {"type": "url_verification", "challenge": "token"}
        result = _SLACK.parse_inbound(payload)
        assert result["client_id"] == "slack-bot-gateway"

    # ── normal event callback ────────────────────────────────────────────────

    def test_normal_event_required_keys(self) -> None:
        result = _SLACK.parse_inbound(_make_slack_event_payload())
        assert result["surface_type"] == "slack"
        assert result["external_user_id"] == "U111"
        assert result["text"] == "hello slack"
        assert result["client_id"] == "slack-bot-gateway"
        assert result["channel_id"] == "C222"
        assert result["is_interactive"] is True
        assert result["supports_markdown"] is True

    def test_mention_event_text_preserved(self) -> None:
        text = "<@UBOT123> please do something"
        result = _SLACK.parse_inbound(_make_slack_event_payload(text=text))
        assert result["text"] == text

    def test_raw_event_preserved(self) -> None:
        payload = _make_slack_event_payload()
        result = _SLACK.parse_inbound(payload)
        assert result["raw_event"] is payload

    # ── missing / malformed fields ───────────────────────────────────────────

    def test_missing_event_key_falls_back_to_payload(self) -> None:
        """If no ``event`` key, the top-level dict is treated as the event."""
        payload = {"user": "U999", "text": "direct", "channel": "C000"}
        result = _SLACK.parse_inbound(payload)
        assert result["external_user_id"] == "U999"
        assert result["text"] == "direct"
        assert result["channel_id"] == "C000"

    def test_missing_user_uses_default(self) -> None:
        payload = {"event": {"text": "hi", "channel": "C001"}}
        result = _SLACK.parse_inbound(payload)
        assert result["external_user_id"] == "slack-user"

    def test_missing_channel_uses_default(self) -> None:
        payload = {"event": {"user": "U1", "text": "hi"}}
        result = _SLACK.parse_inbound(payload)
        assert result["channel_id"] == "C001"

    def test_missing_text_uses_empty_string(self) -> None:
        payload = {"event": {"user": "U1", "channel": "C1"}}
        result = _SLACK.parse_inbound(payload)
        assert result["text"] == ""

    def test_empty_payload_returns_safe_defaults(self) -> None:
        result = _SLACK.parse_inbound({})
        assert result["surface_type"] == "slack"
        assert result["client_id"] == "slack-bot-gateway"

    # ── supports_markdown constant ───────────────────────────────────────────

    def test_supports_markdown_is_true(self) -> None:
        result = _SLACK.parse_inbound(_make_slack_event_payload())
        assert result["supports_markdown"] is True


# ===========================================================================
# adapter_registry
# ===========================================================================


class TestAdapterRegistry:
    def test_telegram_key_present(self) -> None:
        assert "telegram" in ADAPTERS

    def test_slack_key_present(self) -> None:
        assert "slack" in ADAPTERS

    def test_get_adapter_telegram_is_callable(self) -> None:
        fn = get_adapter("telegram")
        assert callable(fn)

    def test_get_adapter_slack_is_callable(self) -> None:
        fn = get_adapter("slack")
        assert callable(fn)

    def test_get_adapter_telegram_returns_dict(self) -> None:
        fn = get_adapter("telegram")
        result = fn(_make_telegram_payload())
        assert isinstance(result, dict)
        assert result["surface_type"] == "telegram"

    def test_get_adapter_slack_returns_dict(self) -> None:
        fn = get_adapter("slack")
        result = fn(_make_slack_event_payload())
        assert isinstance(result, dict)
        assert result["surface_type"] == "slack"

    def test_unknown_surface_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="Unknown surface adapter"):
            get_adapter("whatsapp")

    def test_unknown_surface_error_message_lists_available(self) -> None:
        with pytest.raises(ValueError, match="slack"):
            get_adapter("nonexistent")


# ===========================================================================
# Approval Buttons & Callback Parsing Helpers
# ===========================================================================


def _make_approval_response() -> Response:
    return Response(
        reply_text="Needs approval",
        persona_used="ops",
        route_decision=RouteDecision(
            persona="ops",
            confidence=0.9,
            reasoning="Destructive action",
        ),
        routing_explanation="Summoned ops because destructive",
        session_id="test-session",
        status="pending_approval",
        pending_approval=ApprovalRequest(
            request_id="req-abc-123",
            action=ActionRequest(
                call_id="call-1",
                tool_name="rm_database",
                arguments={"target": "prod"},
                caller_persona="ops",
            ),
            risk_level="high",
            reason="This will delete the production database",
        ),
    )


def _make_normal_response() -> Response:
    return Response(
        reply_text="All good",
        persona_used="coder",
        route_decision=RouteDecision(
            persona="coder",
            confidence=0.95,
            reasoning="Code question",
        ),
        routing_explanation="Summoned coder",
        session_id="test-session",
        status="complete",
    )


# ===========================================================================
# Telegram Approval Outbound & Callback Parsing
# ===========================================================================


class TestTelegramApprovalOutbound:
    def test_pending_approval_has_reply_markup(self) -> None:
        adapter = TelegramAdapter()
        result = adapter.format_outbound(_make_approval_response())
        assert "reply_markup" in result
        assert "inline_keyboard" in result["reply_markup"]

    def test_pending_approval_buttons_have_correct_callback_data(self) -> None:
        adapter = TelegramAdapter()
        result = adapter.format_outbound(_make_approval_response())
        buttons = result["reply_markup"]["inline_keyboard"][0]
        assert len(buttons) == 2
        assert buttons[0]["callback_data"] == "appr:req-abc-123:approve"
        assert buttons[1]["callback_data"] == "appr:req-abc-123:deny"

    def test_pending_approval_text_contains_reason(self) -> None:
        adapter = TelegramAdapter()
        result = adapter.format_outbound(_make_approval_response())
        assert "delete the production database" in result["text"]

    def test_normal_response_no_reply_markup(self) -> None:
        adapter = TelegramAdapter()
        result = adapter.format_outbound(_make_normal_response())
        assert "reply_markup" not in result


class TestTelegramCallbackParsing:
    def test_approve_callback(self) -> None:
        adapter = TelegramAdapter()
        payload = {"callback_query": {"data": "appr:req-abc-123:approve", "from": {"id": 99}}}
        result = adapter.parse_callback(payload)
        assert result["request_id"] == "req-abc-123"
        assert result["decision"] == "approve"
        assert result["approved"] is True
        assert result["user_id"] == "99"
        assert result["surface"] == "telegram"

    def test_deny_callback(self) -> None:
        adapter = TelegramAdapter()
        payload = {"callback_query": {"data": "appr:req-xyz:deny", "from": {"id": 42}}}
        result = adapter.parse_callback(payload)
        assert result["decision"] == "deny"
        assert result["approved"] is False

    def test_missing_callback_query(self) -> None:
        adapter = TelegramAdapter()
        result = adapter.parse_callback({})
        assert "error" in result

    def test_malformed_data(self) -> None:
        adapter = TelegramAdapter()
        payload = {"callback_query": {"data": "invalid", "from": {"id": 1}}}
        result = adapter.parse_callback(payload)
        assert "error" in result

    def test_unknown_decision(self) -> None:
        adapter = TelegramAdapter()
        payload = {"callback_query": {"data": "appr:req-1:maybe", "from": {"id": 1}}}
        result = adapter.parse_callback(payload)
        assert "error" in result


# ===========================================================================
# Slack Approval Outbound & Callback Parsing
# ===========================================================================


class TestSlackApprovalOutbound:
    def test_pending_approval_has_actions_block(self) -> None:
        adapter = SlackAdapter()
        result = adapter.format_outbound(_make_approval_response())
        action_blocks = [b for b in result["blocks"] if b["type"] == "actions"]
        assert len(action_blocks) == 1

    def test_pending_approval_buttons_have_correct_values(self) -> None:
        adapter = SlackAdapter()
        result = adapter.format_outbound(_make_approval_response())
        action_block = [b for b in result["blocks"] if b["type"] == "actions"][0]
        elements = action_block["elements"]
        assert len(elements) == 2
        assert elements[0]["value"] == "appr:req-abc-123:approve"
        assert elements[1]["value"] == "appr:req-abc-123:deny"

    def test_pending_approval_text_contains_reason(self) -> None:
        adapter = SlackAdapter()
        result = adapter.format_outbound(_make_approval_response())
        section_blocks = [b for b in result["blocks"] if b["type"] == "section"]
        section_text = section_blocks[0]["text"]["text"]
        assert "delete the production database" in section_text

    def test_normal_response_no_actions_block(self) -> None:
        adapter = SlackAdapter()
        result = adapter.format_outbound(_make_normal_response())
        action_blocks = [b for b in result["blocks"] if b["type"] == "actions"]
        assert len(action_blocks) == 0


class TestSlackCallbackParsing:
    def test_approve_callback(self) -> None:
        adapter = SlackAdapter()
        payload = {
            "actions": [{"action_id": "approval_approve", "value": "appr:req-abc-123:approve"}],
            "user": {"id": "U999"},
        }
        result = adapter.parse_callback(payload)
        assert result["request_id"] == "req-abc-123"
        assert result["decision"] == "approve"
        assert result["approved"] is True
        assert result["user_id"] == "U999"
        assert result["surface"] == "slack"

    def test_deny_callback(self) -> None:
        adapter = SlackAdapter()
        payload = {
            "actions": [{"action_id": "approval_deny", "value": "appr:req-xyz:deny"}],
            "user": {"id": "U111"},
        }
        result = adapter.parse_callback(payload)
        assert result["decision"] == "deny"
        assert result["approved"] is False

    def test_missing_actions(self) -> None:
        adapter = SlackAdapter()
        result = adapter.parse_callback({})
        assert "error" in result

    def test_malformed_value(self) -> None:
        adapter = SlackAdapter()
        payload = {"actions": [{"value": "bad"}], "user": {"id": "U1"}}
        result = adapter.parse_callback(payload)
        assert "error" in result

    def test_unknown_decision(self) -> None:
        adapter = SlackAdapter()
        payload = {"actions": [{"value": "appr:req-1:maybe"}], "user": {"id": "U1"}}
        result = adapter.parse_callback(payload)
        assert "error" in result


# ===========================================================================
# Surface-Capability-Aware Outbound Formatting & Webhook Integration
# ===========================================================================


class TestOutboundSurfaceCapabilities:
    def test_telegram_strips_markdown_by_default(self) -> None:
        resp = Response(
            reply_text="Check **bold** and `code` and [link](https://example.com)",
            persona_used="coder",
            route_decision=RouteDecision(persona="coder", confidence=0.9, reasoning="Test"),
            routing_explanation="Summoned **coder**",
            session_id="s1",
            status="complete",
        )
        out = TelegramAdapter().format_outbound(resp)
        assert out["parse_mode"] is None
        assert "**" not in out["text"]
        assert "`" not in out["text"]
        assert "bold" in out["text"]
        assert "link" in out["text"]

    def test_telegram_preserves_markdown_when_surface_supports_it(self) -> None:
        ctx = SurfaceContext(
            surface_type="telegram",
            client_id="tg-md",
            supports_markdown=True,
        )
        resp = Response(
            reply_text="Check **bold** and `code`",
            persona_used="coder",
            route_decision=RouteDecision(persona="coder", confidence=0.9, reasoning="Test"),
            routing_explanation="Summoned coder",
            session_id="s1",
            status="complete",
        )
        out = TelegramAdapter().format_outbound(resp, surface_context=ctx)
        assert out["parse_mode"] == "Markdown"
        assert "**bold**" in out["text"]

    def test_slack_uses_plain_text_when_markdown_disabled(self) -> None:
        ctx = SurfaceContext(
            surface_type="slack",
            client_id="slack-plain",
            supports_markdown=False,
        )
        resp = Response(
            reply_text="Hello **world**",
            persona_used="coder",
            route_decision=RouteDecision(persona="coder", confidence=0.9, reasoning="Test"),
            routing_explanation="Summoned coder",
            session_id="s1",
            status="complete",
        )
        out = SlackAdapter().format_outbound(resp, surface_context=ctx)
        assert out["blocks"][0]["elements"][0]["type"] == "plain_text"
        assert out["blocks"][1]["text"]["type"] == "plain_text"
        assert "**" not in out["text"]

    def test_get_adapter_instance_returns_adapters(self) -> None:
        assert isinstance(get_adapter_instance("telegram"), TelegramAdapter)
        assert isinstance(get_adapter_instance("slack"), SlackAdapter)
        with pytest.raises(ValueError, match="Unknown surface adapter"):
            get_adapter_instance("unknown")


class TestWebhookAdapterIntegration:
    def test_telegram_webhook_uses_adapter_and_formats_outbound(self) -> None:
        from unittest.mock import AsyncMock

        from api.main import create_app
        from fastapi.testclient import TestClient

        mock_pipeline = AsyncMock()
        mock_pipeline.process.return_value = _make_normal_response()

        client = TestClient(create_app(pipeline=mock_pipeline))
        res = client.post(
            "/v1/webhooks/telegram",
            json=_make_telegram_payload(update_id=501, user_id=77, chat_id=888, text="/start"),
        )
        assert res.status_code == 200
        body = res.json()
        assert body["formatted_outbound"]["method"] == "sendMessage"
        assert body["formatted_outbound"]["parse_mode"] is None
        _, kwargs = mock_pipeline.process.call_args
        assert kwargs["metadata"]["command"] == "/start"

    def test_slack_webhook_challenge_and_formatted_outbound(self) -> None:
        from unittest.mock import AsyncMock

        from api.main import create_app
        from fastapi.testclient import TestClient

        mock_pipeline = AsyncMock()
        mock_pipeline.process.return_value = _make_normal_response()

        client = TestClient(create_app(pipeline=mock_pipeline))

        challenge_res = client.post(
            "/v1/webhooks/slack",
            json={"type": "url_verification", "challenge": "chal-xyz"},
        )
        assert challenge_res.status_code == 200
        assert challenge_res.json() == {"challenge": "chal-xyz"}
        assert mock_pipeline.process.call_count == 0

        event_res = client.post(
            "/v1/webhooks/slack",
            json=_make_slack_event_payload(
                user="U55", text="<@UBOT> hi", channel="C99", event_id="Ev99"
            ),
        )
        assert event_res.status_code == 200
        body = event_res.json()
        assert "blocks" in body["formatted_outbound"]
        assert body["formatted_outbound"]["blocks"][1]["text"]["type"] == "mrkdwn"

    def test_telegram_webhook_approval_callback_routes_and_formats_edit(self) -> None:
        from unittest.mock import AsyncMock

        from api.main import create_app
        from contracts.models import ApprovalResponse, ToolResult
        from fastapi.testclient import TestClient

        mock_pipeline = AsyncMock()
        mock_pipeline.approval_manager.submit_decision.return_value = ApprovalResponse(
            approved=True,
            approver="telegram:99",
            pending=False,
        )
        mock_pipeline.approval_manager.execution_results = {
            "req-123": ToolResult(
                call_id="c1",
                tool_name="destructive_wipe",
                ok=True,
                output={"wiped": True},
            )
        }

        client = TestClient(create_app(pipeline=mock_pipeline))
        res = client.post(
            "/v1/webhooks/telegram",
            json={
                "callback_query": {
                    "data": "appr:req-123:approve",
                    "from": {"id": 99},
                    "message": {"message_id": 500, "chat": {"id": 777}},
                }
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "approved"
        assert body["tool_result"]["ok"] is True
        assert body["edit_message"]["method"] == "editMessageText"
        assert body["edit_message"]["chat_id"] == 777
        assert body["edit_message"]["message_id"] == 500
        assert "Approved" in body["edit_message"]["text"]

        bad = client.post(
            "/v1/webhooks/telegram",
            json={"callback_query": {"data": "invalid", "from": {"id": 99}}},
        )
        assert bad.status_code == 400

    def test_slack_webhook_block_actions_form_encoded_routes_and_formats_update(self) -> None:
        import json
        from unittest.mock import AsyncMock
        from urllib.parse import urlencode

        from api.main import create_app
        from contracts.models import ApprovalResponse
        from fastapi.testclient import TestClient

        mock_pipeline = AsyncMock()
        mock_pipeline.approval_manager.submit_decision.return_value = ApprovalResponse(
            approved=False,
            approver="slack:U999",
            pending=False,
        )
        mock_pipeline.approval_manager.execution_results = {}

        client = TestClient(create_app(pipeline=mock_pipeline))
        slack_payload = {
            "type": "block_actions",
            "user": {"id": "U999"},
            "channel": {"id": "C222"},
            "message": {"ts": "1730000000.000100"},
            "actions": [{"action_id": "approval_deny", "value": "appr:req-456:deny"}],
        }
        res = client.post(
            "/v1/webhooks/slack",
            content=urlencode({"payload": json.dumps(slack_payload)}),
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "denied"
        assert body["update_message"]["method"] == "chat.update"
        assert body["update_message"]["channel"] == "C222"
        assert body["update_message"]["ts"] == "1730000000.000100"
        assert "Denied" in body["update_message"]["text"]
