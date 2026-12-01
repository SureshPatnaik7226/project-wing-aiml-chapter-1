"""End-to-end mocked integration tests for Telegram and Slack webhooks (Issue #16).

Verifies the full ingress-to-outbound flow through ``apps/api`` and
``OrchestratorPipeline``:
- RequestEnvelope normalization & canonical identity resolution
- Session persistence across turns
- Routing & EchoRuntime execution
- Surface-aware outbound formatting (Telegram plain text vs Slack Block Kit)
- Idempotency deduplication on duplicate deliveries
- Optional secret-token / HMAC-SHA256 signature verification
- Malformed payloads and platform API delivery error handling
"""

from __future__ import annotations

import hashlib
import hmac
import json
import time
import urllib.error
from typing import Any, Dict, List

import pytest
from api.main import create_app
from fastapi.testclient import TestClient
from orchestrator.pipeline import create_pipeline


def _sign_slack_request(secret: str, timestamp: str, body: bytes) -> str:
    base = f"v0:{timestamp}:{body.decode('utf-8')}".encode("utf-8")
    return "v0=" + hmac.new(secret.encode("utf-8"), base, hashlib.sha256).hexdigest()


class TestTelegramWebhookEndToEnd:
    def test_end_to_end_pipeline_and_mocked_delivery(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sent_requests: List[Dict[str, Any]] = []

        def fake_post(
            url: str,
            payload: Dict[str, Any],
            headers: Dict[str, str] | None = None,
            timeout: float = 10.0,
        ) -> Dict[str, Any]:
            sent_requests.append({"url": url, "payload": payload, "headers": headers})
            return {"ok": True, "result": {"message_id": 9001}}

        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test-tg-token")
        monkeypatch.setattr("api.main._post_json_sync", fake_post)

        pipeline = create_pipeline()
        client = TestClient(create_app(pipeline=pipeline))

        payload = {
            "update_id": 10001,
            "message": {
                "message_id": 55,
                "from": {"id": 4242, "username": "alice"},
                "chat": {"id": 999, "type": "private"},
                "text": "Refactor this python function",
            },
        }
        res = client.post("/v1/webhooks/telegram", json=payload)
        assert res.status_code == 200
        body = res.json()

        assert body["session_id"] == "tg-999"
        assert body["persona_used"] == "coder"
        assert body["status"] == "complete"
        assert body["formatted_outbound"]["method"] == "sendMessage"
        assert body["formatted_outbound"]["parse_mode"] is None
        assert body["delivery"] == {"delivered": True}

        assert len(sent_requests) == 1
        assert "api.telegram.org/bottest-tg-token/sendMessage" in sent_requests[0]["url"]
        assert sent_requests[0]["payload"]["chat_id"] == "999"

        # Duplicate update_id hits idempotency cache and does NOT re-deliver
        replay = client.post("/v1/webhooks/telegram", json=payload)
        assert replay.status_code == 200
        assert replay.headers.get("X-Idempotent-Replay") == "true"
        assert len(sent_requests) == 1

    def test_telegram_secret_token_enforcement(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TELEGRAM_WEBHOOK_SECRET", "top-secret-token")
        client = TestClient(create_app(pipeline=create_pipeline()))

        payload = {"update_id": 1, "message": {"text": "hi", "from": {"id": 1}, "chat": {"id": 2}}}

        missing = client.post("/v1/webhooks/telegram", json=payload)
        assert missing.status_code == 401

        wrong = client.post(
            "/v1/webhooks/telegram",
            json=payload,
            headers={"X-Telegram-Bot-Api-Secret-Token": "wrong"},
        )
        assert wrong.status_code == 401

        valid = client.post(
            "/v1/webhooks/telegram",
            json=payload,
            headers={"X-Telegram-Bot-Api-Secret-Token": "top-secret-token"},
        )
        assert valid.status_code == 200

    def test_telegram_platform_api_error_handled_gracefully(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def failing_post(*args: Any, **kwargs: Any) -> Dict[str, Any]:
            raise urllib.error.URLError("Simulated Telegram outage")

        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test-tg-token")
        monkeypatch.setattr("api.main._post_json_sync", failing_post)

        client = TestClient(create_app(pipeline=create_pipeline()))
        res = client.post(
            "/v1/webhooks/telegram",
            json={
                "update_id": 77,
                "message": {"text": "hello", "from": {"id": 1}, "chat": {"id": 2}},
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["delivery"]["delivered"] is False
        assert "Simulated Telegram outage" in body["delivery"]["error"]

    def test_telegram_malformed_json_returns_400(self) -> None:
        client = TestClient(create_app(pipeline=create_pipeline()))
        bad_json = client.post(
            "/v1/webhooks/telegram",
            content=b"{not-json",
            headers={"Content-Type": "application/json"},
        )
        assert bad_json.status_code == 400

        non_dict = client.post("/v1/webhooks/telegram", json=["not", "a", "dict"])
        assert non_dict.status_code == 400


class TestSlackWebhookEndToEnd:
    def test_end_to_end_pipeline_and_mocked_delivery(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sent_requests: List[Dict[str, Any]] = []

        def fake_post(
            url: str,
            payload: Dict[str, Any],
            headers: Dict[str, str] | None = None,
            timeout: float = 10.0,
        ) -> Dict[str, Any]:
            sent_requests.append({"url": url, "payload": payload, "headers": headers})
            return {"ok": True, "ts": "1730000000.000300"}

        monkeypatch.setenv("SLACK_BOT_TOKEN", "xoxb-test-token")
        monkeypatch.setattr("api.main._post_json_sync", fake_post)

        pipeline = create_pipeline()
        client = TestClient(create_app(pipeline=pipeline))

        payload = {
            "type": "event_callback",
            "event_id": "Ev-e2e-1",
            "event": {
                "type": "app_mention",
                "user": "U_ALICE",
                "text": "<@UBOT> Write release notes for v2",
                "channel": "C_ENG",
            },
        }
        res = client.post("/v1/webhooks/slack", json=payload)
        assert res.status_code == 200
        body = res.json()

        assert body["session_id"] == "slack-C_ENG"
        assert body["persona_used"] == "writer"
        assert body["status"] == "complete"
        assert body["formatted_outbound"]["blocks"][1]["text"]["type"] == "mrkdwn"
        assert body["delivery"] == {"delivered": True}

        assert len(sent_requests) == 1
        assert sent_requests[0]["url"] == "https://slack.com/api/chat.postMessage"
        assert sent_requests[0]["payload"]["channel"] == "C_ENG"
        assert sent_requests[0]["headers"] == {"Authorization": "Bearer xoxb-test-token"}

        # Duplicate event_id hits idempotency cache
        replay = client.post("/v1/webhooks/slack", json=payload)
        assert replay.status_code == 200
        assert replay.headers.get("X-Idempotent-Replay") == "true"
        assert len(sent_requests) == 1

    def test_slack_signature_verification(self, monkeypatch: pytest.MonkeyPatch) -> None:
        secret = "slack-test-signing-secret"
        monkeypatch.setenv("SLACK_SIGNING_SECRET", secret)
        client = TestClient(create_app(pipeline=create_pipeline()))

        payload = {"type": "url_verification", "challenge": "chal-999"}
        raw_body = json.dumps(payload).encode("utf-8")
        now_ts = str(int(time.time()))
        valid_sig = _sign_slack_request(secret, now_ts, raw_body)

        # Missing headers -> 401
        missing = client.post(
            "/v1/webhooks/slack",
            content=raw_body,
            headers={"Content-Type": "application/json"},
        )
        assert missing.status_code == 401

        # Stale timestamp (> 5 minutes) -> 401
        stale_ts = str(int(time.time()) - 600)
        stale_sig = _sign_slack_request(secret, stale_ts, raw_body)
        stale = client.post(
            "/v1/webhooks/slack",
            content=raw_body,
            headers={
                "Content-Type": "application/json",
                "X-Slack-Request-Timestamp": stale_ts,
                "X-Slack-Signature": stale_sig,
            },
        )
        assert stale.status_code == 401

        # Wrong signature -> 401
        bad_sig = client.post(
            "/v1/webhooks/slack",
            content=raw_body,
            headers={
                "Content-Type": "application/json",
                "X-Slack-Request-Timestamp": now_ts,
                "X-Slack-Signature": "v0=deadbeef",
            },
        )
        assert bad_sig.status_code == 401

        # Valid signature -> 200 + challenge echoed
        ok = client.post(
            "/v1/webhooks/slack",
            content=raw_body,
            headers={
                "Content-Type": "application/json",
                "X-Slack-Request-Timestamp": now_ts,
                "X-Slack-Signature": valid_sig,
            },
        )
        assert ok.status_code == 200
        assert ok.json() == {"challenge": "chal-999"}

    def test_slack_api_error_response_handled_gracefully(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def slack_error_post(*args: Any, **kwargs: Any) -> Dict[str, Any]:
            return {"ok": False, "error": "channel_not_found"}

        monkeypatch.setenv("SLACK_BOT_TOKEN", "xoxb-test-token")
        monkeypatch.setattr("api.main._post_json_sync", slack_error_post)

        client = TestClient(create_app(pipeline=create_pipeline()))
        res = client.post(
            "/v1/webhooks/slack",
            json={
                "type": "event_callback",
                "event_id": "Ev-err-1",
                "event": {"user": "U1", "text": "hello", "channel": "C_BAD"},
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["delivery"] == {"delivered": False, "error": "channel_not_found"}

    def test_slack_malformed_json_returns_400(self) -> None:
        client = TestClient(create_app(pipeline=create_pipeline()))
        bad_json = client.post(
            "/v1/webhooks/slack",
            content=b"{bad",
            headers={"Content-Type": "application/json"},
        )
        assert bad_json.status_code == 400
