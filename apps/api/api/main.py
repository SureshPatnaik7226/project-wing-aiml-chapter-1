"""FastAPI Ingress Service for Surface-Aware Agent Orchestration.

Exposes /healthz, /v1/message, /v1/stream (SSE), /v1/webhooks/*, and /v1/approvals/*.
"""

import asyncio
import hashlib
import hmac
import json
import logging
import os
import time
import urllib.error
import urllib.request
from typing import Any, AsyncIterator, Dict, Optional
from urllib.parse import parse_qs

from contracts.models import ApprovalResponse, Response, SurfaceContext
from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse, StreamingResponse
from orchestrator.pipeline import OrchestratorPipeline, create_pipeline
from pydantic import BaseModel, Field
from surfaces_telegram_slack.adapter import SlackAdapter, TelegramAdapter
from surfaces_telegram_slack.adapter_registry import get_adapter_instance

from api.idempotency import IdempotencyStore, InMemoryIdempotencyStore

logger = logging.getLogger(__name__)


def _verify_telegram_secret(secret_header: Optional[str]) -> Optional[JSONResponse]:
    """Verify Telegram webhook secret token when TELEGRAM_WEBHOOK_SECRET is configured."""
    expected = os.getenv("TELEGRAM_WEBHOOK_SECRET", "").strip()
    if not expected:
        return None
    if not secret_header or not hmac.compare_digest(secret_header, expected):
        return JSONResponse(
            status_code=401,
            content={"error": "Invalid or missing Telegram webhook secret token."},
        )
    return None


def _verify_slack_signature(
    raw_body: bytes,
    timestamp_header: Optional[str],
    signature_header: Optional[str],
) -> Optional[JSONResponse]:
    """Verify Slack HMAC-SHA256 signature when SLACK_SIGNING_SECRET is configured."""
    secret = os.getenv("SLACK_SIGNING_SECRET", "").strip()
    if not secret:
        return None
    if not timestamp_header or not signature_header:
        return JSONResponse(
            status_code=401,
            content={"error": "Missing Slack signature headers."},
        )
    try:
        req_ts = int(timestamp_header)
    except ValueError:
        return JSONResponse(
            status_code=401,
            content={"error": "Invalid Slack request timestamp."},
        )
    if abs(time.time() - req_ts) > 300:
        return JSONResponse(
            status_code=401,
            content={"error": "Stale Slack request timestamp."},
        )

    base_string = f"v0:{timestamp_header}:{raw_body.decode('utf-8', errors='replace')}"
    computed = (
        "v0="
        + hmac.new(
            secret.encode("utf-8"),
            base_string.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
    )
    if not hmac.compare_digest(computed, signature_header):
        return JSONResponse(
            status_code=401,
            content={"error": "Invalid Slack request signature."},
        )
    return None


def _post_json_sync(
    url: str,
    payload: Dict[str, Any],
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 10.0,
) -> Dict[str, Any]:
    """Send a JSON POST request using stdlib urllib (used for optional live delivery)."""
    req_headers = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=req_headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        body = resp.read().decode("utf-8")
        return json.loads(body) if body else {"ok": True}


async def _deliver_telegram_outbound(
    chat_id: str,
    formatted_outbound: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Deliver outbound payload to Telegram Bot API if TELEGRAM_BOT_TOKEN is configured."""
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        return None
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {k: v for k, v in formatted_outbound.items() if k != "method" and v is not None}
    payload["chat_id"] = chat_id
    try:
        api_resp = await asyncio.to_thread(_post_json_sync, url, payload)
        if not api_resp.get("ok", True):
            return {
                "delivered": False,
                "error": str(api_resp.get("description", "Telegram API error")),
            }
        return {"delivered": True}
    except (urllib.error.URLError, OSError, ValueError) as exc:
        logger.warning("Telegram outbound delivery failed: %s", exc)
        return {"delivered": False, "error": str(exc)}


async def _deliver_slack_outbound(
    channel: str,
    formatted_outbound: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Deliver outbound payload to Slack chat.postMessage if SLACK_BOT_TOKEN is configured."""
    token = os.getenv("SLACK_BOT_TOKEN", "").strip()
    if not token:
        return None
    url = "https://slack.com/api/chat.postMessage"
    payload = {**formatted_outbound, "channel": channel}
    headers = {"Authorization": f"Bearer {token}"}
    try:
        api_resp = await asyncio.to_thread(_post_json_sync, url, payload, headers)
        if not api_resp.get("ok", True):
            return {"delivered": False, "error": str(api_resp.get("error", "Slack API error"))}
        return {"delivered": True}
    except (urllib.error.URLError, OSError, ValueError) as exc:
        logger.warning("Slack outbound delivery failed: %s", exc)
        return {"delivered": False, "error": str(exc)}


async def _record_approval_decision(
    app_pipeline: OrchestratorPipeline,
    request_id: str,
    approved: bool,
    approver_id: str,
    feedback: Optional[str] = None,
) -> Dict[str, Any]:
    """Submit an approval decision to the pipeline and return the execution/denial record."""
    approval_response = ApprovalResponse(
        approved=approved,
        feedback=feedback,
        approver=approver_id,
        pending=False,
    )
    res = await app_pipeline.approval_manager.submit_decision(
        request_id=request_id,
        decision=approval_response,
    )
    if not res:
        return {"error": f"Request '{request_id}' not found.", "status": "not_found"}
    record: Dict[str, Any] = {
        "request_id": request_id,
        "approved": res.approved,
        "approver_id": res.approver or approver_id,
        "feedback": res.feedback,
        "status": "approved" if res.approved else "denied",
    }
    exec_results = getattr(app_pipeline.approval_manager, "execution_results", {})
    if request_id in exec_results:
        tr = exec_results[request_id]
        record["tool_result"] = tr.model_dump(mode="json")
    return record


class MessageRequest(BaseModel):
    """Input payload for user message processing."""

    text: str = Field(..., description="Message text from user.")
    surface_type: str = Field(
        default="api", description="Surface category (cli, slack, telegram, api)."
    )
    user_id: str = Field(default="api-user", description="External user identifier.")
    session_id: Optional[str] = Field(default=None, description="Optional conversation session ID.")
    metadata: Optional[Dict[str, Any]] = Field(
        default_factory=dict, description="Arbitrary context metadata."
    )


class ApprovalDecisionRequest(BaseModel):
    """Payload for submitting a human or policy approval decision."""

    approved: bool = Field(..., description="Whether the requested action is approved.")
    approver_id: str = Field(default="human-operator", description="Identifier of the approver.")
    feedback: Optional[str] = Field(
        default=None, description="Optional feedback or rejection reason."
    )


def create_app(
    pipeline: Optional[OrchestratorPipeline] = None,
    idempotency_store: Optional[IdempotencyStore] = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="Surface-Aware Agent Orchestration API",
        version="0.2.0",
        description="Ingress API gateway with SSE streaming and idempotency deduplication.",
    )

    app_pipeline = pipeline or create_pipeline()
    app_idempotency = idempotency_store or InMemoryIdempotencyStore()

    @app.get("/healthz")
    async def healthz() -> Dict[str, str]:
        """Liveness and readiness health probe."""
        return {"status": "ok", "version": "0.2.0"}

    @app.post("/v1/message", response_model=Response)
    async def post_message(
        req: MessageRequest,
        idempotency_key: Optional[str] = Header(None, alias="Idempotency-Key"),
    ) -> Any:
        """Process inbound message with optional Idempotency-Key deduplication."""
        if idempotency_key:
            cached = await app_idempotency.get(idempotency_key)
            if cached:
                return JSONResponse(
                    content=cached,
                    headers={"X-Idempotent-Replay": "true"},
                )

        resp = await app_pipeline.process(
            raw_input=req.text,
            surface_type=req.surface_type,
            external_user_id=req.user_id,
            session_id=req.session_id,
            metadata=req.metadata,
        )

        resp_dict = resp.model_dump(mode="json")
        if idempotency_key:
            await app_idempotency.set(idempotency_key, resp_dict)

        return resp

    @app.post("/v1/stream")
    async def post_stream(req: MessageRequest) -> StreamingResponse:
        """Stream response tokens or events via Server-Sent Events (SSE)."""

        async def event_generator() -> AsyncIterator[str]:
            async for chunk in app_pipeline.stream(
                raw_input=req.text,
                surface_type=req.surface_type,
                external_user_id=req.user_id,
                session_id=req.session_id,
                metadata=req.metadata,
            ):
                payload = json.dumps({"chunk": chunk})
                yield f"data: {payload}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    @app.post("/v1/webhooks/telegram")
    async def telegram_webhook(
        request: Request,
        idempotency_key: Optional[str] = Header(None, alias="Idempotency-Key"),
        tg_secret: Optional[str] = Header(None, alias="X-Telegram-Bot-Api-Secret-Token"),
    ) -> Any:
        """Ingress webhook for Telegram updates with idempotency deduplication."""
        auth_err = _verify_telegram_secret(tg_secret)
        if auth_err is not None:
            return auth_err

        raw_body = await request.body()
        try:
            data = json.loads(raw_body)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return JSONResponse(status_code=400, content={"error": "Invalid JSON payload."})
        if not isinstance(data, dict):
            return JSONResponse(
                status_code=400, content={"error": "Payload must be a JSON object."}
            )

        adapter = get_adapter_instance("telegram")

        # Handle interactive approval button callbacks (Issue #17)
        if (
            isinstance(data, dict)
            and "callback_query" in data
            and isinstance(adapter, TelegramAdapter)
        ):
            parsed_cb = adapter.parse_callback(data)
            if "error" in parsed_cb:
                return JSONResponse(status_code=400, content=parsed_cb)
            record = await _record_approval_decision(
                app_pipeline=app_pipeline,
                request_id=parsed_cb["request_id"],
                approved=parsed_cb["approved"],
                approver_id=f"telegram:{parsed_cb['user_id']}",
            )
            edit_message = adapter.format_callback_update(record, data)
            return {**record, "edit_message": edit_message}

        parsed = adapter.parse_inbound(data)
        message = data.get("message", {}) if isinstance(data.get("message"), dict) else {}

        # Idempotency resolution: update_id -> message_id -> Idempotency-Key header
        idem_key: Optional[str] = None
        if data.get("update_id") is not None:
            idem_key = str(data["update_id"])
        elif message.get("message_id") is not None:
            idem_key = str(message["message_id"])
        elif idempotency_key:
            idem_key = str(idempotency_key)

        if idem_key:
            cached = await app_idempotency.get(idem_key)
            if cached:
                return JSONResponse(
                    content=cached,
                    headers={"X-Idempotent-Replay": "true"},
                )

        chat_id = str(parsed.get("channel_id") or "telegram-chat")
        resp = await app_pipeline.process(
            raw_input=parsed["text"],
            surface_type="telegram",
            external_user_id=parsed["external_user_id"],
            session_id=f"tg-{chat_id}",
            metadata={
                "telegram_chat_id": chat_id,
                "command": parsed.get("command"),
                "telegram_raw": data,
            },
        )
        surface_ctx = SurfaceContext(
            surface_type="telegram",
            client_id=parsed["client_id"],
            channel_id=chat_id,
            is_interactive=parsed["is_interactive"],
            supports_markdown=parsed["supports_markdown"],
        )
        formatted_outbound = adapter.format_outbound(resp, surface_context=surface_ctx)
        resp_dict = resp.model_dump(mode="json")
        resp_dict["formatted_outbound"] = formatted_outbound
        delivery = await _deliver_telegram_outbound(chat_id, formatted_outbound)
        if delivery is not None:
            resp_dict["delivery"] = delivery
        if idem_key:
            await app_idempotency.set(idem_key, resp_dict)
        return resp_dict

    @app.post("/v1/webhooks/slack")
    async def slack_webhook(
        request: Request,
        idempotency_key: Optional[str] = Header(None, alias="Idempotency-Key"),
        slack_timestamp: Optional[str] = Header(None, alias="X-Slack-Request-Timestamp"),
        slack_signature: Optional[str] = Header(None, alias="X-Slack-Signature"),
    ) -> Any:
        """Ingress webhook for Slack Events API & interactive block_actions."""
        raw_body = await request.body()
        sig_err = _verify_slack_signature(raw_body, slack_timestamp, slack_signature)
        if sig_err is not None:
            return sig_err

        content_type = request.headers.get("content-type", "")
        try:
            if "application/x-www-form-urlencoded" in content_type:
                raw_text = raw_body.decode("utf-8", errors="replace")
                form_params = parse_qs(raw_text)
                payload_str = (form_params.get("payload") or [""])[0]
                data = json.loads(payload_str) if payload_str else {}
            else:
                data = json.loads(raw_body)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return JSONResponse(status_code=400, content={"error": "Invalid JSON payload."})
        if not isinstance(data, dict):
            return JSONResponse(
                status_code=400, content={"error": "Payload must be a JSON object."}
            )

        adapter = get_adapter_instance("slack")

        # Handle interactive approval button callbacks (Issue #17)
        if (
            isinstance(data, dict)
            and (data.get("type") == "block_actions" or "actions" in data)
            and isinstance(adapter, SlackAdapter)
        ):
            parsed_cb = adapter.parse_callback(data)
            if "error" in parsed_cb:
                return JSONResponse(status_code=400, content=parsed_cb)
            record = await _record_approval_decision(
                app_pipeline=app_pipeline,
                request_id=parsed_cb["request_id"],
                approved=parsed_cb["approved"],
                approver_id=f"slack:{parsed_cb['user_id']}",
            )
            update_message = adapter.format_callback_update(record, data)
            return {**record, "update_message": update_message}

        parsed = adapter.parse_inbound(data)

        # Handle Slack URL verification challenge
        if "challenge" in parsed or data.get("type") == "url_verification":
            return {"challenge": parsed.get("challenge", data.get("challenge"))}

        event = data.get("event", {}) if isinstance(data.get("event"), dict) else {}

        # Idempotency resolution: event_id -> client_msg_id -> Idempotency-Key header
        idem_key: Optional[str] = None
        if data.get("event_id") is not None:
            idem_key = str(data["event_id"])
        elif event.get("client_msg_id") is not None:
            idem_key = str(event["client_msg_id"])
        elif idempotency_key:
            idem_key = str(idempotency_key)

        if idem_key:
            cached = await app_idempotency.get(idem_key)
            if cached:
                return JSONResponse(
                    content=cached,
                    headers={"X-Idempotent-Replay": "true"},
                )

        channel = str(parsed.get("channel_id") or "slack-channel")
        resp = await app_pipeline.process(
            raw_input=parsed["text"],
            surface_type="slack",
            external_user_id=parsed["external_user_id"],
            session_id=f"slack-{channel}",
            metadata={"slack_channel": channel, "slack_raw": data},
        )
        surface_ctx = SurfaceContext(
            surface_type="slack",
            client_id=parsed["client_id"],
            channel_id=channel,
            is_interactive=parsed["is_interactive"],
            supports_markdown=parsed["supports_markdown"],
        )
        formatted_outbound = adapter.format_outbound(resp, surface_context=surface_ctx)
        resp_dict = resp.model_dump(mode="json")
        resp_dict["formatted_outbound"] = formatted_outbound
        delivery = await _deliver_slack_outbound(channel, formatted_outbound)
        if delivery is not None:
            resp_dict["delivery"] = delivery
        if idem_key:
            await app_idempotency.set(idem_key, resp_dict)
        return resp_dict

    @app.get("/v1/approvals/{request_id}")
    async def get_approval(request_id: str) -> Any:
        """Retrieve a pending approval request."""
        req = await app_pipeline.approval_manager.get_pending(request_id)
        if not req:
            return JSONResponse(
                status_code=404, content={"error": f"Request '{request_id}' not found."}
            )
        return req.model_dump(mode="json")

    @app.post("/v1/approvals/{request_id}")
    async def submit_approval(
        request_id: str,
        decision: ApprovalDecisionRequest,
    ) -> Dict[str, Any]:
        """Record an approval decision for an action request and execute/resume if approved."""
        return await _record_approval_decision(
            app_pipeline=app_pipeline,
            request_id=request_id,
            approved=decision.approved,
            approver_id=decision.approver_id,
            feedback=decision.feedback,
        )

    return app


app = create_app()
