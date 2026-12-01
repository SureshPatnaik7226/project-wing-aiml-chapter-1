# Live Telegram & Slack Webhook Testing Guide (Issue #16)

This guide explains how to test the `apps/api` webhook endpoints (`/v1/webhooks/telegram` and `/v1/webhooks/slack`) against real Telegram and Slack apps using a local tunnel.

> **Security:** Never commit real bot tokens or signing secrets to the repository. Always supply them via environment variables or a gitignored `.env` file.

---

## 1. Prerequisites

Start the FastAPI ingress server locally:

```bash
uv run uvicorn api.main:app --reload --port 8000
```

Verify the health endpoint:

```bash
curl http://localhost:8000/healthz
```

Expose port `8000` over HTTPS using **Cloudflare Tunnel** or **ngrok**:

```bash
# Option A: Cloudflare Tunnel (no account required for quick tunnels)
cloudflared tunnel --url http://localhost:8000

# Option B: ngrok
ngrok http 8000
```

Copy the generated public `https://<your-tunnel-domain>` URL.

---

## 2. Live Telegram Webhook Testing

1. **Create a test bot:**
   - Open `@BotFather` in Telegram and run `/newbot`.
   - Copy the generated Bot Token.

2. **Configure environment variables:**
   ```bash
   export TELEGRAM_BOT_TOKEN="<your-telegram-bot-token>"
   export TELEGRAM_WEBHOOK_SECRET="<choose-a-random-secret-string>"
   ```
   Restart `uvicorn` so the environment variables are loaded.
   - When `TELEGRAM_WEBHOOK_SECRET` is set, `/v1/webhooks/telegram` requires matching `X-Telegram-Bot-Api-Secret-Token` headers (returning `401` otherwise).
   - When `TELEGRAM_BOT_TOKEN` is set, `apps/api` automatically delivers `formatted_outbound` via Telegram's `sendMessage` API.

3. **Register the webhook:**
   ```bash
   curl -X POST "https://api.telegram.org/bot${TELEGRAM_BOT_TOKEN}/setWebhook" \
     -H "Content-Type: application/json" \
     -d "{
       \"url\": \"https://<your-tunnel-domain>/v1/webhooks/telegram\",
       \"secret_token\": \"${TELEGRAM_WEBHOOK_SECRET}\"
     }"
   ```

4. **Verify end-to-end:**
   - Send `/start` or a normal message (e.g., `"Refactor this python function"`) to your bot in Telegram.
   - Confirm:
     - `apps/api` logs a `200 OK` on `POST /v1/webhooks/telegram`.
     - The response includes `session_id: "tg-<chat_id>"`, `formatted_outbound`, and `delivery: {"delivered": true}`.
     - Your Telegram chat receives the plain-text reply from the bot.

---

## 3. Live Slack Events API Testing

1. **Create a test Slack app:**
   - Go to [https://api.slack.com/apps](https://api.slack.com/apps) → **Create New App** → **From scratch**.
   - Under **Basic Information → App Credentials**, copy the **Signing Secret**.
   - Under **OAuth & Permissions**, add Bot Token Scopes: `app_mentions:read`, `chat:write`, `im:history` (or `channels:history`), install the app to your test workspace, and copy the **Bot User OAuth Token** (`xoxb-...`).

2. **Configure environment variables:**
   ```bash
   export SLACK_SIGNING_SECRET="<your-slack-signing-secret>"
   export SLACK_BOT_TOKEN="<your-xoxb-bot-token>"
   ```
   Restart `uvicorn` so the environment variables are loaded.
   - When `SLACK_SIGNING_SECRET` is set, `/v1/webhooks/slack` verifies `X-Slack-Signature` (`v0=...`) and `X-Slack-Request-Timestamp` (rejecting stale >5 min or invalid signatures with `401`).
   - When `SLACK_BOT_TOKEN` is set, `apps/api` delivers `formatted_outbound` Block Kit messages via `https://slack.com/api/chat.postMessage`.

3. **Configure the Request URL:**
   - Under **Event Subscriptions**, toggle **Enable Events** to **On**.
   - Set **Request URL** to `https://<your-tunnel-domain>/v1/webhooks/slack`.
   - Slack sends a `url_verification` challenge; `apps/api` verifies the signature and echoes `{"challenge": "..."}` (`Verified` badge appears).
   - Under **Subscribe to bot events**, add `app_mention` (and/or `message.im`) and **Save Changes**.

4. **Verify end-to-end:**
   - Invite the bot to a test channel (`/invite @YourBot`) and send `@YourBot Write release notes for v2`.
   - Confirm:
     - `apps/api` logs `200 OK` on `POST /v1/webhooks/slack`.
     - The Slack channel receives the Block Kit formatted reply (`mrkdwn` context + section blocks).
     - Retried deliveries with the same `event_id` return `X-Idempotent-Replay: true` without duplicating replies.

