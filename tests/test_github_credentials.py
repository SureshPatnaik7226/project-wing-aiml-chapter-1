"""Tests for GitHubCredentialStore and github_pr attribution/error handling (Issue #15)."""

from __future__ import annotations

import json
import urllib.error
from pathlib import Path
from typing import Any, Dict

import pytest
from contracts.models import RouteDecision, ToolCall
from personas_tools_core.enforcer import ToolScopeEnforcer
from personas_tools_core.executor import ToolExecutor
from personas_tools_core.registry import ToolRegistry
from personas_tools_impl.echo_tool import github_pr_handler, register_default_tools
from personas_tools_impl.github_credentials import GitHubCredentialStore
from safety_approval.manager import ApprovalManagerRegistry
from safety_risk_classifier.classifier import RuleBasedRiskClassifier


class TestGitHubCredentialStore:
    def test_link_encrypts_and_resolves_per_user_token(self, tmp_path: Path) -> None:
        store_file = tmp_path / "creds.yaml"
        store = GitHubCredentialStore(store_path=store_file, encryption_key="test-secret-key")
        store.link_token("usr-telegram-42", "ghp_super_secret_token_123")

        raw_yaml = store_file.read_text(encoding="utf-8")
        assert "ghp_super_secret_token_123" not in raw_yaml

        assert store.get_user_token("usr-telegram-42") == "ghp_super_secret_token_123"
        assert store.resolve_token("usr-telegram-42") == "ghp_super_secret_token_123"
        assert store.revoke_token("usr-telegram-42") is True
        assert store.get_user_token("usr-telegram-42") is None

    def test_falls_back_to_env_token(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GITHUB_TOKEN", "ghp_server_env_token")
        store = GitHubCredentialStore(store_path=tmp_path / "creds.yaml")
        assert store.resolve_token("usr-unlinked") == "ghp_server_env_token"

    def test_rejects_empty_user_or_token(self, tmp_path: Path) -> None:
        store = GitHubCredentialStore(store_path=tmp_path / "creds.yaml")
        with pytest.raises(ValueError):
            store.link_token("", "tok")
        with pytest.raises(ValueError):
            store.link_token("usr-1", "   ")


class TestGitHubPRAttributionAndErrors:
    def test_pr_body_and_commit_tagged_with_surface_and_user(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: Dict[str, Any] = {}

        def fake_live(
            repo: str,
            title: str,
            branch: str,
            patch: str,
            base: str,
            body: str,
            token: str,
            api_url: str = "https://api.github.com",
            commit_message: str | None = None,
        ) -> Dict[str, Any]:
            captured["body"] = body
            captured["commit_message"] = commit_message
            captured["token"] = token
            return {
                "pr_number": 99,
                "html_url": f"https://github.com/{repo}/pull/99",
                "title": title,
                "branch": branch,
                "base": base,
                "status": "opened",
                "mode": "live_github_api",
            }

        monkeypatch.setenv("GITHUB_TOKEN", "ghp_live_test")
        monkeypatch.setattr("personas_tools_impl.echo_tool._execute_live_github_api_pr", fake_live)

        res = github_pr_handler(
            title="Fix auth",
            patch="diff --git a/a.py b/a.py",
            surface="Telegram",
            user_id="usr-telegram-42",
        )
        assert res["pr_number"] == 99
        assert "Surface: Telegram" in captured["body"]
        assert "User: usr-telegram-42" in captured["body"]
        assert "Surface: Telegram" in captured["commit_message"]
        assert "User: usr-telegram-42" in captured["commit_message"]

    @pytest.mark.asyncio
    async def test_strict_auth_missing_credentials_returns_tool_result_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("GITHUB_TOKEN", raising=False)
        monkeypatch.delenv("GITHUB_APP_TOKEN", raising=False)
        monkeypatch.setenv("GITHUB_REQUIRE_CREDENTIALS", "1")

        ToolRegistry.reset()
        register_default_tools()
        ApprovalManagerRegistry.register_defaults()
        executor = ToolExecutor(
            ToolScopeEnforcer(),
            RuleBasedRiskClassifier(),
            ApprovalManagerRegistry.get("auto_approve"),
        )
        decision = RouteDecision(
            persona="coder",
            tool_scope=["github_pr"],
            autonomy="semi",
            confidence=0.9,
            reasoning="Open PR",
        )
        call = ToolCall(
            call_id="call-gh-1",
            tool_name="github_pr",
            arguments={"title": "Strict PR"},
        )
        result = await executor.execute(call, decision, caller_persona="coder")
        assert result.ok is False
        assert result.error is not None
        assert "credentials" in result.error.lower()

    @pytest.mark.asyncio
    async def test_strict_auth_api_error_returns_tool_result_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def failing_live(*args: Any, **kwargs: Any) -> Dict[str, Any]:
            raise urllib.error.URLError(json.dumps({"message": "Bad credentials"}))

        monkeypatch.setenv("GITHUB_TOKEN", "ghp_bad_token")
        monkeypatch.setenv("GITHUB_REQUIRE_CREDENTIALS", "true")
        monkeypatch.setattr(
            "personas_tools_impl.echo_tool._execute_live_github_api_pr", failing_live
        )

        ToolRegistry.reset()
        register_default_tools()
        ApprovalManagerRegistry.register_defaults()
        executor = ToolExecutor(
            ToolScopeEnforcer(),
            RuleBasedRiskClassifier(),
            ApprovalManagerRegistry.get("auto_approve"),
        )
        decision = RouteDecision(
            persona="coder",
            tool_scope=["github_pr"],
            autonomy="semi",
            confidence=0.9,
            reasoning="Open PR",
        )
        call = ToolCall(
            call_id="call-gh-2",
            tool_name="github_pr",
            arguments={"title": "Strict PR"},
        )
        result = await executor.execute(call, decision, caller_persona="coder")
        assert result.ok is False
        assert result.error is not None
        assert "GitHub API request failed" in result.error
