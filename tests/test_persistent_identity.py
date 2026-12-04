"""Tests for PersistentIdentityResolver."""

from pathlib import Path

import pytest
import yaml
from identity.persistent_resolver import PersistentIdentityResolver
from identity.resolver import IdentityResolverRegistry


def test_resolve_unknown_creates_deterministic_id(tmp_path: Path) -> None:
    """Resolve unknown surface/id creates usr-{surface}-{id}."""
    config_file = tmp_path / "identity.yaml"
    resolver = PersistentIdentityResolver(str(config_file))
    user_id = resolver.resolve_user("discord", "user123")
    assert user_id == "usr-discord-user123"


def test_resolve_unknown_persists_mapping(tmp_path: Path) -> None:
    """After resolving unknown, the mapping is saved to file."""
    config_file = tmp_path / "identity.yaml"
    resolver = PersistentIdentityResolver(str(config_file))
    user_id = resolver.resolve_user("telegram", "999")
    assert user_id == "usr-telegram-999"
    assert config_file.exists()

    content = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    assert content == {
        "links": [
            {
                "surface": "telegram",
                "external_id": "999",
                "canonical_user_id": "usr-telegram-999",
            }
        ]
    }


def test_persistence_across_instances(tmp_path: Path) -> None:
    """Create resolver1, resolve user, create resolver2 with same path, verify same mapping."""
    config_file = tmp_path / "identity.yaml"
    resolver1 = PersistentIdentityResolver(str(config_file))
    user1 = resolver1.resolve_user("cli", "admin")

    resolver2 = PersistentIdentityResolver(str(config_file))
    user2 = resolver2.resolve_user("cli", "admin")
    assert user1 == user2 == "usr-cli-admin"


def test_resolve_existing_mapping(tmp_path: Path) -> None:
    """Write a YAML with known mapping, resolve returns it."""
    config_file = tmp_path / "identity.yaml"
    seed_data = {
        "links": [
            {
                "surface": "slack",
                "external_id": "U9876",
                "canonical_user_id": "usr-custom-42",
            }
        ]
    }
    config_file.write_text(yaml.safe_dump(seed_data), encoding="utf-8")

    resolver = PersistentIdentityResolver(str(config_file))
    assert resolver.resolve_user("slack", "U9876") == "usr-custom-42"
    assert resolver.resolve_user("SLACK", "U9876") == "usr-custom-42"


def test_link_account(tmp_path: Path) -> None:
    """Link a new surface/id to existing user, verify resolution."""
    config_file = tmp_path / "identity.yaml"
    resolver = PersistentIdentityResolver(str(config_file))
    resolver.link_account("telegram", "111", "usr-main-user")
    assert resolver.resolve_user("telegram", "111") == "usr-main-user"


def test_link_account_same_user_idempotent(tmp_path: Path) -> None:
    """Linking to same user is idempotent."""
    config_file = tmp_path / "identity.yaml"
    resolver = PersistentIdentityResolver(str(config_file))
    resolver.link_account("cli", "user1", "usr-dev-001")
    # Idempotent re-linking to the same user
    resolver.link_account("cli", "user1", "usr-dev-001")
    assert resolver.resolve_user("cli", "user1") == "usr-dev-001"


def test_link_account_conflict_raises(tmp_path: Path) -> None:
    """Linking to different user raises ValueError."""
    config_file = tmp_path / "identity.yaml"
    resolver = PersistentIdentityResolver(str(config_file))
    resolver.link_account("cli", "user1", "usr-dev-001")
    with pytest.raises(
        ValueError,
        match=r"Cannot link: \(cli, user1\) already mapped to 'usr-dev-001', refusing to overwrite with 'usr-dev-002'",
    ):
        resolver.link_account("cli", "user1", "usr-dev-002")


def test_registry_integration(tmp_path: Path) -> None:
    """Verify 'persistent' is registered in IdentityResolverRegistry after register_defaults()."""
    IdentityResolverRegistry.reset()
    IdentityResolverRegistry.register_defaults()
    config_file = tmp_path / "registry_identity.yaml"
    resolver = IdentityResolverRegistry.get("persistent", config_path=str(config_file))
    assert isinstance(resolver, PersistentIdentityResolver)
    assert resolver.resolve_user("cli", "tester") == "usr-cli-tester"


def test_missing_file_creates_on_first_resolve(tmp_path: Path) -> None:
    """Resolver with non-existent file creates it on first resolve."""
    config_file = tmp_path / "nonexistent" / "identity.yaml"
    assert not config_file.exists()
    resolver = PersistentIdentityResolver(str(config_file))
    assert not config_file.exists()
    user_id = resolver.resolve_user("cli", "new-user")
    assert user_id == "usr-cli-new-user"
    assert config_file.exists()


def test_malformed_yaml_raises(tmp_path: Path) -> None:
    """Write invalid YAML content, verify ValueError on resolve."""
    config_file = tmp_path / "malformed.yaml"
    config_file.write_text("links:\n  - [broken yaml: invalid", encoding="utf-8")
    resolver = PersistentIdentityResolver(str(config_file))
    with pytest.raises(ValueError, match="Malformed identity storage:"):
        resolver.resolve_user("cli", "any-user")


def test_empty_file_treated_as_no_links(tmp_path: Path) -> None:
    """Empty file should work (no links)."""
    config_file = tmp_path / "empty.yaml"
    config_file.write_text("", encoding="utf-8")
    resolver = PersistentIdentityResolver(str(config_file))
    user_id = resolver.resolve_user("cli", "user1")
    assert user_id == "usr-cli-user1"


@pytest.mark.asyncio
async def test_pipeline_link_command_links_cross_surface_accounts(tmp_path: Path) -> None:
    """/link <surface> <external_id> in OrchestratorPipeline links accounts persistently."""
    from orchestrator.pipeline import create_pipeline

    config_file = tmp_path / "links.yaml"
    resolver = PersistentIdentityResolver(str(config_file))
    pipeline = create_pipeline()
    pipeline.identity_resolver = resolver

    # Telegram user invokes /link slack U_ALICE
    resp = await pipeline.process(
        raw_input="/link slack U_ALICE",
        surface_type="telegram",
        external_user_id="42",
        session_id="tg-1",
    )
    assert resp.status == "complete"
    assert "slack:U_ALICE" in resp.reply_text
    assert resolver.resolve_user("slack", "U_ALICE") == "usr-telegram-42"

    # Conflicting link to a different canonical user returns error Response
    conflict = await pipeline.process(
        raw_input="/link slack U_ALICE",
        surface_type="cli",
        external_user_id="bob",
        session_id="cli-1",
    )
    assert conflict.status == "error"
    assert "Account link failed" in conflict.reply_text

    # Invalid usage returns helpful error
    bad_usage = await pipeline.process(
        raw_input="/link",
        surface_type="cli",
        external_user_id="bob",
        session_id="cli-1",
    )
    assert bad_usage.status == "error"
    assert "Usage:" in bad_usage.reply_text
