from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from software_factory.config import (
    DEFAULT_LOCATION,
    DEFAULT_MANAGED_AGENT_ID,
    DEFAULT_MODEL,
    WARM_ENV_TTL_SECONDS,
    FactoryConfig,
    default_ticket_id,
    load_config,
    resolve_managed_agent_environment,
    sanitize_slug,
    save_warm_environment,
)


def _clear_factory_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "GOOGLE_GENAI_USE_VERTEXAI",
        "GOOGLE_CLOUD_PROJECT",
        "GOOGLE_CLOUD_LOCATION",
        "FACTORY_MODEL",
        "ANTIGRAVITY_MODEL",
        "MANAGED_AGENT_ID",
        "MANAGED_AGENT_ENV_ID",
        "FACTORY_WORKSPACES_DIR",
        "GITHUB_REPO",
        "JIRA_URL",
        "JIRA_USERNAME",
        "JIRA_API_TOKEN",
        "ATLASSIAN_MCP_URL",
        "ATLASSIAN_MCP_TOKEN",
    ):
        monkeypatch.delenv(key, raising=False)


def test_load_config_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _clear_factory_env(monkeypatch)
    monkeypatch.chdir(tmp_path)

    cfg = load_config(env_path=tmp_path / "missing.env")
    assert cfg.use_vertexai is True
    assert cfg.project is None
    assert cfg.location == DEFAULT_LOCATION == "global"
    assert cfg.factory_model == DEFAULT_MODEL == "gemini-4-hydrogen"
    assert cfg.antigravity_model == DEFAULT_MODEL == "gemini-4-hydrogen"
    assert cfg.managed_agent_id == DEFAULT_MANAGED_AGENT_ID == "antigravity-preview-05-2026"
    assert cfg.workspaces_dir == (tmp_path / ".factory_workspaces").resolve()
    assert cfg.jira_mcp_mode() == "none"


def test_load_config_reads_env_file_without_overriding_existing_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_factory_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FACTORY_MODEL", "custom-env-model")

    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "GOOGLE_GENAI_USE_VERTEXAI=false",
                "GOOGLE_CLOUD_PROJECT=demo-proj",
                "GOOGLE_CLOUD_LOCATION=us-central1",
                "FACTORY_MODEL=from-dotenv-model",
                "ANTIGRAVITY_MODEL=agy-override",
                "MANAGED_AGENT_ID=custom-managed-id",
                "FACTORY_WORKSPACES_DIR=./custom_ws",
                "GITHUB_REPO=acme/repo",
            ]
        ),
        encoding="utf-8",
    )

    cfg = load_config(env_path=env_file)
    assert cfg.use_vertexai is False
    assert cfg.project == "demo-proj"
    assert cfg.location == "us-central1"
    assert cfg.factory_model == "custom-env-model"
    assert cfg.antigravity_model == "agy-override"
    assert cfg.managed_agent_id == "custom-managed-id"
    assert cfg.workspaces_dir == (tmp_path / "custom_ws").resolve()
    assert cfg.github_repo == "acme/repo"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("task-1", "task-1"),
        ("GH#42", "gh-42"),
        ("owner/My Repo_1.0", "owner-my-repo_1.0"),
        ("  feature/add-items  ", "feature-add-items"),
    ],
)
def test_sanitize_slug_valid(raw: str, expected: str) -> None:
    assert sanitize_slug(raw) == expected


@pytest.mark.parametrize("bad", ["", "   ", "../escape", "a/../b", "..", "///", "..."])
def test_sanitize_slug_rejects_unsafe_inputs(bad: str) -> None:
    with pytest.raises(ValueError):
        sanitize_slug(bad)


@pytest.mark.parametrize(
    ("env_vars", "expected_mode"),
    [
        ({}, "none"),
        (
            {
                "JIRA_URL": "https://jira.example.com",
                "JIRA_USERNAME": "u@example.com",
                "JIRA_API_TOKEN": "tok",
            },
            "none",
        ),
        ({"ATLASSIAN_MCP_URL": "https://mcp.atlassian.com/v2/mcp"}, "none"),
        (
            {
                "ATLASSIAN_MCP_URL": "https://mcp.atlassian.com/v2/mcp",
                "JIRA_USERNAME": "u@example.com",
            },
            "none",
        ),
        (
            {
                "ATLASSIAN_MCP_URL": "https://mcp.atlassian.com/v2/mcp",
                "ATLASSIAN_MCP_TOKEN": "svc-token",
            },
            "http",
        ),
        (
            {
                "ATLASSIAN_MCP_URL": "https://mcp.atlassian.com/v2/mcp",
                "JIRA_USERNAME": "u@example.com",
                "JIRA_API_TOKEN": "tok",
            },
            "http",
        ),
    ],
)
def test_jira_mcp_mode_selection(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    env_vars: dict[str, str],
    expected_mode: str,
) -> None:
    _clear_factory_env(monkeypatch)
    for k, v in env_vars.items():
        monkeypatch.setenv(k, v)

    cfg = load_config(env_path=tmp_path / "missing.env")
    assert cfg.jira_mcp_mode() == expected_mode


def test_atlassian_auth_headers_bearer_and_basic(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _clear_factory_env(monkeypatch)
    assert load_config(env_path=tmp_path / "missing.env").atlassian_auth_headers() == {}

    monkeypatch.setenv("JIRA_USERNAME", "dev@example.com")
    monkeypatch.setenv("JIRA_API_TOKEN", "my-token")
    basic_headers = load_config(env_path=tmp_path / "missing.env").atlassian_auth_headers()
    assert basic_headers["Authorization"].startswith("Basic ")

    # Bearer token takes precedence over Basic auth when both are set.
    monkeypatch.setenv("ATLASSIAN_MCP_TOKEN", "bearer-xyz")
    bearer_headers = load_config(env_path=tmp_path / "missing.env").atlassian_auth_headers()
    assert bearer_headers == {"Authorization": "Bearer bearer-xyz"}


def test_default_ticket_id_formats_year_to_milliseconds() -> None:
    dt = datetime(2026, 12, 28, 22, 5, 19, 456789)
    assert default_ticket_id(dt) == "ticket-20261228220519456"


def test_warm_environment_cache_save_ttl_mismatch_and_override(tmp_path: Path) -> None:
    cfg = FactoryConfig(project="proj-a", workspaces_dir=tmp_path)
    assert resolve_managed_agent_environment(cfg, now=1000.0) == {"type": "remote"}

    save_warm_environment(cfg, "env_warm_123", now=1000.0)
    assert resolve_managed_agent_environment(cfg, now=1060.0) == "env_warm_123"

    # Expired TTL falls back to on-demand remote environment.
    assert resolve_managed_agent_environment(cfg, now=1000.0 + WARM_ENV_TTL_SECONDS + 1) == {"type": "remote"}

    # Mismatched project or managed_agent_id ignores cache.
    other_proj = FactoryConfig(project="proj-b", workspaces_dir=tmp_path)
    assert resolve_managed_agent_environment(other_proj, now=1060.0) == {"type": "remote"}
    other_agent = FactoryConfig(project="proj-a", managed_agent_id="other-agent", workspaces_dir=tmp_path)
    assert resolve_managed_agent_environment(other_agent, now=1060.0) == {"type": "remote"}

    # Explicit MANAGED_AGENT_ENV_ID overrides cache.
    override_cfg = FactoryConfig(project="proj-a", managed_agent_env_id="env_explicit", workspaces_dir=tmp_path)
    assert resolve_managed_agent_environment(override_cfg, now=999999.0) == "env_explicit"
