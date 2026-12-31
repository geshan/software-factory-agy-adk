"""Configuration loading and slug helpers for Software Factory."""

from __future__ import annotations

import base64
import json
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

DEFAULT_LOCATION = "global"
DEFAULT_MODEL = "gemini-4-hydrogen"
DEFAULT_MANAGED_AGENT_ID = "antigravity-preview-05-2026"
DEFAULT_WORKSPACES_DIR = ".factory_workspaces"
WARM_ENV_FILENAME = "managed_agent_env.json"
WARM_ENV_TTL_SECONDS = 20 * 60

_SLUG_UNSAFE_RE = re.compile(r"[^a-z0-9._-]+")
_MULTI_DASH_RE = re.compile(r"-{2,}")


def _env_str(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    if value is None:
        return default
    stripped = value.strip()
    return stripped if stripped else default


def _env_bool(name: str, default: bool = True) -> bool:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return default


def sanitize_slug(raw: str) -> str:
    """Normalize a ticket or repo identifier into a safe branch and directory slug."""
    cleaned = raw.strip()
    if not cleaned or ".." in cleaned:
        raise ValueError(f"Invalid slug {raw!r}: empty or contains path traversal")

    slug = cleaned.lower().replace("/", "-").replace("\\", "-")
    slug = _SLUG_UNSAFE_RE.sub("-", slug)
    slug = _MULTI_DASH_RE.sub("-", slug)
    slug = slug.strip("._-")
    if not slug or slug in {".", ".."}:
        raise ValueError(f"Invalid slug {raw!r}: empty after sanitization")
    return slug


def timestamp_ms(now: datetime | None = None) -> str:
    """Return a compact timestamp from year down to milliseconds (YYYYMMDDHHMMSSmmm)."""
    ts = now or datetime.now()
    return f"{ts.strftime('%Y%m%d%H%M%S')}{ts.microsecond // 1000:03d}"


def default_ticket_id(now: datetime | None = None) -> str:
    """Return a fallback ticket ID timestamped from year down to milliseconds."""
    return f"ticket-{timestamp_ms(now)}"


@dataclass(frozen=True)
class FactoryConfig:
    """Runtime settings for ADK, Antigravity, workspaces, GitHub, and Jira MCP."""

    use_vertexai: bool = True
    project: str | None = None
    location: str = DEFAULT_LOCATION
    factory_model: str = DEFAULT_MODEL
    antigravity_model: str = DEFAULT_MODEL
    managed_agent_id: str = DEFAULT_MANAGED_AGENT_ID
    managed_agent_env_id: str | None = None
    workspaces_dir: Path = Path(DEFAULT_WORKSPACES_DIR)
    github_repo: str | None = None
    jira_url: str | None = None
    jira_username: str | None = None
    jira_api_token: str | None = None
    atlassian_mcp_url: str | None = None
    atlassian_mcp_token: str | None = None

    def jira_mcp_mode(self) -> Literal["http", "none"]:
        """Return active Atlassian remote MCP transport mode (requires URL and auth credentials)."""
        if self.atlassian_mcp_url and self.atlassian_auth_headers():
            return "http"
        return "none"

    def atlassian_auth_headers(self) -> dict[str, str]:
        """Build HTTP Authorization header for Atlassian v2 remote MCP when configured."""
        if self.atlassian_mcp_token:
            return {"Authorization": f"Bearer {self.atlassian_mcp_token}"}
        if self.jira_username and self.jira_api_token:
            encoded = base64.b64encode(
                f"{self.jira_username}:{self.jira_api_token}".encode("utf-8")
            ).decode("ascii")
            return {"Authorization": f"Basic {encoded}"}
        return {}


def load_config(env_path: Path | None = None) -> FactoryConfig:
    """Load configuration from environment variables and optional .env file."""
    if env_path is not None:
        if env_path.is_file():
            load_dotenv(env_path, override=False)
    else:
        load_dotenv(override=False)

    raw_workspaces = _env_str("FACTORY_WORKSPACES_DIR", DEFAULT_WORKSPACES_DIR) or DEFAULT_WORKSPACES_DIR
    workspaces_path = Path(raw_workspaces).expanduser()
    if not workspaces_path.is_absolute():
        workspaces_path = (Path.cwd() / workspaces_path).resolve()
    else:
        workspaces_path = workspaces_path.resolve()

    return FactoryConfig(
        use_vertexai=_env_bool("GOOGLE_GENAI_USE_VERTEXAI", default=True),
        project=_env_str("GOOGLE_CLOUD_PROJECT"),
        location=_env_str("GOOGLE_CLOUD_LOCATION", DEFAULT_LOCATION) or DEFAULT_LOCATION,
        factory_model=_env_str("FACTORY_MODEL", DEFAULT_MODEL) or DEFAULT_MODEL,
        antigravity_model=_env_str("ANTIGRAVITY_MODEL", DEFAULT_MODEL) or DEFAULT_MODEL,
        managed_agent_id=_env_str("MANAGED_AGENT_ID", DEFAULT_MANAGED_AGENT_ID) or DEFAULT_MANAGED_AGENT_ID,
        managed_agent_env_id=_env_str("MANAGED_AGENT_ENV_ID"),
        workspaces_dir=workspaces_path,
        github_repo=_env_str("GITHUB_REPO"),
        jira_url=_env_str("JIRA_URL"),
        jira_username=_env_str("JIRA_USERNAME"),
        jira_api_token=_env_str("JIRA_API_TOKEN"),
        atlassian_mcp_url=_env_str("ATLASSIAN_MCP_URL"),
        atlassian_mcp_token=_env_str("ATLASSIAN_MCP_TOKEN"),
    )


def warm_env_file_path(config: FactoryConfig) -> Path:
    """Return path to the cached ManagedAgent environment metadata file."""
    return config.workspaces_dir / WARM_ENV_FILENAME


def save_warm_environment(
    config: FactoryConfig,
    environment_id: str,
    *,
    now: float | None = None,
) -> Path:
    """Persist a pre-warmed ManagedAgent environment_id for reuse across CLI runs."""
    clean_id = environment_id.strip()
    if not clean_id:
        raise ValueError("environment_id must be non-empty")
    path = warm_env_file_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "environment_id": clean_id,
        "project": config.project or "",
        "managed_agent_id": config.managed_agent_id,
        "created_at": time.time() if now is None else now,
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def resolve_managed_agent_environment(
    config: FactoryConfig,
    *,
    now: float | None = None,
) -> str | dict[str, str]:
    """Return explicit or fresh cached ManagedAgent environment_id, else {'type': 'remote'}."""
    if config.managed_agent_env_id:
        return config.managed_agent_env_id

    path = warm_env_file_path(config)
    if not path.is_file():
        return {"type": "remote"}

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"type": "remote"}

    env_id = str(data.get("environment_id", "")).strip()
    if not env_id:
        return {"type": "remote"}
    if data.get("project", "") != (config.project or ""):
        return {"type": "remote"}
    if data.get("managed_agent_id", "") != config.managed_agent_id:
        return {"type": "remote"}

    try:
        created_at = float(data.get("created_at", 0))
    except (TypeError, ValueError):
        return {"type": "remote"}

    current = time.time() if now is None else now
    if current - created_at > WARM_ENV_TTL_SECONDS:
        return {"type": "remote"}

    return env_id
