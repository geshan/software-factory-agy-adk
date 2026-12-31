"""Team Lead agent powered by ADK ManagedAgent."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from google.adk.agents import ManagedAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.readonly_context import ReadonlyContext

from ..config import FactoryConfig, resolve_managed_agent_environment, save_warm_environment


def _team_lead_instruction(ctx: ReadonlyContext) -> str:
    state = ctx.state
    ticket_summary = str(state.get("ticket_summary", "")).strip() or "No external ticket fetched; use the user prompt."
    repo_summary = str(state.get("repo_summary", "")).strip() or "Repository summary unavailable."
    stack = str(state.get("stack", "unknown")).strip() or "unknown"
    test_command = str(state.get("test_command", "")).strip() or "none detected"
    workspace_path = str(state.get("workspace_path", "")).strip()

    return (
        "You are the Team Lead for Software Factory.\n"
        "Produce a clear, concrete, stack-aware technical specification for the Software Engineer.\n"
        "Do NOT inspect the remote sandbox filesystem, run shell commands, or create or edit files; "
        "reply directly in text with the specification only.\n\n"
        f"Workspace: {workspace_path or 'not set'}\n"
        f"Detected stack: {stack}\n"
        f"Default test command: {test_command}\n\n"
        "Ticket / Issue Context:\n"
        f"{ticket_summary}\n\n"
        "Repository Overview:\n"
        f"{repo_summary}\n\n"
        "Your specification MUST include:\n"
        "1. Goal and acceptance criteria.\n"
        "2. Exact files and modules to create or modify.\n"
        "3. Data models, API endpoints, or function contracts and edge cases.\n"
        f"4. Specific unit and integration tests to add or update for `{stack}` (verified via `{test_command}`).\n"
        "Keep the specification concise, unambiguous, and directly implementable."
    )


def _capture_tech_spec(callback_context: CallbackContext) -> None:
    """Persist the latest non-partial Team Lead text for this invocation into state['tech_spec']."""
    latest_text = ""
    invocation_id = callback_context.invocation_id
    for event in callback_context.session.events:
        if event.invocation_id != invocation_id:
            continue
        if event.author != "team_lead" or event.partial:
            continue
        if event.content is None or not event.content.parts:
            continue
        text_parts = [
            part.text.strip()
            for part in event.content.parts
            if getattr(part, "text", None) and not getattr(part, "thought", False)
        ]
        combined = "\n".join(part for part in text_parts if part)
        if combined:
            latest_text = combined

    callback_context.state["tech_spec"] = latest_text


async def warmup_team_lead_environment(
    config: FactoryConfig,
    *,
    client_factory: Callable[..., Any] | None = None,
) -> str:
    """Pre-provision a remote ManagedAgent sandbox and cache its environment_id locally."""
    if config.use_vertexai and not config.project:
        raise ValueError("GOOGLE_CLOUD_PROJECT must be set before running warmup.")

    if client_factory is None:
        from google.genai import Client

        client = Client(
            vertexai=config.use_vertexai,
            project=config.project,
            location="global",
        )
    else:
        client = client_factory(
            vertexai=config.use_vertexai,
            project=config.project,
            location="global",
        )

    stream = await client.aio.interactions.create(
        agent=config.managed_agent_id,
        environment={"type": "remote"},
        background=True,
        stream=True,
        input="Reply READY.",
        system_instruction="Reply with READY only. Do not use any tools.",
    )
    env_id = ""
    async for event in stream:
        interaction = getattr(event, "interaction", None)
        extracted = getattr(interaction, "environment_id", None) or getattr(event, "environment_id", None)
        if isinstance(extracted, str) and extracted.strip():
            env_id = extracted.strip()

    if not env_id:
        raise RuntimeError(
            f"ManagedAgent {config.managed_agent_id!r} completed without returning an environment_id."
        )

    save_warm_environment(config, env_id)
    return env_id


def build_team_lead_agent(config: FactoryConfig) -> ManagedAgent:
    """Construct the Team Lead ADK ManagedAgent."""
    return ManagedAgent(
        name="team_lead",
        description="Authors a stack-aware technical specification from the ticket and repository context.",
        agent_id=config.managed_agent_id,
        environment=resolve_managed_agent_environment(config),
        instruction=_team_lead_instruction,
        after_agent_callback=_capture_tech_spec,
    )
