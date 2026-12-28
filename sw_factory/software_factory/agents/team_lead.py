"""Team Lead agent powered by ADK ManagedAgent."""

from __future__ import annotations

from google.adk.agents import ManagedAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.readonly_context import ReadonlyContext

from ..config import FactoryConfig


def _team_lead_instruction(ctx: ReadonlyContext) -> str:
    state = ctx.state
    ticket_summary = str(state.get("ticket_summary", "")).strip() or "No external ticket fetched; use the user prompt."
    repo_summary = str(state.get("repo_summary", "")).strip() or "Repository summary unavailable."
    stack = str(state.get("stack", "unknown")).strip() or "unknown"
    test_command = str(state.get("test_command", "")).strip() or "none detected"
    scope_subdir = str(state.get("scope_subdir", "")).strip()
    workspace_path = str(state.get("scoped_workspace_path", "")).strip() or str(state.get("workspace_path", "")).strip()

    scope_line = (
        f"Limit all code and test changes strictly to `{scope_subdir}/`. "
        "Do NOT inspect, modify, or run tests outside that subdirectory (such as factory code or root factory tests)."
        if scope_subdir
        else "Work across the prepared repository root as needed."
    )

    return (
        "You are the Team Lead for Software Factory.\n"
        "Produce a clear, concrete, stack-aware technical specification for the Software Engineer.\n"
        "Do NOT inspect the remote sandbox filesystem, run shell commands, or create or edit files; "
        "reply directly in text with the specification only.\n\n"
        f"Workspace: {workspace_path or 'not set'}\n"
        f"Detected stack: {stack}\n"
        f"Default test command: {test_command}\n"
        f"Scope guidance: {scope_line}\n\n"
        "Ticket / Requirement Context:\n"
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


def build_team_lead_agent(config: FactoryConfig) -> ManagedAgent:
    """Construct the Team Lead ADK ManagedAgent."""
    return ManagedAgent(
        name="team_lead",
        description="Authors a stack-aware technical specification from the ticket and repository context.",
        agent_id=config.managed_agent_id,
        environment={"type": "remote"},
        instruction=_team_lead_instruction,
        after_agent_callback=_capture_tech_spec,
    )
