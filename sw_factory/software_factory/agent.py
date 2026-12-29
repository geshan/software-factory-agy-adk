"""Root ADK coordinator and factory pipeline wiring."""

from __future__ import annotations

from typing import Any

from google.adk.agents import LlmAgent, LoopAgent, SequentialAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps import App
from google.genai.types import Content, Part

from .agents import QaEngineerAgent, SoftwareEngineerAgent, build_team_lead_agent
from .config import FactoryConfig, load_config
from .tools import (
    build_atlassian_mcp_toolset,
    create_draft_pr,
    fetch_github_issue,
    prepare_workspace,
)

_COORDINATOR_INSTRUCTION = """You are the Software Factory Coordinator for GitHub repositories and issues.

Follow this workflow strictly for every request:
1. Issue / Ticket Intake:
   - Fetch the GitHub issue using `fetch_github_issue` (or fetch the Jira issue via Atlassian MCP tools if a Jira key is provided).
   - If the user did not supply a GitHub repository (`owner/repo` or URL) or an issue reference, ask for it before continuing.
2. Workspace Preparation:
   - Call `prepare_workspace` with `repo` (`owner/repo` or GitHub URL) and `ticket_id` (for example, `issue-1` or `proj-42`).
3. Engineering & Delivery Pipeline:
   - Transfer directly to `factory_pipeline` using `transfer_to_agent(agent_name="factory_pipeline")`.
   - Do NOT call `create_draft_pr` yourself before transferring; `factory_pipeline` runs Team Lead (`team_lead`), the SWE + QA retry loop (`swe_qa_loop`, max 3 iterations), and automatically opens a Draft PR when `qa_verdict == "PASS"` (or escalates QA failures if QA does not pass)."""


def _build_pr_title(ticket_id: str, ticket_summary: str) -> str:
    first_line = next((line.strip() for line in ticket_summary.splitlines() if line.strip()), "")
    if first_line:
        title = first_line[:72].rstrip()
        return title
    return f"feat({ticket_id}): automated software factory change"


def _publish_draft_pr_if_passed(callback_context: CallbackContext) -> Content:
    """Open a Draft PR after factory_pipeline finishes if QA passed, else escalate QA findings."""
    state = callback_context.state
    qa_verdict = str(state.get("qa_verdict", "")).strip()
    qa_feedback = str(state.get("qa_feedback", "")).strip()
    workspace = str(state.get("workspace_path", "")).strip()
    branch = str(state.get("branch", "")).strip()
    ticket_id = str(state.get("ticket_id", "task")).strip() or "task"
    ticket_summary = str(state.get("ticket_summary", "")).strip()
    swe_summary = str(state.get("swe_summary", "")).strip()

    if qa_verdict != "PASS":
        state["pr_result"] = {"ok": False, "skipped": True, "reason": "QA verdict is not PASS"}
        text = (
            f"QA did not pass (verdict: {qa_verdict or 'FAIL'}). No Draft PR was opened.\n"
            f"Branch: {branch or 'n/a'}\n"
            f"Workspace: {workspace or 'n/a'}\n\n"
            f"QA Findings:\n{qa_feedback or '(none)'}"
        )
        return Content(role="model", parts=[Part(text=text)])

    title = _build_pr_title(ticket_id, ticket_summary)
    body = (
        f"## Summary\n\n"
        f"Automated Draft PR created by Software Factory for `{ticket_id}`.\n\n"
        f"### Software Engineer Summary\n{swe_summary or '(none)'}\n\n"
        f"### QA Verification\n{qa_feedback or 'VERDICT: PASS'}\n"
    )
    pr_result = create_draft_pr(
        title=title,
        body=body,
        workspace_path=workspace,
        tool_context=callback_context,
    )
    state["pr_result"] = pr_result

    if pr_result.get("ok") and pr_result.get("url"):
        text = (
            f"QA passed. Draft PR opened: {pr_result['url']}\n"
            f"Branch: {pr_result.get('branch', branch)}\n"
            f"Workspace: {workspace}"
        )
    elif pr_result.get("ok") and pr_result.get("skipped"):
        text = (
            f"QA passed. Draft PR skipped ({pr_result.get('reason', 'local only')}).\n"
            f"Branch: {branch or 'n/a'}\n"
            f"Workspace: {workspace}"
        )
    else:
        text = (
            f"QA passed, but Draft PR creation failed: {pr_result.get('error', 'unknown error')}.\n"
            f"Local changes remain on branch `{branch or 'n/a'}` in `{workspace}`."
        )
    return Content(role="model", parts=[Part(text=text)])


def build_root_agent(
    config: FactoryConfig | None = None,
    *,
    swe_agent_factory: Any = None,
    qa_agent_factory: Any = None,
    include_mcp: bool = True,
) -> LlmAgent:
    """Build the Software Factory root coordinator agent without requiring ADC at import time."""
    cfg = config or load_config()
    team_lead = build_team_lead_agent(cfg)

    swe_kwargs: dict[str, Any] = {}
    if swe_agent_factory is not None:
        swe_kwargs["agent_factory"] = swe_agent_factory
    swe = SoftwareEngineerAgent(
        name="software_engineer",
        description="Implements the technical specification using Google Antigravity inside the isolated workspace.",
        config=cfg,
        **swe_kwargs,
    )

    qa_kwargs: dict[str, Any] = {}
    if qa_agent_factory is not None:
        qa_kwargs["agent_factory"] = qa_agent_factory
    qa = QaEngineerAgent(
        name="qa_engineer",
        description="Reviews diffs and runs tests in a fresh read-only Google Antigravity session.",
        config=cfg,
        **qa_kwargs,
    )

    qa_loop = LoopAgent(
        name="swe_qa_loop",
        description="Iteratively implements and verifies changes up to 3 attempts.",
        sub_agents=[swe, qa],
        max_iterations=3,
    )
    factory_pipeline = SequentialAgent(
        name="factory_pipeline",
        description="Runs Team Lead specification, SWE + QA quality gate loop, and opens a Draft PR when QA passes.",
        sub_agents=[team_lead, qa_loop],
        after_agent_callback=_publish_draft_pr_if_passed,
    )

    mcp_toolset = build_atlassian_mcp_toolset(cfg) if include_mcp else None
    tools: list[Any] = [
        prepare_workspace,
        fetch_github_issue,
        create_draft_pr,
        *([mcp_toolset] if mcp_toolset else []),
    ]

    return LlmAgent(
        name="software_factory_coordinator",
        model=cfg.factory_model,
        description="Coordinates ticket intake, workspace isolation, spec/SWE/QA pipeline, and Draft PR creation.",
        instruction=_COORDINATOR_INSTRUCTION,
        tools=tools,
        sub_agents=[factory_pipeline],
    )


root_agent = build_root_agent()
app = App(
    name="software_factory",
    root_agent=root_agent,
    context_cache_config=ContextCacheConfig(),
)
