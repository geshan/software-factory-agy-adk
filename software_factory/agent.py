"""Root ADK coordinator and factory pipeline wiring."""

from __future__ import annotations

from typing import Any

from google.adk.agents import LlmAgent, LoopAgent, SequentialAgent
from google.adk.tools.agent_tool import AgentTool

from .agents import QaEngineerAgent, SoftwareEngineerAgent, build_team_lead_agent
from .config import FactoryConfig, load_config
from .tools import (
    build_atlassian_mcp_toolset,
    create_draft_pr,
    fetch_github_issue,
    prepare_workspace,
)

_COORDINATOR_INSTRUCTION = """You are the Software Factory Coordinator.

Follow this workflow strictly for every request:
1. Ticket / Requirement Intake:
   - If the user references a GitHub issue number or URL, call `fetch_github_issue`.
   - If the user references a Jira issue and Jira MCP tools are available, fetch the Jira issue details.
   - Otherwise use the user's plain-text task description directly.
2. Workspace Preparation:
   - Call `prepare_workspace` with the target (`"sample_app"`, local repo path, `owner/repo`, or git URL) and a safe `ticket_id`.
3. Engineering Pipeline:
   - Invoke the `factory_pipeline` tool with the full task and ticket context.
   - The pipeline runs Team Lead (`team_lead`) followed by the SWE + QA retry loop (`swe_qa_loop`, max 3 iterations).
4. Delivery Gate:
   - Check the resulting session state (`qa_verdict`, `qa_feedback`, `branch`, `workspace_path`).
   - ONLY when `qa_verdict == "PASS"`, call `create_draft_pr` with a clear PR title and body summarizing the changes and QA results (if no git remote is configured, report the local branch and workspace path).
   - If `qa_verdict != "PASS"` after the retry loop completes, DO NOT call `create_draft_pr`. Escalate the QA failure findings (`qa_feedback`) clearly to the user."""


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
        description="Runs Team Lead specification followed by the SWE and QA quality gate loop.",
        sub_agents=[team_lead, qa_loop],
    )

    mcp_toolset = build_atlassian_mcp_toolset(cfg) if include_mcp else None
    tools: list[Any] = [
        prepare_workspace,
        fetch_github_issue,
        create_draft_pr,
        AgentTool(agent=factory_pipeline),
        *([mcp_toolset] if mcp_toolset else []),
    ]

    return LlmAgent(
        name="software_factory_coordinator",
        model=cfg.factory_model,
        description="Coordinates ticket intake, workspace isolation, spec/SWE/QA pipeline, and Draft PR creation.",
        instruction=_COORDINATOR_INSTRUCTION,
        tools=tools,
    )


root_agent = build_root_agent()
