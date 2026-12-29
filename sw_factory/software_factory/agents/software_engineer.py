"""Software Engineer ADK BaseAgent wrapping Google Antigravity Agent."""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator, Callable, Mapping
from typing import Any

from google.adk.agents import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.run_config import StreamingMode
from google.adk.events import Event, EventActions
from google.antigravity import Agent, LocalAgentConfig, types as agy_types
from google.antigravity.hooks import policy
from google.genai.types import Content, Part
from pydantic import Field

from ..config import FactoryConfig
from ..tools import comment_on_github_issue

logger = logging.getLogger(__name__)


def _build_antigravity_atlassian_mcp(config: FactoryConfig) -> agy_types.BaseMcpServerConfig | None:
    """Build a Google Antigravity Streamable HTTP MCP config for Atlassian v2 remote MCP."""
    if config.jira_mcp_mode() != "http" or not config.atlassian_mcp_url:
        return None
    headers = config.atlassian_auth_headers()
    return agy_types.McpStreamableHttpServer(
        name="atlassian",
        url=config.atlassian_mcp_url,
        headers=headers or None,
    )


def _format_tool_call_progress(tool_call: agy_types.ToolCall) -> str:
    args = tool_call.args or {}
    cmd = args.get("CommandLine") or args.get("command")
    if isinstance(cmd, str) and cmd.strip():
        snippet = cmd.strip().splitlines()[0][:80]
        return f"[tool] {tool_call.name}: {snippet}"
    target = (
        tool_call.canonical_path
        or args.get("path")
        or args.get("file_path")
        or args.get("TargetFile")
        or args.get("directory_path")
    )
    if isinstance(target, str) and target.strip():
        return f"[tool] {tool_call.name}: {target.strip()}"
    return f"[tool] {tool_call.name}"


class SoftwareEngineerAgent(BaseAgent):
    """Implements the Team Lead's technical specification inside an isolated workspace."""

    config: FactoryConfig
    agent_factory: Callable[[LocalAgentConfig], Any] = Field(default=Agent)

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        state = ctx.session.state
        iteration = int(state.get("loop_iteration", 0)) + 1
        tech_spec = str(state.get("tech_spec", "")).strip()
        workspace = str(state.get("workspace_path", "")).strip()
        branch = str(state.get("branch", "")).strip()
        stack = str(state.get("stack", "unknown")).strip() or "unknown"
        test_command = str(state.get("test_command", "")).strip()
        qa_feedback = str(state.get("qa_feedback", "")).strip()

        if not tech_spec or not workspace:
            missing = []
            if not tech_spec:
                missing.append("tech_spec")
            if not workspace:
                missing.append("workspace_path")
            err_msg = f"Software Engineer cannot run: missing required state ({', '.join(missing)})."
            yield Event(
                invocation_id=ctx.invocation_id,
                author=self.name,
                branch=ctx.branch,
                content=Content(role="model", parts=[Part(text=err_msg)]),
                actions=EventActions(
                    state_delta={
                        "loop_iteration": iteration,
                        "swe_summary": "",
                        "swe_error": err_msg,
                    }
                ),
            )
            return

        system_instructions = (
            "You are a senior Software Engineer working inside an isolated cloned GitHub repository.\n"
            "Stay on the already checked out factory branch; do not create or switch git branches.\n"
            "Implement the specification cleanly, write thorough tests, and run the test suite.\n"
            "After all tests pass, update any existing documentation (such as README.md or relevant docs) "
            "if present to reflect the new feature or code changes."
        )

        # shortcut: allow_all() inside workspace for PoC, upgrade to explicit allowlist and RunCommandConfig(enable_sandbox=True) for production
        agy_config = LocalAgentConfig(
            vertex=self.config.use_vertexai,
            project=self.config.project,
            location=self.config.location,
            model=self.config.antigravity_model,
            workspaces=[workspace],
            system_instructions=system_instructions,
            policies=[policy.allow_all(), *policy.workspace_only([workspace])],
        )

        prompt_parts = [
            f"Iteration: {iteration}",
            f"Detected stack: {stack}",
            f"Test command: {test_command or 'none detected'}",
        ]
        if branch:
            prompt_parts.append(
                f"Git branch (already checked out, stay on this branch): {branch}"
            )
        prompt_parts.append(f"\nTechnical Specification:\n{tech_spec}")
        if qa_feedback:
            prompt_parts.append(
                f"\nPrevious QA Feedback (address every issue raised):\n{qa_feedback}"
            )
        prompt_parts.append(
            "\nImplement all required code and tests, run the test command to verify all tests pass, "
            "then update any existing documentation (such as README.md) if present with the new feature "
            "or code changes, and summarize the files changed and test results."
        )
        prompt = "\n".join(prompt_parts)

        sse_enabled = (
            ctx.run_config is not None
            and ctx.run_config.streaming_mode == StreamingMode.SSE
        )
        logger.info("Software Engineer iteration %s starting in %s", iteration, workspace)
        yield Event(
            invocation_id=ctx.invocation_id,
            author=self.name,
            branch=ctx.branch,
            content=Content(
                role="model",
                parts=[Part(text=f"Starting iteration {iteration} in {workspace} (stack: {stack})...")],
            ),
        )

        try:
            async with self.agent_factory(agy_config) as agy_agent:
                response = await agy_agent.chat(prompt)
                if hasattr(response, "chunks"):
                    streamed_parts: list[str] = []
                    async for chunk in response.chunks:
                        if isinstance(chunk, agy_types.ToolCall):
                            progress = _format_tool_call_progress(chunk)
                            logger.info("Software Engineer %s", progress)
                            yield Event(
                                invocation_id=ctx.invocation_id,
                                author=self.name,
                                branch=ctx.branch,
                                content=Content(role="model", parts=[Part(text=progress)]),
                            )
                        elif isinstance(chunk, agy_types.Text) and chunk.text:
                            streamed_parts.append(chunk.text)
                            if sse_enabled:
                                yield Event(
                                    invocation_id=ctx.invocation_id,
                                    author=self.name,
                                    branch=ctx.branch,
                                    partial=True,
                                    content=Content(role="model", parts=[Part(text=chunk.text)]),
                                )
                    summary = "".join(streamed_parts).strip()
                    if not summary:
                        summary = (await response.text()).strip()
                else:
                    summary = (await response.text()).strip()
            logger.info("Software Engineer iteration %s completed", iteration)
        except Exception as exc:
            err_msg = f"Software Engineer execution failed: {exc}"
            yield Event(
                invocation_id=ctx.invocation_id,
                author=self.name,
                branch=ctx.branch,
                content=Content(role="model", parts=[Part(text=err_msg)]),
                actions=EventActions(
                    state_delta={
                        "loop_iteration": iteration,
                        "swe_summary": "",
                        "swe_error": err_msg,
                    }
                ),
            )
            return

        if not summary:
            summary = "Software Engineer completed with an empty summary."

        yield Event(
            invocation_id=ctx.invocation_id,
            author=self.name,
            branch=ctx.branch,
            content=Content(role="model", parts=[Part(text=summary)]),
            actions=EventActions(
                state_delta={
                    "loop_iteration": iteration,
                    "swe_summary": summary,
                    "swe_error": "",
                }
            ),
        )

    async def update_ticket_after_pr(
        self,
        state: Mapping[str, Any],
        pr_url: str,
    ) -> dict[str, Any]:
        """Update the originating Jira ticket or GitHub issue after a Draft PR is opened."""
        clean_pr_url = pr_url.strip()
        if not clean_pr_url:
            return {"ok": False, "skipped": True, "reason": "pr_url is required"}

        ticket_source = str(state.get("ticket_source", "")).strip().lower()
        jira_key = str(state.get("jira_issue_key", "")).strip()
        github_ref = str(state.get("github_issue_ref", "")).strip()
        github_repo = str(state.get("github_issue_repo", "")).strip()

        if ticket_source == "jira" or (not ticket_source and jira_key):
            resolved_key = jira_key or str(state.get("ticket_id", "")).strip().upper()
            if not resolved_key:
                return {"ok": False, "skipped": True, "source": "jira", "reason": "jira_issue_key is not set"}

            atlassian_mcp = _build_antigravity_atlassian_mcp(self.config)
            if atlassian_mcp is None:
                return {
                    "ok": False,
                    "skipped": True,
                    "source": "jira",
                    "issue_key": resolved_key,
                    "reason": "Atlassian MCP is not configured",
                }

            agy_config = LocalAgentConfig(
                vertex=self.config.use_vertexai,
                project=self.config.project,
                location=self.config.location,
                model=self.config.antigravity_model,
                system_instructions=(
                    "You are the Software Engineer updating a Jira ticket after opening a Draft PR.\n"
                    "Use only the configured Atlassian MCP tools."
                ),
                mcp_servers=[atlassian_mcp],
                policies=[policy.deny_all(), policy.allow(atlassian_mcp)],
            )
            jira_site = str(state.get("jira_site_url", "")).strip() or (self.config.jira_url or "")
            site_line = f"Atlassian site (pass as cloudId): {jira_site}\n" if jira_site else ""
            prompt = (
                f"A Draft PR has been opened for Jira ticket `{resolved_key}`: {clean_pr_url}\n"
                f"{site_line}\n"
                "Complete both actions using the Atlassian v2 MCP tools:\n"
                f"1. Move `{resolved_key}` to \"In Progress\" (or the equivalent next workflow column/status if named differently).\n"
                f"2. Add a comment on `{resolved_key}` containing the Draft PR link: {clean_pr_url}\n\n"
                "Briefly report the updated Jira status and confirm the comment was posted."
            )
            try:
                async with self.agent_factory(agy_config) as agy_agent:
                    response = await agy_agent.chat(prompt)
                    summary = (await response.text()).strip()
            except Exception as exc:
                logger.warning("Failed to update Jira ticket %s: %s", resolved_key, exc)
                return {
                    "ok": False,
                    "source": "jira",
                    "issue_key": resolved_key,
                    "error": str(exc),
                }

            return {
                "ok": True,
                "source": "jira",
                "issue_key": resolved_key,
                "pr_url": clean_pr_url,
                "summary": summary or f"Moved {resolved_key} and commented {clean_pr_url}.",
            }

        if ticket_source == "github" or (not ticket_source and github_ref):
            if not github_ref:
                return {"ok": False, "skipped": True, "source": "github", "reason": "github_issue_ref is not set"}
            return comment_on_github_issue(
                issue_ref=github_ref,
                pr_url=clean_pr_url,
                repo=github_repo,
            )

        return {"ok": True, "skipped": True, "reason": "no GitHub issue or Jira ticket recorded"}
