"""Software Engineer ADK BaseAgent wrapping Google Antigravity Agent."""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator, Callable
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

logger = logging.getLogger(__name__)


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
