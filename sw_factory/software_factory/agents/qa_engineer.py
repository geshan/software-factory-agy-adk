"""QA Engineer ADK BaseAgent wrapping a fresh read-only Google Antigravity Agent."""

from __future__ import annotations

import logging
import re
from collections.abc import AsyncGenerator, Callable
from pathlib import Path
from typing import Any, Literal

from google.adk.agents import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.run_config import StreamingMode
from google.adk.events import Event, EventActions
from google.antigravity import Agent, LocalAgentConfig, types as agy_types
from google.antigravity.hooks import policy
from google.genai.types import Content, Part
from pydantic import Field

from ..config import FactoryConfig
from ..tools import get_git_diff
from .software_engineer import _format_tool_call_progress

logger = logging.getLogger(__name__)
_VERDICT_RE = re.compile(r"\bVERDICT:\s*([A-Za-z]+)\b")


def parse_qa_verdict(text: str) -> Literal["PASS", "FAIL"]:
    """Strictly parse QA verdict, returning PASS only on an explicit VERDICT: PASS."""
    matches = _VERDICT_RE.findall(text or "")
    if matches and matches[-1] == "PASS":
        return "PASS"
    return "FAIL"


class QaEngineerAgent(BaseAgent):
    """Reviews implementation diffs and runs tests in a fresh read-only Antigravity session."""

    config: FactoryConfig
    agent_factory: Callable[[LocalAgentConfig], Any] = Field(default=Agent)

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        state = ctx.session.state
        tech_spec = str(state.get("tech_spec", "")).strip()
        swe_error = str(state.get("swe_error", "")).strip()
        workspace = str(state.get("workspace_path", "")).strip()
        base_ref = str(state.get("base_ref", "")).strip()
        stack = str(state.get("stack", "unknown")).strip() or "unknown"
        test_command = str(state.get("test_command", "")).strip()
        scope_subdir = str(state.get("scope_subdir", "")).strip()
        swe_summary = str(state.get("swe_summary", "")).strip()

        if not tech_spec or swe_error or not workspace:
            reasons = []
            if not tech_spec:
                reasons.append("tech_spec is empty")
            if swe_error:
                reasons.append(f"SWE error: {swe_error}")
            if not workspace:
                reasons.append("workspace_path is empty")
            fail_msg = f"VERDICT: FAIL\nQA blocked prior to review: {'; '.join(reasons)}."
            yield Event(
                invocation_id=ctx.invocation_id,
                author=self.name,
                branch=ctx.branch,
                content=Content(role="model", parts=[Part(text=fail_msg)]),
                actions=EventActions(
                    escalate=False,
                    state_delta={
                        "qa_verdict": "FAIL",
                        "qa_feedback": fail_msg,
                    },
                ),
            )
            return

        diff_context = get_git_diff(workspace, base_ref, scope_subdir=scope_subdir)
        agent_workspace = str(state.get("scoped_workspace_path", "")).strip() or (
            str((Path(workspace) / scope_subdir).resolve()) if scope_subdir else workspace
        )
        scope_note = (
            f"Only inspect files and run tests scoped to `{scope_subdir}/`; ignore files outside it.\n"
            if scope_subdir
            else ""
        )
        system_instructions = (
            "You are an independent QA Engineer reviewing changes in an isolated workspace.\n"
            "You have read-only file access and command execution to run tests.\n"
            f"{scope_note}"
            "Verify specification adherence, edge cases, and qualitative test thoroughness.\n"
            "Do not modify source or test files. End your response with `VERDICT: PASS` or `VERDICT: FAIL`."
        )

        # shortcut: allow_all() with edit/create denies inside workspace for PoC, upgrade to explicit read-only allowlist and RunCommandConfig(enable_sandbox=True) for production
        agy_config = LocalAgentConfig(
            vertex=self.config.use_vertexai,
            project=self.config.project,
            location=self.config.location,
            model=self.config.antigravity_model,
            workspaces=[agent_workspace],
            system_instructions=system_instructions,
            policies=[
                policy.allow_all(),
                policy.deny("edit_file"),
                policy.deny("create_file"),
                *policy.workspace_only([agent_workspace]),
            ],
        )

        prompt = (
            f"Detected stack: {stack}\n"
            f"Test command: {test_command or 'none detected'}\n\n"
            f"Technical Specification:\n{tech_spec}\n\n"
            f"Software Engineer Summary:\n{swe_summary or '(none)'}\n\n"
            f"Git Diff Context:\n{diff_context}\n\n"
            "Review Instructions:\n"
            "1. Inspect the modified and added files in the workspace.\n"
            "2. Check that every requirement in the technical specification is satisfied.\n"
            "3. Assess qualitative test thoroughness (meaningful assertions, edge cases, error paths).\n"
            f"4. Run `{test_command}` (if available) and verify all tests pass.\n"
            "5. List concrete defects if any, and end with a final line: VERDICT: PASS or VERDICT: FAIL."
        )

        sse_enabled = (
            ctx.run_config is not None
            and ctx.run_config.streaming_mode == StreamingMode.SSE
        )
        logger.info("QA Engineer fresh read-only review starting in %s", agent_workspace)
        yield Event(
            invocation_id=ctx.invocation_id,
            author=self.name,
            branch=ctx.branch,
            content=Content(
                role="model",
                parts=[Part(text=f"Starting fresh read-only review in {agent_workspace}...")],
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
                            logger.info("QA Engineer %s", progress)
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
                    qa_output = "".join(streamed_parts).strip()
                    if not qa_output:
                        qa_output = (await response.text()).strip()
                else:
                    qa_output = (await response.text()).strip()
        except Exception as exc:
            qa_output = f"VERDICT: FAIL\nQA execution failed: {exc}"

        verdict = parse_qa_verdict(qa_output)
        logger.info("QA Engineer review completed with VERDICT: %s", verdict)
        yield Event(
            invocation_id=ctx.invocation_id,
            author=self.name,
            branch=ctx.branch,
            content=Content(role="model", parts=[Part(text=qa_output)]),
            actions=EventActions(
                escalate=(verdict == "PASS"),
                state_delta={
                    "qa_verdict": verdict,
                    "qa_feedback": qa_output,
                },
            ),
        )
