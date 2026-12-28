"""CLI entrypoint for Software Factory."""

from __future__ import annotations

import argparse
import asyncio
import logging
import shutil
import sys
from pathlib import Path
from typing import Any, Sequence

from google.adk.agents.run_config import RunConfig, StreamingMode
from google.adk.runners import InMemoryRunner
from google.genai.types import Content, Part

from .agent import root_agent
from .config import load_config
from .tools import detect_stack


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="factory",
        description="Software Factory CLI powered by Google ADK and Google Antigravity.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser(
        "check",
        help="Verify offline configuration, stack detection, CLI tools, and root_agent wiring.",
    )

    run_parser = subparsers.add_parser(
        "run",
        help="Run the Software Factory pipeline on a task or GitHub issue.",
    )
    run_parser.add_argument("--task", default="", help="Task description or prompt for the factory.")
    run_parser.add_argument("--issue", default="", help="GitHub issue number or URL.")
    run_parser.add_argument("--repo", default="", help="GitHub repository in owner/repo format.")
    run_parser.add_argument("--ticket-id", default="task-1", help="Ticket identifier used for branch/worktree slug.")
    run_parser.add_argument(
        "--target",
        default="sample_apps/items",
        help="Target repo: 'sample_apps/items', local path, owner/repo, or git URL (default: sample_apps/items).",
    )
    run_parser.add_argument(
        "--verbose",
        action="store_true",
        help="Also emit INFO logs from ADK and Google Antigravity SDK to stderr.",
    )
    return parser


def _run_check() -> int:
    config = load_config()
    cwd = Path.cwd()
    cwd_stack = detect_stack(cwd)
    sample_dir = cwd / "sample_apps" / "items"
    sample_stack = detect_stack(sample_dir) if sample_dir.is_dir() else None

    uv_path = shutil.which("uv")
    git_path = shutil.which("git")
    gh_path = shutil.which("gh")

    tool_names = [getattr(tool, "name", getattr(tool, "__name__", type(tool).__name__)) for tool in root_agent.tools]
    sub_agent_names = [agent.name for agent in root_agent.sub_agents]

    print("Software Factory Offline Check")
    print(f"- root_agent: {root_agent.name} (model={root_agent.model})")
    print(f"- tools: {', '.join(tool_names)}")
    print(f"- sub_agents: {', '.join(sub_agent_names) or '(none)'}")
    print(
        f"- models: factory={config.factory_model}, "
        f"antigravity={config.antigravity_model}, "
        f"managed_agent={config.managed_agent_id}"
    )
    print(
        f"- vertex: enabled={config.use_vertexai}, "
        f"project={config.project or '(unset)'}, "
        f"location={config.location}"
    )
    print(f"- workspaces_dir: {config.workspaces_dir}")
    print(f"- jira_mcp_mode: {config.jira_mcp_mode()}")
    print(f"- stack (cwd): {cwd_stack['stack']} (test={cwd_stack['test_command'] or 'none'})")
    if sample_stack is not None:
        print(
            f"- stack (sample_apps/items): {sample_stack['stack']} "
            f"(test=uv run pytest sample_apps/items/tests)"
            if sample_stack["stack"] == "python"
            else f"- stack (sample_apps/items): {sample_stack['stack']} (test={sample_stack['test_command'] or 'none'})"
        )
    print(f"- binaries: uv={'ok' if uv_path else 'missing'}, git={'ok' if git_path else 'missing'}, gh={'ok' if gh_path else 'missing'}")
    return 0


def _build_run_prompt(args: argparse.Namespace) -> str:
    lines = [
        f"Target: {args.target}",
        f"Ticket ID: {args.ticket_id}",
    ]
    if args.repo:
        lines.append(f"GitHub Repo: {args.repo}")
    if args.issue:
        lines.append(f"GitHub Issue: {args.issue}")
    if args.task:
        lines.append(f"Task: {args.task}")
    return "\n".join(lines)


def _format_brief_args(args: Any) -> str:
    if not isinstance(args, dict) or not args:
        return ""
    pairs = []
    for k, v in list(args.items())[:4]:
        rendered = repr(v)
        if len(rendered) > 60:
            rendered = rendered[:57] + "..."
        pairs.append(f"{k}={rendered}")
    return ", ".join(pairs)


def _format_brief_response(response: Any) -> str:
    if isinstance(response, dict):
        if "ok" in response:
            summary = f"ok={response['ok']}"
            for key in ("branch", "stack", "url", "error", "reason"):
                if response.get(key):
                    summary += f", {key}={response[key]}"
            return summary
        return _format_brief_args(response)
    rendered = str(response)
    return rendered[:100] + ("..." if len(rendered) > 100 else "")


async def _execute_run(prompt: str) -> str:
    print("Starting Software Factory run...", flush=True)
    runner = InMemoryRunner(agent=root_agent, app_name="software_factory")
    session = await runner.session_service.create_session(
        app_name="software_factory",
        user_id="cli-user",
    )
    streamed_author: str | None = None

    def _finish_stream_line() -> None:
        nonlocal streamed_author
        if streamed_author is not None:
            print("", flush=True)
            streamed_author = None

    async for event in runner.run_async(
        user_id="cli-user",
        session_id=session.id,
        new_message=Content(role="user", parts=[Part(text=prompt)]),
        run_config=RunConfig(streaming_mode=StreamingMode.SSE),
    ):
        author = event.author or "factory"

        if event.error_message:
            _finish_stream_line()
            print(
                f"[{author}] ERROR ({event.error_code or 'ERROR'}): {event.error_message}",
                flush=True,
            )
            continue

        for call in event.get_function_calls():
            _finish_stream_line()
            print(f"[{author}] -> {call.name}({_format_brief_args(call.args)})", flush=True)

        for resp in event.get_function_responses():
            _finish_stream_line()
            print(f"[{author}] <- {resp.name}: {_format_brief_response(resp.response)}", flush=True)

        if event.content and event.content.parts:
            text_parts = [
                part.text
                for part in event.content.parts
                if getattr(part, "text", None) and not getattr(part, "thought", False)
            ]
            if text_parts:
                combined = "".join(text_parts) if event.partial else "\n".join(text_parts)
                if event.partial:
                    if streamed_author != author:
                        _finish_stream_line()
                        print(f"[{author}] ", end="", flush=True)
                        streamed_author = author
                    print(combined, end="", flush=True)
                else:
                    if streamed_author == author:
                        _finish_stream_line()
                    else:
                        _finish_stream_line()
                        print(f"[{author}] {combined}", flush=True)

    _finish_stream_line()
    return ""


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "check":
        return _run_check()

    if args.command == "run":
        if not args.task.strip() and not args.issue.strip():
            parser.error("run requires at least --task or --issue")
        if args.verbose:
            logging.basicConfig(
                level=logging.INFO,
                stream=sys.stderr,
                format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
            )
        prompt = _build_run_prompt(args)
        output = asyncio.run(_execute_run(prompt))
        if output:
            print(output)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
