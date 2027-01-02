"""CLI entrypoint for Software Factory."""

from __future__ import annotations

import argparse
import asyncio
import logging
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import urlparse

from google.adk.agents.run_config import RunConfig, StreamingMode
from google.adk.runners import InMemoryRunner
from google.genai.types import Content, Part

from .agent import app, root_agent
from .agents.team_lead import warmup_team_lead_environment
from .config import (
    default_ticket_id,
    load_config,
    resolve_managed_agent_environment,
    warm_env_file_path,
)
from .tools import detect_stack, dry_run_atlassian, dry_run_github

_GITHUB_ISSUE_URL_RE = re.compile(r"github\.com/([^/]+/[^/]+)/issues/(\d+)")
_JIRA_ISSUE_URL_RE = re.compile(
    r"(?:/browse/|selectedIssue=)([A-Za-z][A-Za-z0-9_]+-\d+)",
    re.IGNORECASE,
)
_JIRA_KEY_RE = re.compile(r"^([A-Za-z][A-Za-z0-9_]+-\d+)$")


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

    subparsers.add_parser(
        "warmup",
        help="Pre-warm the Team Lead ManagedAgent remote sandbox and cache its environment_id.",
    )

    dry_run_parser = subparsers.add_parser(
        "dry-run",
        help="Verify provider auth and test a read-only GET API call (github or atlassian).",
    )
    dry_run_subparsers = dry_run_parser.add_subparsers(dest="provider", required=True)

    gh_dry_parser = dry_run_subparsers.add_parser(
        "github",
        help="Verify GitHub CLI auth and test a read-only GET API call (user, repo, or issue).",
    )
    gh_dry_parser.add_argument(
        "--repo",
        default="",
        help="Optional GitHub repository in owner/repo format (defaults to GITHUB_REPO in .env or authenticated user).",
    )
    gh_dry_parser.add_argument(
        "--issue",
        default="",
        help="Optional GitHub issue number or full GitHub issue URL to GET.",
    )

    atlassian_dry_parser = dry_run_subparsers.add_parser(
        "atlassian",
        help="Verify Atlassian v2 remote MCP auth and test a read-only GET tool call.",
    )
    atlassian_dry_parser.add_argument(
        "--issue",
        default="",
        help="Optional Jira issue key or URL to fetch via getJiraIssue (e.g. PROJ-42 or https://your-domain.atlassian.net/browse/PROJ-42).",
    )
    atlassian_dry_parser.add_argument(
        "--site",
        default="",
        help="Optional Atlassian site URL/cloudId (defaults to --issue URL origin or JIRA_URL in .env).",
    )

    run_parser = subparsers.add_parser(
        "run",
        help="Run the Software Factory pipeline on a GitHub issue or Jira ticket.",
    )
    issue_group = run_parser.add_mutually_exclusive_group(required=True)
    issue_group.add_argument(
        "--issue",
        default="",
        help="GitHub issue number or full GitHub issue URL (e.g. 1 or https://github.com/owner/repo/issues/1).",
    )
    issue_group.add_argument(
        "--jira-issue",
        default="",
        help="Jira issue key or URL (e.g. PROJ-42 or https://your-domain.atlassian.net/browse/PROJ-42).",
    )
    run_parser.add_argument(
        "--repo",
        default="",
        help="GitHub repository in owner/repo format (defaults to repo in GitHub issue URL or GITHUB_REPO in .env).",
    )
    run_parser.add_argument(
        "--ticket-id",
        default="",
        help="Optional ticket identifier for the git branch slug (default: issue-<num> or Jira key).",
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
    resolved_env = resolve_managed_agent_environment(config)
    env_status = f"warm ({resolved_env})" if isinstance(resolved_env, str) else "cold (on-demand remote)"
    print(f"- managed_agent_env: {env_status}")
    print(
        f"- vertex: enabled={config.use_vertexai}, "
        f"project={config.project or '(unset)'}, "
        f"location={config.location}"
    )
    print(f"- workspaces_dir: {config.workspaces_dir}")
    print(f"- github_repo: {config.github_repo or '(unset)'}")
    print(f"- jira_mcp_mode: {config.jira_mcp_mode()}")
    print(f"- stack (cwd): {cwd_stack['stack']} (test={cwd_stack['test_command'] or 'none'})")
    print(f"- binaries: uv={'ok' if uv_path else 'missing'}, git={'ok' if git_path else 'missing'}, gh={'ok' if gh_path else 'missing'}")
    return 0


def _extract_jira_key(raw: str) -> str:
    cleaned = raw.strip().rstrip("/")
    url_match = _JIRA_ISSUE_URL_RE.search(cleaned)
    if url_match:
        return url_match.group(1).upper()
    key_match = _JIRA_KEY_RE.match(cleaned)
    if key_match:
        return key_match.group(1).upper()
    return ""


def _resolve_repo_and_ticket_id(args: argparse.Namespace) -> tuple[str, str, str]:
    jira_issue = (args.jira_issue or "").strip()
    if jira_issue:
        repo = args.repo.strip() or (load_config().github_repo or "")
        jira_key = _extract_jira_key(jira_issue)
        ticket_id = args.ticket_id.strip() or jira_key
        return repo, ticket_id, jira_key

    issue = (args.issue or "").strip()
    url_match = _GITHUB_ISSUE_URL_RE.search(issue)

    repo = args.repo.strip()
    if not repo and url_match:
        repo = url_match.group(1)
    if not repo:
        repo = load_config().github_repo or ""

    ticket_id = args.ticket_id.strip()
    if not ticket_id:
        if url_match:
            ticket_id = f"issue-{url_match.group(2)}"
        else:
            num_match = re.search(r"(\d+)\s*$", issue.rstrip("/"))
            ticket_id = f"issue-{num_match.group(1)}" if num_match else default_ticket_id()

    return repo, ticket_id, ""


def _extract_jira_site_url(raw: str) -> str:
    parsed = urlparse(raw.strip())
    if parsed.scheme in {"http", "https"} and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}"
    return ""


def _build_run_prompt(
    repo: str,
    issue: str,
    ticket_id: str,
    *,
    ticket_source: str = "github",
    jira_key: str = "",
    jira_site: str = "",
) -> str:
    if ticket_source == "jira":
        lines = [
            f"GitHub Repo: {repo}",
            f"Jira Issue: {issue}",
        ]
        if jira_key:
            lines.append(f"Jira Issue Key: {jira_key}")
        if jira_site:
            lines.append(f"Jira Site (cloudId): {jira_site}")
        lines.extend(
            [
                f"Ticket ID: {ticket_id}",
                "Ticket Source: jira",
            ]
        )
        return "\n".join(lines)

    return "\n".join(
        [
            f"GitHub Repo: {repo}",
            f"GitHub Issue: {issue}",
            f"Ticket ID: {ticket_id}",
            "Ticket Source: github",
        ]
    )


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
    runner = InMemoryRunner(app=app)
    session = await runner.session_service.create_session(
        app_name=app.name,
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


def _run_warmup() -> int:
    config = load_config()
    print(
        f"Warming up Team Lead ManagedAgent ({config.managed_agent_id}) "
        f"on project {config.project or '(unset)'}...",
        flush=True,
    )
    t0 = time.monotonic()
    try:
        env_id = asyncio.run(warmup_team_lead_environment(config))
    except Exception as exc:
        print(f"Warmup failed: {exc}", file=sys.stderr)
        return 1
    elapsed = time.monotonic() - t0
    print(f"Warm environment ready in {elapsed:.1f}s: {env_id}", flush=True)
    print(f"Cached at {warm_env_file_path(config)} (reused automatically for 20 min).", flush=True)
    return 0


def _run_dry_run_github(args: argparse.Namespace) -> int:
    issue_ref = (args.issue or "").strip()
    repo = (args.repo or "").strip()
    if not repo and issue_ref:
        url_match = _GITHUB_ISSUE_URL_RE.search(issue_ref)
        if url_match:
            repo = url_match.group(1)

    res = dry_run_github(repo=repo, issue_ref=issue_ref)
    if not res.get("ok"):
        print(f"GitHub dry-run FAILED ({res.get('stage', 'error')}): {res.get('error', 'unknown error')}", file=sys.stderr)
        return 1

    print("GitHub Dry-Run OK")
    kind = res.get("kind")
    if kind == "issue":
        labels = ", ".join(res.get("labels", [])) or "none"
        print(f"- get: issue #{res.get('number')}: {res.get('title')}")
        print(f"- url: {res.get('url')}")
        print(f"- labels: {labels}")
    elif kind == "repo":
        print(f"- get: repo {res.get('full_name')} (default_branch={res.get('default_branch')}, private={res.get('private')}, push_access={res.get('push_access')})")
        print(f"- url: {res.get('url')}")
    else:
        print(f"- get: authenticated user @{res.get('login')}")
        print(f"- url: {res.get('url')}")
    return 0


def _run_dry_run_atlassian(args: argparse.Namespace) -> int:
    config = load_config()
    raw_issue = (args.issue or "").strip()
    issue_key = _extract_jira_key(raw_issue) if raw_issue else ""
    if raw_issue and not issue_key:
        print(
            "Atlassian dry-run FAILED (args): could not extract Jira key from --issue "
            "(pass a key like PROJ-42 or a URL with /browse/<KEY> or selectedIssue=<KEY>).",
            file=sys.stderr,
        )
        return 1

    site_url = (args.site or "").strip() or (_extract_jira_site_url(raw_issue) if raw_issue else "")
    res = asyncio.run(dry_run_atlassian(config, issue_key=issue_key, site_url=site_url))
    if not res.get("ok"):
        details = f"url={res['url']}, auth={res['auth_scheme']}" if res.get("url") else ""
        prefix = f" ({res.get('stage', 'error')}{', ' + details if details else ''})"
        print(f"Atlassian dry-run FAILED{prefix}: {res.get('error', 'unknown error')}", file=sys.stderr)
        return 1

    print("Atlassian Dry-Run OK")
    print(f"- url: {res.get('url')}")
    print(f"- auth: {res.get('auth_scheme')}")
    print(f"- mcp_tools: {res.get('tool_count')}")
    print(f"- get_tool: {res.get('tool')}")
    print(f"- response: {res.get('response_preview')}")
    return 0


_DRY_RUN_HANDLERS = {
    "github": _run_dry_run_github,
    "atlassian": _run_dry_run_atlassian,
}


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "check":
        return _run_check()

    if args.command == "warmup":
        return _run_warmup()

    if args.command == "dry-run":
        return _DRY_RUN_HANDLERS[args.provider](args)

    if args.command == "run":
        gh_issue = (args.issue or "").strip()
        jira_issue = (args.jira_issue or "").strip()
        if not gh_issue and not jira_issue:
            parser.error("run requires --issue (GitHub) or --jira-issue (Jira)")

        repo, ticket_id, jira_key = _resolve_repo_and_ticket_id(args)
        if jira_issue:
            if not ticket_id:
                parser.error(
                    "Could not extract a Jira key from --jira-issue; "
                    "pass a key (e.g. PROJ-42), a Jira URL containing /browse/<KEY> or selectedIssue=<KEY>, or --ticket-id."
                )
            cfg = load_config()
            if cfg.jira_mcp_mode() == "none":
                parser.error(
                    "--jira-issue requires Atlassian v2 remote MCP configuration "
                    "(set ATLASSIAN_MCP_URL=https://mcp.atlassian.com/v2/mcp plus ATLASSIAN_MCP_TOKEN or JIRA_USERNAME + JIRA_API_TOKEN in .env)"
                )
            if not repo:
                parser.error("--jira-issue requires --repo owner/repo or GITHUB_REPO in .env")
            jira_site = _extract_jira_site_url(jira_issue) or (cfg.jira_url or "")
            prompt = _build_run_prompt(
                repo,
                jira_issue,
                ticket_id,
                ticket_source="jira",
                jira_key=jira_key or ticket_id.upper(),
                jira_site=jira_site,
            )
        else:
            if not repo:
                parser.error("run requires --repo owner/repo, a full GitHub issue URL, or GITHUB_REPO in .env")
            prompt = _build_run_prompt(repo, gh_issue, ticket_id, ticket_source="github")

        if args.verbose:
            logging.basicConfig(
                level=logging.INFO,
                stream=sys.stderr,
                format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
            )
        output = asyncio.run(_execute_run(prompt))
        if output:
            print(output)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
