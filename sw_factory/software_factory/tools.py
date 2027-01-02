"""Workspace, stack, git diff, GitHub CLI, and Jira MCP tools for Software Factory."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from google.adk.tools.mcp_tool import (
    McpToolset,
    StreamableHTTPConnectionParams,
)
from google.adk.tools.tool_context import ToolContext

from .config import FactoryConfig, default_ticket_id, load_config, sanitize_slug, timestamp_ms

_TRAILING_MS_TS_RE = re.compile(r"-\d{17}$")
_JIRA_KEY_RE = re.compile(r"^([A-Z][A-Z0-9_]+)-(\d+)$")
_NON_JIRA_PREFIXES = {"ISSUE", "GH", "TICKET", "TASK", "PR"}
_ISSUE_NUM_SLUG_RE = re.compile(r"^issue-(\d+)$", re.IGNORECASE)

_IGNORE_DIRS = {
    ".git",
    ".venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".factory_workspaces",
    ".adk",
}
_DIFF_CHAR_LIMIT = 16000
_UNTRACKED_FILE_CHAR_LIMIT = 2000
_UNTRACKED_FILE_MAX_COUNT = 5


def _run_cmd(
    args: list[str],
    cwd: Path | str | None = None,
    timeout: int = 120,
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            args,
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        return subprocess.CompletedProcess(
            args=args,
            returncode=127,
            stdout="",
            stderr=str(exc),
        )
    except subprocess.TimeoutExpired as exc:
        return subprocess.CompletedProcess(
            args=args,
            returncode=124,
            stdout=exc.stdout if isinstance(exc.stdout, str) else "",
            stderr=f"Command timed out after {timeout}s",
        )
    except OSError as exc:
        return subprocess.CompletedProcess(
            args=args,
            returncode=1,
            stdout="",
            stderr=str(exc),
        )


def _is_remote_url(target: str) -> bool:
    return target.startswith(("https://", "http://", "git@", "ssh://", "file://"))


def _is_github_shorthand(target: str) -> bool:
    if "/" not in target or target.startswith((".", "/", "~")):
        return False
    parts = target.split("/")
    if len(parts) != 2 or not all(part.strip() for part in parts):
        return False
    return not Path(target).exists()


def _remote_repo_slug(target: str) -> str:
    cleaned = target.strip().rstrip("/")
    if cleaned.endswith(".git"):
        cleaned = cleaned[:-4]
    if ":" in cleaned and not cleaned.startswith(("http://", "https://", "ssh://")):
        cleaned = cleaned.split(":", 1)[1]
    parts = [part for part in cleaned.split("/") if part]
    if len(parts) >= 2:
        return sanitize_slug(f"{parts[-2]}-{parts[-1]}")
    return sanitize_slug(parts[-1] if parts else cleaned)


def _resolve_git_ref(repo_dir: Path, ref: str) -> bool:
    res = _run_cmd(["git", "-C", str(repo_dir), "rev-parse", "--verify", "--quiet", ref])
    return res.returncode == 0


def _resolve_remote_base_ref(repo_dir: Path) -> str:
    sym = _run_cmd(["git", "-C", str(repo_dir), "symbolic-ref", "refs/remotes/origin/HEAD"])
    if sym.returncode == 0 and sym.stdout.strip():
        ref = sym.stdout.strip()
        if ref.startswith("refs/remotes/"):
            return ref[len("refs/remotes/") :]
        return ref
    for candidate in ("origin/main", "origin/master", "main", "master"):
        if _resolve_git_ref(repo_dir, candidate):
            return candidate
    head = _run_cmd(["git", "-C", str(repo_dir), "rev-parse", "HEAD"])
    return head.stdout.strip() if head.returncode == 0 else "HEAD"


def detect_stack(workspace_path: str | Path) -> dict[str, str]:
    """Detect language stack and default test command for a workspace."""
    root = Path(workspace_path)
    if not root.exists():
        return {"stack": "unknown", "test_command": "", "manifest": ""}

    if (root / "pyproject.toml").is_file():
        return {"stack": "python", "test_command": "uv run pytest", "manifest": "pyproject.toml"}
    if (root / "requirements.txt").is_file():
        return {"stack": "python", "test_command": "uv run pytest", "manifest": "requirements.txt"}
    if (root / "package.json").is_file():
        return {"stack": "nodejs", "test_command": "npm test", "manifest": "package.json"}

    for entry in sorted(root.iterdir()):
        if entry.name in _IGNORE_DIRS or entry.name.startswith("."):
            continue
        if entry.is_file() and entry.suffix == ".py":
            return {"stack": "python", "test_command": "uv run pytest", "manifest": entry.name}
        if entry.is_dir():
            for child in sorted(entry.iterdir()):
                if child.is_file() and child.suffix == ".py":
                    return {
                        "stack": "python",
                        "test_command": "uv run pytest",
                        "manifest": str(child.relative_to(root)),
                    }

    return {"stack": "unknown", "test_command": "", "manifest": ""}


def summarize_repo(workspace_path: str | Path) -> str:
    """Build a concise structural summary of a repository directory."""
    root = Path(workspace_path)
    if not root.exists():
        return f"Workspace does not exist: {root}"

    stack_info = detect_stack(root)
    entries: list[str] = []
    for item in sorted(root.iterdir()):
        if item.name in _IGNORE_DIRS or (item.name.startswith(".") and item.name != ".env.example"):
            continue
        if item.is_dir():
            children = [
                c.name
                for c in sorted(item.iterdir())
                if c.name not in _IGNORE_DIRS and not c.name.startswith(".")
            ][:8]
            suffix = f" ({', '.join(children)})" if children else ""
            entries.append(f"- {item.name}/{suffix}")
        else:
            entries.append(f"- {item.name}")
        if len(entries) >= 30:
            break

    lines = [
        f"Path: {root}",
        f"Stack: {stack_info['stack']} (manifest: {stack_info['manifest'] or 'none'}, test: {stack_info['test_command'] or 'none'})",
        "Top-level layout:",
        *(entries or ["- (empty)"]),
    ]
    return "\n".join(lines)


def get_git_diff(workspace_path: str | Path, base_ref: str = "") -> str:
    """Return status, committed diff against base_ref, working-tree diff, and untracked files."""
    root = Path(workspace_path)
    if not root.exists():
        return f"Workspace does not exist: {root}"

    sections: list[str] = []

    status = _run_cmd(["git", "-C", str(root), "status", "--short"])
    if status.returncode == 0 and status.stdout.strip():
        sections.append(f"## Git Status\n{status.stdout.strip()}")

    has_head = _resolve_git_ref(root, "HEAD")

    clean_base = base_ref.strip()
    if clean_base and has_head and _resolve_git_ref(root, clean_base):
        head_sha = _run_cmd(["git", "-C", str(root), "rev-parse", "HEAD"]).stdout.strip()
        base_sha = _run_cmd(["git", "-C", str(root), "rev-parse", clean_base]).stdout.strip()
        if head_sha and base_sha and head_sha != base_sha:
            committed = _run_cmd(["git", "-C", str(root), "diff", f"{clean_base}..HEAD"])
            if committed.returncode == 0 and committed.stdout.strip():
                sections.append(f"## Committed Diff ({clean_base}..HEAD)\n{committed.stdout.strip()}")

    if has_head:
        working = _run_cmd(["git", "-C", str(root), "diff", "HEAD"])
        if working.returncode == 0 and working.stdout.strip():
            sections.append(f"## Working Tree Diff (HEAD)\n{working.stdout.strip()}")
    else:
        staged = _run_cmd(["git", "-C", str(root), "diff", "--cached"])
        unstaged = _run_cmd(["git", "-C", str(root), "diff"])
        combined = "\n".join(part.strip() for part in (staged.stdout, unstaged.stdout) if part.strip())
        if combined:
            sections.append(f"## Working Tree Diff\n{combined}")

    untracked = _run_cmd(["git", "-C", str(root), "ls-files", "--others", "--exclude-standard"])
    if untracked.returncode == 0 and untracked.stdout.strip():
        files = [line.strip() for line in untracked.stdout.splitlines() if line.strip()]
        previews: list[str] = ["## Untracked Files"]
        for rel_path in files[:_UNTRACKED_FILE_MAX_COUNT]:
            file_path = root / rel_path
            if not file_path.is_file():
                previews.append(f"- {rel_path}")
                continue
            try:
                raw_bytes = file_path.read_bytes()
            except OSError:
                previews.append(f"- {rel_path} (unreadable)")
                continue
            if b"\x00" in raw_bytes:
                previews.append(f"- {rel_path} (binary, {len(raw_bytes)} bytes)")
                continue
            snippet = raw_bytes.decode("utf-8", errors="replace")[:_UNTRACKED_FILE_CHAR_LIMIT]
            previews.append(f"### {rel_path}\n```\n{snippet.rstrip()}\n```")
        if len(files) > _UNTRACKED_FILE_MAX_COUNT:
            previews.append(f"... and {len(files) - _UNTRACKED_FILE_MAX_COUNT} more untracked files.")
        sections.append("\n".join(previews))

    if not sections:
        return "No git changes detected."

    output = "\n\n".join(sections)
    if len(output) > _DIFF_CHAR_LIMIT:
        return output[:_DIFF_CHAR_LIMIT] + "\n\n... (diff output truncated)"
    return output


def _prepare_remote_repo(
    target: str,
    branch: str,
    workspaces_dir: Path,
) -> tuple[Path, str, str] | dict[str, Any]:
    repo_slug = _remote_repo_slug(target)
    repo_dir = (workspaces_dir / "repos" / repo_slug).resolve()
    repo_kind = "github" if (_is_github_shorthand(target) or "github.com" in target.lower()) else "remote"

    if (repo_dir / ".git").exists():
        fetch = _run_cmd(["git", "-C", str(repo_dir), "fetch", "origin", "--prune"])
        if fetch.returncode != 0:
            return {"ok": False, "error": f"git fetch failed: {fetch.stderr.strip()}"}
        reset = _run_cmd(["git", "-C", str(repo_dir), "reset", "--hard", "HEAD"])
        if reset.returncode != 0:
            return {"ok": False, "error": f"git reset failed: {reset.stderr.strip()}"}
        clean = _run_cmd(["git", "-C", str(repo_dir), "clean", "-fd", "-e", "node_modules", "-e", ".venv"])
        if clean.returncode != 0:
            return {"ok": False, "error": f"git clean failed: {clean.stderr.strip()}"}
    else:
        if repo_dir.exists():
            return {"ok": False, "error": f"Target clone directory exists and is not a git repo: {repo_dir}"}
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        cloned = False
        if _is_github_shorthand(target) and shutil.which("gh"):
            gh_clone = _run_cmd(["gh", "repo", "clone", target, str(repo_dir)])
            cloned = gh_clone.returncode == 0
        if not cloned:
            clone_url = target if _is_remote_url(target) else f"https://github.com/{target}.git"
            git_clone = _run_cmd(["git", "clone", clone_url, str(repo_dir)])
            if git_clone.returncode != 0:
                return {"ok": False, "error": f"git clone failed: {git_clone.stderr.strip()}"}

    # Drop any upstream remote (e.g. added by `gh repo clone` on forks) so git/gh only target the requested repo.
    _run_cmd(["git", "-C", str(repo_dir), "remote", "remove", "upstream"])

    base_ref = _resolve_remote_base_ref(repo_dir)
    checkout = _run_cmd(["git", "-C", str(repo_dir), "checkout", "-B", branch, base_ref])
    if checkout.returncode != 0:
        return {"ok": False, "error": f"git checkout failed: {checkout.stderr.strip()}"}
    return repo_dir, base_ref, repo_kind


def _looks_like_jira_key(raw: str) -> bool:
    match = _JIRA_KEY_RE.match(raw.strip())
    return bool(match and match.group(1) not in _NON_JIRA_PREFIXES)


def _github_repo_from_target(target: str) -> str:
    cleaned = target.strip().rstrip("/")
    if cleaned.endswith(".git"):
        cleaned = cleaned[:-4]
    if _is_github_shorthand(cleaned):
        return cleaned
    match = re.search(r"github\.com[:/]([^/]+/[^/]+)$", cleaned)
    return match.group(1) if match else ""


def prepare_workspace(
    repo: str = "",
    ticket_id: str = "",
    ticket_source: str = "",
    ticket_summary: str = "",
    jira_site_url: str = "",
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Clone or refresh a GitHub repository into .factory_workspaces/repos/ on a fresh branch."""
    config = load_config()
    clean_target = repo.strip() or (config.github_repo or "")
    if not clean_target:
        return {
            "ok": False,
            "error": "A GitHub repository (owner/repo or git URL) is required. Pass repo=... or set GITHUB_REPO in .env.",
        }
    if not (_is_remote_url(clean_target) or _is_github_shorthand(clean_target)):
        return {
            "ok": False,
            "error": (
                f"Unsupported repository target {clean_target!r}. "
                "Pass a GitHub repository (owner/repo) or remote git URL."
            ),
        }

    resolved_ticket_id = ticket_id.strip() or default_ticket_id()
    slug = sanitize_slug(resolved_ticket_id)
    branch = f"factory/{slug}" if _TRAILING_MS_TS_RE.search(slug) else f"factory/{slug}-{timestamp_ms()}"
    config.workspaces_dir.mkdir(parents=True, exist_ok=True)

    remote_res = _prepare_remote_repo(clean_target, branch, config.workspaces_dir)
    if isinstance(remote_res, dict):
        return remote_res
    workspace_path, base_ref, repo_kind = remote_res

    stack_info = detect_stack(workspace_path)
    repo_summary = summarize_repo(workspace_path)

    pending_gh = False
    if tool_context is not None:
        pending_gh = bool(tool_context.state.get("_github_issue_pending", False))
        tool_context.state["_github_issue_pending"] = False
    explicit_source = ticket_source.strip().lower()
    if explicit_source == "jira":
        resolved_source = "jira"
    elif explicit_source == "github" or pending_gh:
        resolved_source = "github"
    elif _looks_like_jira_key(resolved_ticket_id):
        resolved_source = "jira"
    else:
        resolved_source = ""

    if tool_context is not None:
        tool_context.state["workspace_path"] = str(workspace_path)
        tool_context.state["branch"] = branch
        tool_context.state["base_ref"] = base_ref
        tool_context.state["stack"] = stack_info["stack"]
        tool_context.state["test_command"] = stack_info["test_command"]
        tool_context.state["repo_summary"] = repo_summary
        tool_context.state["ticket_id"] = resolved_ticket_id
        tool_context.state["ticket_source"] = resolved_source
        tool_context.state["repo_kind"] = repo_kind
        tool_context.state["target_repo"] = _github_repo_from_target(clean_target)
        if resolved_source == "jira":
            tool_context.state["jira_issue_key"] = resolved_ticket_id.upper()
            tool_context.state["jira_site_url"] = jira_site_url.strip() or (config.jira_url or "")
            tool_context.state["github_issue_ref"] = ""
            tool_context.state["github_issue_repo"] = ""
            tool_context.state["ticket_summary"] = ticket_summary.strip()
        elif resolved_source == "github":
            tool_context.state["jira_issue_key"] = ""
            tool_context.state["jira_site_url"] = ""
            if ticket_summary.strip():
                tool_context.state["ticket_summary"] = ticket_summary.strip()
            if not pending_gh:
                issue_match = _ISSUE_NUM_SLUG_RE.match(resolved_ticket_id)
                tool_context.state["github_issue_ref"] = issue_match.group(1) if issue_match else ""
                tool_context.state["github_issue_repo"] = _github_repo_from_target(clean_target)
        else:
            tool_context.state["jira_issue_key"] = ""
            tool_context.state["jira_site_url"] = ""
            tool_context.state["github_issue_ref"] = ""
            tool_context.state["github_issue_repo"] = ""
            if ticket_summary.strip():
                tool_context.state["ticket_summary"] = ticket_summary.strip()
        # Reset per-run pipeline state so multi-turn sessions start clean.
        tool_context.state["tech_spec"] = ""
        tool_context.state["swe_summary"] = ""
        tool_context.state["qa_verdict"] = ""
        tool_context.state["qa_feedback"] = ""
        tool_context.state["loop_iteration"] = 0
        tool_context.state["swe_error"] = ""
        tool_context.state["ticket_update_result"] = {}

    return {
        "ok": True,
        "workspace_path": str(workspace_path),
        "branch": branch,
        "base_ref": base_ref,
        "stack": stack_info["stack"],
        "test_command": stack_info["test_command"],
        "manifest": stack_info["manifest"],
        "repo_summary": repo_summary,
        "ticket_id": resolved_ticket_id,
        "ticket_source": resolved_source,
        "repo_kind": repo_kind,
    }


def fetch_github_issue(
    issue_ref: str,
    repo: str = "",
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Fetch a GitHub issue via gh CLI, returning a graceful local fallback on error."""
    effective_repo = repo.strip() or (load_config().github_repo or "")
    cmd = ["gh", "issue", "view", str(issue_ref), "--json", "number,title,body,url,labels"]
    if effective_repo and not str(issue_ref).startswith(("http://", "https://")):
        cmd.extend(["-R", effective_repo])

    res = _run_cmd(cmd, timeout=30)
    if res.returncode != 0:
        err = res.stderr.strip() or f"gh exited with status {res.returncode}"
        if tool_context is not None:
            tool_context.state.setdefault("ticket_summary", "")
        return {"ok": False, "fallback": "local", "error": err}

    try:
        data = json.loads(res.stdout)
    except json.JSONDecodeError as exc:
        if tool_context is not None:
            tool_context.state.setdefault("ticket_summary", "")
        return {"ok": False, "fallback": "local", "error": f"Invalid gh JSON output: {exc}"}

    labels = [
        lbl.get("name", "") if isinstance(lbl, dict) else str(lbl)
        for lbl in data.get("labels", [])
    ]
    labels_text = ", ".join(lbl for lbl in labels if lbl) or "none"
    summary = (
        f"GitHub Issue #{data.get('number', issue_ref)}: {data.get('title', '').strip()}\n"
        f"URL: {data.get('url', '')}\n"
        f"Labels: {labels_text}\n\n"
        f"{(data.get('body') or '').strip()}"
    ).strip()

    if tool_context is not None:
        issue_url = str(data.get("url") or "").strip()
        issue_num = data.get("number")
        resolved_ref = issue_url or (str(issue_num) if issue_num is not None else str(issue_ref).strip())
        tool_context.state["ticket_summary"] = summary
        tool_context.state["ticket_source"] = "github"
        tool_context.state["github_issue_ref"] = resolved_ref
        tool_context.state["github_issue_repo"] = effective_repo
        tool_context.state["jira_issue_key"] = ""
        tool_context.state["_github_issue_pending"] = True

    return {
        "ok": True,
        "number": data.get("number"),
        "title": data.get("title", ""),
        "body": data.get("body", ""),
        "url": data.get("url", ""),
        "labels": labels,
        "ticket_summary": summary,
    }


def _commit_pending_changes(ws_path: Path, commit_message: str) -> str | None:
    status = _run_cmd(["git", "-C", str(ws_path), "status", "--porcelain"])
    if status.returncode != 0:
        return f"git status failed: {status.stderr.strip()}"
    if not status.stdout.strip():
        return None

    add_res = _run_cmd(["git", "-C", str(ws_path), "add", "-A"])
    if add_res.returncode != 0:
        return f"git add failed: {add_res.stderr.strip()}"

    user_name = _run_cmd(["git", "-C", str(ws_path), "config", "user.name"])
    user_email = _run_cmd(["git", "-C", str(ws_path), "config", "user.email"])
    commit_cmd = ["git", "-C", str(ws_path)]
    if user_name.returncode != 0 or not user_name.stdout.strip():
        commit_cmd.extend(["-c", "user.name=Software Factory"])
    if user_email.returncode != 0 or not user_email.stdout.strip():
        commit_cmd.extend(["-c", "user.email=factory@example.com"])
    commit_cmd.extend(["commit", "-m", commit_message])

    commit_res = _run_cmd(commit_cmd)
    if commit_res.returncode != 0:
        return f"git commit failed: {commit_res.stderr.strip()}"
    return None


def _resolve_compare_ref(
    ws_path: Path,
    base: str,
    tool_context: ToolContext | None,
) -> str:
    if base.strip():
        candidate = base.strip()
        if _resolve_git_ref(ws_path, candidate):
            return candidate
        if _resolve_git_ref(ws_path, f"origin/{candidate}"):
            return f"origin/{candidate}"
        return ""

    if tool_context is not None:
        state_base = str(tool_context.state.get("base_ref", "")).strip()
        if state_base and _resolve_git_ref(ws_path, state_base):
            return state_base

    return _resolve_remote_base_ref(ws_path)


def create_draft_pr(
    title: str,
    body: str,
    workspace_path: str = "",
    base: str = "",
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Commit pending changes, push branch, and open a Draft PR if QA passed."""
    if tool_context is not None and tool_context.state.get("qa_verdict") != "PASS":
        return {"ok": False, "error": "QA verdict is not PASS"}

    resolved_ws = workspace_path.strip() or (
        str(tool_context.state.get("workspace_path", "")).strip() if tool_context is not None else ""
    )
    if not resolved_ws:
        return {"ok": False, "error": "workspace_path is required"}
    ws_path = Path(resolved_ws).resolve()
    if not ws_path.is_dir():
        return {"ok": False, "error": f"workspace_path does not exist: {ws_path}"}

    remote_res = _run_cmd(["git", "-C", str(ws_path), "remote", "get-url", "origin"])
    if remote_res.returncode != 0:
        return {"ok": True, "skipped": True, "reason": "no git remote configured"}

    branch_res = _run_cmd(["git", "-C", str(ws_path), "rev-parse", "--abbrev-ref", "HEAD"])
    branch = branch_res.stdout.strip() if branch_res.returncode == 0 else ""
    if not branch or branch == "HEAD":
        return {"ok": False, "error": "Cannot create PR from detached HEAD"}

    commit_err = _commit_pending_changes(ws_path, title.strip() or "chore: apply factory changes")
    if commit_err:
        return {"ok": False, "error": commit_err}

    compare_ref = _resolve_compare_ref(ws_path, base, tool_context)
    if compare_ref:
        count_res = _run_cmd(["git", "-C", str(ws_path), "rev-list", "--count", f"{compare_ref}..HEAD"])
        if count_res.returncode == 0 and count_res.stdout.strip().isdigit():
            if int(count_res.stdout.strip()) == 0:
                return {"ok": False, "error": "no commits ahead of base"}

    push_res = _run_cmd(["git", "-C", str(ws_path), "push", "-u", "origin", branch])
    if push_res.returncode != 0:
        return {"ok": False, "error": f"git push failed: {push_res.stderr.strip()}"}

    pr_cmd = ["gh", "pr", "create", "--draft", "--title", title, "--body", body]
    state_target_repo = str(tool_context.state.get("target_repo", "")).strip() if tool_context is not None else ""
    pr_repo = state_target_repo or _github_repo_from_target(remote_res.stdout)
    if pr_repo:
        pr_cmd.extend(["-R", pr_repo, "--head", branch])
    if base.strip():
        pr_cmd.extend(["--base", base.strip()])

    pr_res = _run_cmd(pr_cmd, cwd=ws_path, timeout=60)
    if pr_res.returncode != 0:
        err = pr_res.stderr.strip() or f"gh pr create exited with status {pr_res.returncode}"
        return {"ok": False, "error": err}

    lines = [line.strip() for line in pr_res.stdout.splitlines() if line.strip()]
    pr_url = lines[-1] if lines else ""
    return {"ok": True, "url": pr_url, "branch": branch, "draft": True}


def comment_on_github_issue(
    issue_ref: str,
    pr_url: str,
    repo: str = "",
) -> dict[str, Any]:
    """Post the opened Draft PR link as a comment on a GitHub issue via gh CLI."""
    clean_ref = str(issue_ref).strip()
    clean_pr = pr_url.strip()
    if not clean_ref or not clean_pr:
        return {"ok": False, "source": "github", "error": "issue_ref and pr_url are required"}

    cmd = ["gh", "issue", "comment", clean_ref, "--body", f"Draft PR opened: {clean_pr}"]
    effective_repo = repo.strip() or (load_config().github_repo or "")
    if effective_repo and not clean_ref.startswith(("http://", "https://")):
        cmd.extend(["-R", effective_repo])

    res = _run_cmd(cmd, timeout=30)
    if res.returncode != 0:
        err = res.stderr.strip() or f"gh issue comment exited with status {res.returncode}"
        return {"ok": False, "source": "github", "issue_ref": clean_ref, "error": err}

    return {"ok": True, "source": "github", "issue_ref": clean_ref, "pr_url": clean_pr}


def build_atlassian_mcp_toolset(config: FactoryConfig) -> McpToolset | None:
    """Construct an ADK Streamable HTTP McpToolset for Atlassian v2 remote MCP when configured."""
    if config.jira_mcp_mode() != "http" or not config.atlassian_mcp_url:
        return None
    headers = config.atlassian_auth_headers()
    return McpToolset(
        connection_params=StreamableHTTPConnectionParams(
            url=config.atlassian_mcp_url,
            headers=headers or None,
            timeout=20.0,
        )
    )


def dry_run_github(
    *,
    repo: str = "",
    issue_ref: str = "",
) -> dict[str, Any]:
    """Verify gh CLI authentication and perform one read-only GitHub GET call."""
    if not shutil.which("gh"):
        return {"ok": False, "stage": "binary", "error": "gh CLI is not installed or not on PATH"}

    auth_res = _run_cmd(["gh", "auth", "status"], timeout=20)
    if auth_res.returncode != 0:
        err = (auth_res.stderr or auth_res.stdout).strip() or f"gh auth status exited with {auth_res.returncode}"
        return {"ok": False, "stage": "auth", "error": err}
    auth_summary = (auth_res.stdout or auth_res.stderr).strip()

    clean_issue = issue_ref.strip()
    clean_repo = _github_repo_from_target(repo) or repo.strip() or (load_config().github_repo or "")

    if clean_issue:
        issue_res = fetch_github_issue(clean_issue, repo=clean_repo)
        if not issue_res.get("ok"):
            return {
                "ok": False,
                "stage": "get",
                "auth_summary": auth_summary,
                "error": issue_res.get("error", "Failed to fetch GitHub issue"),
            }
        return {
            "ok": True,
            "kind": "issue",
            "auth_summary": auth_summary,
            "number": issue_res.get("number"),
            "title": issue_res.get("title", ""),
            "url": issue_res.get("url", ""),
            "labels": issue_res.get("labels", []),
        }

    if clean_repo:
        api_res = _run_cmd(["gh", "api", f"repos/{clean_repo}"], timeout=20)
        if api_res.returncode != 0:
            err = api_res.stderr.strip() or f"gh api repos/{clean_repo} exited with {api_res.returncode}"
            return {"ok": False, "stage": "get", "auth_summary": auth_summary, "error": err}
        try:
            data = json.loads(api_res.stdout)
        except json.JSONDecodeError as exc:
            return {"ok": False, "stage": "get", "auth_summary": auth_summary, "error": f"Invalid JSON: {exc}"}
        return {
            "ok": True,
            "kind": "repo",
            "auth_summary": auth_summary,
            "full_name": data.get("full_name", clean_repo),
            "default_branch": data.get("default_branch", ""),
            "private": bool(data.get("private", False)),
            "push_access": bool((data.get("permissions") or {}).get("push", False)),
            "url": data.get("html_url", ""),
        }

    user_res = _run_cmd(["gh", "api", "user"], timeout=20)
    if user_res.returncode != 0:
        err = user_res.stderr.strip() or f"gh api user exited with {user_res.returncode}"
        return {"ok": False, "stage": "get", "auth_summary": auth_summary, "error": err}
    try:
        user_data = json.loads(user_res.stdout)
    except json.JSONDecodeError as exc:
        return {"ok": False, "stage": "get", "auth_summary": auth_summary, "error": f"Invalid JSON: {exc}"}
    return {
        "ok": True,
        "kind": "user",
        "auth_summary": auth_summary,
        "login": user_data.get("login", ""),
        "url": user_data.get("html_url", ""),
    }


def _extract_mcp_result_text(result: Any) -> tuple[bool, str]:
    """Inspect an ADK McpToolset call response for error flags and readable text."""
    is_error = False
    texts: list[str] = []
    if isinstance(result, dict):
        is_error = bool(result.get("isError", False))
        for item in result.get("content", []) or []:
            if isinstance(item, dict) and item.get("text"):
                texts.append(str(item["text"]))
        if not texts:
            texts.append(json.dumps(result))
    else:
        is_error = bool(getattr(result, "isError", False))
        for item in getattr(result, "content", []) or []:
            text = getattr(item, "text", None)
            if text:
                texts.append(str(text))
        if not texts:
            texts.append(str(result))

    combined = "\n".join(texts).strip()
    if not is_error and combined.startswith("{"):
        try:
            parsed = json.loads(combined)
            if isinstance(parsed, dict) and parsed.get("error") is True:
                is_error = True
        except json.JSONDecodeError:
            pass
    return is_error, combined


async def dry_run_atlassian(
    config: FactoryConfig,
    *,
    issue_key: str = "",
    site_url: str = "",
    toolset_factory: Any = None,
) -> dict[str, Any]:
    """Verify Atlassian v2 remote MCP auth and perform one read-only GET tool call."""
    if config.jira_mcp_mode() != "http" or not config.atlassian_mcp_url:
        return {
            "ok": False,
            "stage": "config",
            "error": (
                "Atlassian v2 remote MCP is not configured. Set ATLASSIAN_MCP_URL "
                "(e.g. https://mcp.atlassian.com/v2/mcp) plus ATLASSIAN_MCP_TOKEN "
                "or JIRA_USERNAME + JIRA_API_TOKEN in .env."
            ),
        }

    auth_scheme = "Bearer" if config.atlassian_mcp_token else "Basic"
    toolset = toolset_factory(config) if toolset_factory is not None else build_atlassian_mcp_toolset(config)
    if toolset is None:
        return {"ok": False, "stage": "config", "error": "Failed to construct Atlassian McpToolset."}

    try:
        tools_list = await toolset.get_tools()
        tools_by_name = {tool.name: tool for tool in tools_list}
        tool_names = sorted(tools_by_name)
        if not tool_names:
            return {
                "ok": False,
                "stage": "handshake",
                "url": config.atlassian_mcp_url,
                "auth_scheme": auth_scheme,
                "error": "Connected to MCP server but 0 tools were returned.",
            }

        resolved_site = site_url.strip() or (config.jira_url or "")
        clean_key = issue_key.strip().upper()

        if clean_key:
            if "getJiraIssue" not in tools_by_name:
                return {
                    "ok": False,
                    "stage": "get",
                    "url": config.atlassian_mcp_url,
                    "auth_scheme": auth_scheme,
                    "tool_count": len(tool_names),
                    "error": (
                        f"getJiraIssue tool not exposed (available: {', '.join(tool_names[:8])}). "
                        "Check ATLASSIAN_MCP_URL (omit ?tools=all)."
                    ),
                }
            if not resolved_site:
                return {
                    "ok": False,
                    "stage": "config",
                    "url": config.atlassian_mcp_url,
                    "auth_scheme": auth_scheme,
                    "tool_count": len(tool_names),
                    "error": "Jira site URL (cloudId) is required for getJiraIssue; pass a full Jira URL, --site, or set JIRA_URL in .env.",
                }
            tool_name = "getJiraIssue"
            call_args: dict[str, Any] = {"cloudId": resolved_site, "issueIdOrKey": clean_key}
        elif resolved_site and "searchJiraIssuesUsingJql" in tools_by_name:
            tool_name = "searchJiraIssuesUsingJql"
            call_args = {"cloudId": resolved_site, "jql": "ORDER BY updated DESC", "maxResults": 1}
        elif "getAccessibleAtlassianResources" in tools_by_name:
            tool_name = "getAccessibleAtlassianResources"
            call_args = {}
        elif "atlassianUserInfo" in tools_by_name:
            tool_name = "atlassianUserInfo"
            call_args = {}
        else:
            return {
                "ok": False,
                "stage": "get",
                "url": config.atlassian_mcp_url,
                "auth_scheme": auth_scheme,
                "tool_count": len(tool_names),
                "error": (
                    f"No supported Jira GET tool exposed (available: {', '.join(tool_names[:8])}). "
                    "Check ATLASSIAN_MCP_URL (omit ?tools=all)."
                ),
            }

        raw_result = await tools_by_name[tool_name].run_async(args=call_args, tool_context=None)
        is_error, response_text = _extract_mcp_result_text(raw_result)
        preview = response_text[:500] + ("..." if len(response_text) > 500 else "")
        if is_error:
            return {
                "ok": False,
                "stage": "get",
                "url": config.atlassian_mcp_url,
                "auth_scheme": auth_scheme,
                "tool_count": len(tool_names),
                "tool": tool_name,
                "error": preview or f"{tool_name} returned an error",
            }

        return {
            "ok": True,
            "url": config.atlassian_mcp_url,
            "auth_scheme": auth_scheme,
            "tool_count": len(tool_names),
            "tool": tool_name,
            "response_preview": preview,
        }
    except Exception as exc:
        return {
            "ok": False,
            "stage": "connect",
            "url": config.atlassian_mcp_url,
            "auth_scheme": auth_scheme,
            "error": str(exc),
        }
    finally:
        close_fn = getattr(toolset, "close", None)
        if callable(close_fn):
            await close_fn()
