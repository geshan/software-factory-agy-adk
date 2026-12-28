"""Workspace, stack, git diff, GitHub CLI, and Jira MCP tools for Software Factory."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from google.adk.tools.mcp_tool import (
    McpToolset,
    StdioConnectionParams,
    StreamableHTTPConnectionParams,
)
from google.adk.tools.tool_context import ToolContext
from mcp import StdioServerParameters

from .config import FactoryConfig, load_config, sanitize_slug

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
DEFAULT_SAMPLE_TARGET = "sample_apps/items"
_SAMPLE_TARGET_ALIASES = {"sample_apps/items", "items"}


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


def get_git_diff(workspace_path: str | Path, base_ref: str = "", scope_subdir: str = "") -> str:
    """Return status, committed diff against base_ref, working-tree diff, and untracked files."""
    root = Path(workspace_path)
    if not root.exists():
        return f"Workspace does not exist: {root}"

    pathspec = ["--", scope_subdir.strip()] if scope_subdir.strip() else []
    sections: list[str] = []

    status = _run_cmd(["git", "-C", str(root), "status", "--short", *pathspec])
    if status.returncode == 0 and status.stdout.strip():
        sections.append(f"## Git Status\n{status.stdout.strip()}")

    has_head = _resolve_git_ref(root, "HEAD")

    clean_base = base_ref.strip()
    if clean_base and has_head and _resolve_git_ref(root, clean_base):
        head_sha = _run_cmd(["git", "-C", str(root), "rev-parse", "HEAD"]).stdout.strip()
        base_sha = _run_cmd(["git", "-C", str(root), "rev-parse", clean_base]).stdout.strip()
        if head_sha and base_sha and head_sha != base_sha:
            committed = _run_cmd(["git", "-C", str(root), "diff", f"{clean_base}..HEAD", *pathspec])
            if committed.returncode == 0 and committed.stdout.strip():
                sections.append(f"## Committed Diff ({clean_base}..HEAD)\n{committed.stdout.strip()}")

    if has_head:
        working = _run_cmd(["git", "-C", str(root), "diff", "HEAD", *pathspec])
        if working.returncode == 0 and working.stdout.strip():
            sections.append(f"## Working Tree Diff (HEAD)\n{working.stdout.strip()}")
    else:
        staged = _run_cmd(["git", "-C", str(root), "diff", "--cached", *pathspec])
        unstaged = _run_cmd(["git", "-C", str(root), "diff", *pathspec])
        combined = "\n".join(part.strip() for part in (staged.stdout, unstaged.stdout) if part.strip())
        if combined:
            sections.append(f"## Working Tree Diff\n{combined}")

    untracked = _run_cmd(["git", "-C", str(root), "ls-files", "--others", "--exclude-standard", *pathspec])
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

    base_ref = _resolve_remote_base_ref(repo_dir)
    checkout = _run_cmd(["git", "-C", str(repo_dir), "checkout", "-B", branch, base_ref])
    if checkout.returncode != 0:
        return {"ok": False, "error": f"git checkout failed: {checkout.stderr.strip()}"}
    return repo_dir, base_ref, repo_kind


def _prepare_local_worktree(
    target: str,
    slug: str,
    branch: str,
    workspaces_dir: Path,
) -> tuple[Path, str, str, str] | dict[str, Any]:
    normalized = target.strip().rstrip("/")
    if normalized in _SAMPLE_TARGET_ALIASES:
        candidate = Path(__file__).resolve().parents[2]
        repo_kind = "sample_app"
        scope_subdir = DEFAULT_SAMPLE_TARGET
    else:
        candidate = Path(target).expanduser().resolve()
        if not candidate.exists():
            return {"ok": False, "error": f"Target path does not exist: {candidate}"}
        repo_kind = "local"
        scope_subdir = ""

    top = _run_cmd(["git", "-C", str(candidate), "rev-parse", "--show-toplevel"])
    if top.returncode != 0 or not top.stdout.strip():
        return {"ok": False, "error": f"Target is not a git repository: {candidate}"}
    repo_root = Path(top.stdout.strip()).resolve()
    if not scope_subdir and candidate != repo_root and candidate.is_dir():
        scope_subdir = candidate.relative_to(repo_root).as_posix()

    head_branch = _run_cmd(["git", "-C", str(repo_root), "rev-parse", "--abbrev-ref", "HEAD"])
    base_ref = head_branch.stdout.strip() if head_branch.returncode == 0 else ""
    if not base_ref or base_ref == "HEAD":
        head_sha = _run_cmd(["git", "-C", str(repo_root), "rev-parse", "HEAD"])
        if head_sha.returncode != 0 or not head_sha.stdout.strip():
            return {"ok": False, "error": f"Repository has no commits yet: {repo_root}"}
        base_ref = head_sha.stdout.strip()

    worktree_dir = (workspaces_dir / "worktrees" / slug).resolve()
    worktree_dir.parent.mkdir(parents=True, exist_ok=True)

    if (worktree_dir / ".git").exists():
        return worktree_dir, base_ref, repo_kind, scope_subdir

    if worktree_dir.exists():
        if any(worktree_dir.iterdir()):
            return {"ok": False, "error": f"Non-git directory already exists at {worktree_dir}"}
        worktree_dir.rmdir()

    _run_cmd(["git", "-C", str(repo_root), "worktree", "prune"])
    branch_exists = _run_cmd(
        ["git", "-C", str(repo_root), "show-ref", "--verify", "--quiet", f"refs/heads/{branch}"]
    )
    if branch_exists.returncode == 0:
        add_cmd = ["git", "-C", str(repo_root), "worktree", "add", str(worktree_dir), branch]
    else:
        add_cmd = ["git", "-C", str(repo_root), "worktree", "add", "-b", branch, str(worktree_dir), base_ref]

    add_res = _run_cmd(add_cmd)
    if add_res.returncode != 0:
        return {"ok": False, "error": f"git worktree add failed: {add_res.stderr.strip()}"}

    return worktree_dir, base_ref, repo_kind, scope_subdir


def prepare_workspace(
    target: str = DEFAULT_SAMPLE_TARGET,
    ticket_id: str = "task-1",
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Prepare an isolated git worktree or cloned repository workspace for a factory run."""
    slug = sanitize_slug(ticket_id)
    branch = f"factory/{slug}"
    config = load_config()
    config.workspaces_dir.mkdir(parents=True, exist_ok=True)

    clean_target = (target or DEFAULT_SAMPLE_TARGET).strip() or DEFAULT_SAMPLE_TARGET
    if _is_remote_url(clean_target) or _is_github_shorthand(clean_target):
        remote_res = _prepare_remote_repo(clean_target, branch, config.workspaces_dir)
        if isinstance(remote_res, dict):
            return remote_res
        workspace_path, base_ref, repo_kind = remote_res
        scope_subdir = ""
    else:
        local_res = _prepare_local_worktree(clean_target, slug, branch, config.workspaces_dir)
        if isinstance(local_res, dict):
            return local_res
        workspace_path, base_ref, repo_kind, scope_subdir = local_res

    scoped_root = (workspace_path / scope_subdir).resolve() if scope_subdir else workspace_path
    if scope_subdir and not scoped_root.is_dir():
        return {
            "ok": False,
            "error": (
                f"Scoped target '{scope_subdir}' does not exist in git worktree {workspace_path}. "
                "Commit the directory to git HEAD first so git worktree includes it."
            ),
        }

    stack_info = detect_stack(scoped_root)
    test_command = stack_info["test_command"]
    if scope_subdir:
        if stack_info["stack"] == "python":
            test_target = (scoped_root / "tests") if (scoped_root / "tests").is_dir() else scoped_root
            test_command = f"uv run pytest {test_target}"
        elif stack_info["stack"] == "nodejs":
            test_command = f"npm --prefix {scoped_root} test"
    repo_summary = summarize_repo(scoped_root)

    if tool_context is not None:
        tool_context.state["workspace_path"] = str(workspace_path)
        tool_context.state["scoped_workspace_path"] = str(scoped_root)
        tool_context.state["branch"] = branch
        tool_context.state["base_ref"] = base_ref
        tool_context.state["stack"] = stack_info["stack"]
        tool_context.state["test_command"] = test_command
        tool_context.state["repo_summary"] = repo_summary
        tool_context.state["ticket_id"] = ticket_id
        tool_context.state["repo_kind"] = repo_kind
        tool_context.state["scope_subdir"] = scope_subdir
        # Reset per-run pipeline state so multi-turn sessions start clean.
        tool_context.state["tech_spec"] = ""
        tool_context.state["swe_summary"] = ""
        tool_context.state["qa_verdict"] = ""
        tool_context.state["qa_feedback"] = ""
        tool_context.state["loop_iteration"] = 0
        tool_context.state["swe_error"] = ""

    return {
        "ok": True,
        "workspace_path": str(workspace_path),
        "scoped_workspace_path": str(scoped_root),
        "branch": branch,
        "base_ref": base_ref,
        "stack": stack_info["stack"],
        "test_command": test_command,
        "manifest": stack_info["manifest"],
        "repo_summary": repo_summary,
        "ticket_id": ticket_id,
        "repo_kind": repo_kind,
        "scope_subdir": scope_subdir,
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
        tool_context.state["ticket_summary"] = summary

    return {
        "ok": True,
        "number": data.get("number"),
        "title": data.get("title", ""),
        "body": data.get("body", ""),
        "url": data.get("url", ""),
        "labels": labels,
        "ticket_summary": summary,
    }


def _commit_pending_changes(ws_path: Path, commit_message: str, scope_subdir: str = "") -> str | None:
    pathspec = ["--", scope_subdir.strip()] if scope_subdir.strip() else []
    status = _run_cmd(["git", "-C", str(ws_path), "status", "--porcelain", *pathspec])
    if status.returncode != 0:
        return f"git status failed: {status.stderr.strip()}"
    if not status.stdout.strip():
        return None

    add_res = _run_cmd(["git", "-C", str(ws_path), "add", "-A", *pathspec])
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

    scope_subdir = (
        str(tool_context.state.get("scope_subdir", "")).strip() if tool_context is not None else ""
    )
    commit_err = _commit_pending_changes(
        ws_path,
        title.strip() or "chore: apply factory changes",
        scope_subdir=scope_subdir,
    )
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
    if base.strip():
        pr_cmd.extend(["--base", base.strip()])

    pr_res = _run_cmd(pr_cmd, cwd=ws_path, timeout=60)
    if pr_res.returncode != 0:
        err = pr_res.stderr.strip() or f"gh pr create exited with status {pr_res.returncode}"
        return {"ok": False, "error": err}

    lines = [line.strip() for line in pr_res.stdout.splitlines() if line.strip()]
    pr_url = lines[-1] if lines else ""
    return {"ok": True, "url": pr_url, "branch": branch, "draft": True}


def build_atlassian_mcp_toolset(config: FactoryConfig) -> McpToolset | None:
    """Construct an ADK McpToolset for Jira/Atlassian when configured, else None."""
    mode = config.jira_mcp_mode()
    if mode == "http" and config.atlassian_mcp_url:
        return McpToolset(
            connection_params=StreamableHTTPConnectionParams(
                url=config.atlassian_mcp_url,
            )
        )
    if mode == "stdio" and config.jira_url and config.jira_username and config.jira_api_token:
        # shortcut: passes Jira credentials directly via stdio env for PoC, use Secret Manager / OAuth for production
        env = dict(os.environ)
        env.update(
            {
                "JIRA_URL": config.jira_url,
                "JIRA_USERNAME": config.jira_username,
                "JIRA_API_TOKEN": config.jira_api_token,
            }
        )
        return McpToolset(
            connection_params=StdioConnectionParams(
                server_params=StdioServerParameters(
                    command="uvx",
                    args=["mcp-atlassian"],
                    env=env,
                ),
                timeout=30.0,
            )
        )
    return None
