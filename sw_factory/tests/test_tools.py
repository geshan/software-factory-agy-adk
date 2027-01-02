from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from google.adk.sessions.state import State
from google.adk.tools.mcp_tool import (
    McpToolset,
    StreamableHTTPConnectionParams,
)

from software_factory.config import FactoryConfig
from software_factory.tools import (
    build_atlassian_mcp_toolset,
    comment_on_github_issue,
    create_draft_pr,
    detect_stack,
    dry_run_atlassian,
    dry_run_github,
    fetch_github_issue,
    get_git_diff,
    prepare_workspace,
    summarize_repo,
)


def _git(repo: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def _init_git_repo(repo_dir: Path, files: dict[str, str] | None = None) -> Path:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", "main", str(repo_dir)], check=True, capture_output=True)
    _git(repo_dir, "config", "user.name", "Test User")
    _git(repo_dir, "config", "user.email", "test@example.com")
    initial = files or {"README.md": "# demo\n"}
    for rel, content in initial.items():
        target = repo_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    _git(repo_dir, "add", "-A")
    _git(repo_dir, "commit", "-m", "initial commit")
    return repo_dir


def test_detect_stack_variants(tmp_path: Path) -> None:
    py_pyproject = tmp_path / "py_pyproject"
    py_pyproject.mkdir()
    (py_pyproject / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    assert detect_stack(py_pyproject) == {
        "stack": "python",
        "test_command": "uv run pytest",
        "manifest": "pyproject.toml",
    }

    py_reqs = tmp_path / "py_reqs"
    py_reqs.mkdir()
    (py_reqs / "requirements.txt").write_text("fastapi\n", encoding="utf-8")
    assert detect_stack(py_reqs) == {
        "stack": "python",
        "test_command": "uv run pytest",
        "manifest": "requirements.txt",
    }

    py_loose = tmp_path / "py_loose"
    (py_loose / "src").mkdir(parents=True)
    (py_loose / "src" / "app.py").write_text("print('hi')\n", encoding="utf-8")
    assert detect_stack(py_loose) == {
        "stack": "python",
        "test_command": "uv run pytest",
        "manifest": "src/app.py",
    }

    node_dir = tmp_path / "node_app"
    node_dir.mkdir()
    (node_dir / "package.json").write_text('{"name": "demo"}\n', encoding="utf-8")
    assert detect_stack(node_dir) == {
        "stack": "nodejs",
        "test_command": "npm test",
        "manifest": "package.json",
    }

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    assert detect_stack(empty_dir) == {"stack": "unknown", "test_command": "", "manifest": ""}
    assert detect_stack(tmp_path / "does_not_exist") == {"stack": "unknown", "test_command": "", "manifest": ""}


def test_summarize_repo_handles_files_and_missing_dir(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / "src").mkdir()
    (repo / "src" / "main.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")

    summary = summarize_repo(repo)
    assert "Stack: python" in summary
    assert "- pyproject.toml" in summary
    assert "- src/ (main.py)" in summary
    assert ".git" not in summary
    assert "does not exist" in summarize_repo(tmp_path / "missing")


def test_prepare_workspace_remote_file_clone_refresh_and_state_reset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seed = _init_git_repo(tmp_path / "seed", {"pyproject.toml": "[project]\nname='remote'\n"})
    bare_dir = tmp_path / "org"
    bare_dir.mkdir()
    bare = bare_dir / "remote-app.git"
    subprocess.run(["git", "clone", "--bare", str(seed), str(bare)], check=True, capture_output=True)

    workspaces_dir = tmp_path / "ws"
    monkeypatch.setenv("FACTORY_WORKSPACES_DIR", str(workspaces_dir))

    ctx = SimpleNamespace(
        state={
            "tech_spec": "stale spec",
            "swe_summary": "stale swe",
            "qa_verdict": "PASS",
            "qa_feedback": "stale feedback",
            "loop_iteration": 3,
            "swe_error": "stale err",
        }
    )

    first = prepare_workspace(repo=f"file://{bare}", ticket_id="issue-1", tool_context=ctx)
    assert first["ok"] is True
    clone_path = Path(first["workspace_path"])
    assert clone_path == (workspaces_dir / "repos" / "org-remote-app").resolve()
    assert re.fullmatch(r"factory/issue-1-\d{17}", first["branch"]), first["branch"]
    assert first["stack"] == "python"
    assert first["test_command"] == "uv run pytest"

    # Verify per-run state reset + populated workspace keys.
    assert ctx.state["workspace_path"] == str(clone_path)
    assert ctx.state["tech_spec"] == ""
    assert ctx.state["swe_summary"] == ""
    assert ctx.state["qa_verdict"] == ""
    assert ctx.state["qa_feedback"] == ""
    assert ctx.state["loop_iteration"] == 0
    assert ctx.state["swe_error"] == ""

    # Advance remote default branch and ensure re-running prepare_workspace fetches and resets.
    (seed / "new_from_remote.py").write_text("VALUE = 42\n", encoding="utf-8")
    _git(seed, "add", "-A")
    _git(seed, "commit", "-m", "remote update")
    _git(seed, "push", str(bare), "main")

    refreshed = prepare_workspace(repo=f"file://{bare}", ticket_id="issue-1")
    assert refreshed["ok"] is True
    assert (clone_path / "new_from_remote.py").is_file()


def test_prepare_workspace_github_shorthand_uses_gh_clone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    workspaces_dir = tmp_path / "ws"
    monkeypatch.setenv("FACTORY_WORKSPACES_DIR", str(workspaces_dir))
    calls: list[list[str]] = []

    monkeypatch.setattr("software_factory.tools.shutil.which", lambda name: "/usr/bin/gh" if name == "gh" else None)

    def fake_run(args: list[str], cwd: Path | str | None = None, timeout: int = 120) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        if args[:3] == ["gh", "repo", "clone"]:
            dest = Path(args[4])
            _init_git_repo(dest, {"package.json": '{"name": "gh-demo"}\n'})
            # Simulate gh repo clone adding an upstream remote on a fork.
            _git(dest, "remote", "add", "upstream", "https://github.com/main-org/widget.git")
            return subprocess.CompletedProcess(args, 0, "", "")
        return subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=timeout, check=False)

    monkeypatch.setattr("software_factory.tools._run_cmd", fake_run)
    ctx = SimpleNamespace(state={})
    res = prepare_workspace(repo="acme/widget", ticket_id="issue-10", tool_context=ctx)
    assert res["ok"] is True
    assert res["repo_kind"] == "github"
    assert res["stack"] == "nodejs"
    assert res["test_command"] == "npm test"
    assert ctx.state["target_repo"] == "acme/widget"
    assert "upstream" not in _git(Path(res["workspace_path"]), "remote").splitlines()
    assert any(cmd[:3] == ["gh", "repo", "clone"] for cmd in calls)


def test_prepare_workspace_requires_github_or_remote_repo(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("GITHUB_REPO", raising=False)
    monkeypatch.setenv("FACTORY_WORKSPACES_DIR", str(tmp_path / "ws"))

    missing = prepare_workspace(repo="", ticket_id="issue-1")
    assert missing["ok"] is False
    assert "GitHub repository" in missing["error"]

    local_dir = tmp_path / "local_only"
    local_dir.mkdir()
    local_res = prepare_workspace(repo=str(local_dir), ticket_id="issue-1")
    assert local_res["ok"] is False
    assert "Unsupported repository target" in local_res["error"]


def test_get_git_diff_covers_committed_working_tree_and_untracked(tmp_path: Path) -> None:
    repo = _init_git_repo(tmp_path / "diff_repo", {"app.py": "def f():\n    return 1\n"})
    assert get_git_diff(repo, base_ref="main") == "No git changes detected."

    _git(repo, "checkout", "-b", "factory/diff-1")
    (repo / "committed.py").write_text("x = 1\n", encoding="utf-8")
    _git(repo, "add", "committed.py")
    _git(repo, "commit", "-m", "add committed.py")

    (repo / "app.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    (repo / "untracked.py").write_text("y = 99\n", encoding="utf-8")

    diff = get_git_diff(repo, base_ref="main")
    assert "## Git Status" in diff
    assert "## Committed Diff (main..HEAD)" in diff
    assert "committed.py" in diff
    assert "## Working Tree Diff (HEAD)" in diff
    assert "return 2" in diff
    assert "## Untracked Files" in diff
    assert "### untracked.py" in diff
    assert "y = 99" in diff


def test_fetch_github_issue_success_and_offline_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    ctx = SimpleNamespace(state={})
    payload = {
        "number": 12,
        "title": "Add health endpoint",
        "body": "Need /health",
        "url": "https://github.com/acme/app/issues/12",
        "labels": [{"name": "enhancement"}],
    }

    monkeypatch.setattr(
        "software_factory.tools._run_cmd",
        lambda args, cwd=None, timeout=120: subprocess.CompletedProcess(args, 0, json.dumps(payload), ""),
    )
    ok_res = fetch_github_issue("12", repo="acme/app", tool_context=ctx)
    assert ok_res["ok"] is True
    assert ok_res["number"] == 12
    assert "GitHub Issue #12: Add health endpoint" in ctx.state["ticket_summary"]
    assert "enhancement" in ctx.state["ticket_summary"]
    assert ctx.state["ticket_source"] == "github"
    assert ctx.state["github_issue_ref"] == "https://github.com/acme/app/issues/12"
    assert ctx.state["github_issue_repo"] == "acme/app"
    assert ctx.state["jira_issue_key"] == ""

    monkeypatch.setattr(
        "software_factory.tools._run_cmd",
        lambda args, cwd=None, timeout=120: subprocess.CompletedProcess(args, 127, "", "gh not found"),
    )
    fail_ctx = SimpleNamespace(state={})
    fail_res = fetch_github_issue("12", repo="acme/app", tool_context=fail_ctx)
    assert fail_res["ok"] is False
    assert fail_res["fallback"] == "local"
    assert "gh not found" in fail_res["error"]
    assert fail_ctx.state["ticket_summary"] == ""


def test_create_draft_pr_gates_and_behaviors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # 1. QA verdict gate
    fail_ctx = SimpleNamespace(state={"qa_verdict": "FAIL", "workspace_path": str(tmp_path)})
    gated = create_draft_pr("feat: x", "body", tool_context=fail_ctx)
    assert gated == {"ok": False, "error": "QA verdict is not PASS"}

    # 2. Local repo without origin remote -> skipped gracefully
    local_only = _init_git_repo(tmp_path / "local_only")
    pass_ctx = SimpleNamespace(state={"qa_verdict": "PASS", "workspace_path": str(local_only)})
    skipped = create_draft_pr("feat: x", "body", tool_context=pass_ctx)
    assert skipped == {"ok": True, "skipped": True, "reason": "no git remote configured"}

    # 3. Repo with origin remote, zero commits ahead -> fails cleanly
    seed = _init_git_repo(tmp_path / "seed")
    bare = tmp_path / "origin.git"
    subprocess.run(["git", "clone", "--bare", str(seed), str(bare)], check=True, capture_output=True)
    clone = tmp_path / "clone"
    subprocess.run(["git", "clone", str(bare), str(clone)], check=True, capture_output=True)
    _git(clone, "checkout", "-b", "factory/pr-1")

    zero_ctx = SimpleNamespace(
        state={"qa_verdict": "PASS", "workspace_path": str(clone), "base_ref": "origin/main"}
    )
    zero_res = create_draft_pr("feat: empty", "body", tool_context=zero_ctx)
    assert zero_res == {"ok": False, "error": "no commits ahead of base"}

    # 4. Dirty untracked + modified changes -> staged, committed, pushed, gh pr create --draft (no --base when empty)
    (clone / "new_feature.py").write_text("ok = True\n", encoding="utf-8")
    captured_pr_cmds: list[list[str]] = []
    real_run = subprocess.run

    def fake_run(args: list[str], cwd: Path | str | None = None, timeout: int = 120) -> subprocess.CompletedProcess[str]:
        if args[:3] == ["gh", "pr", "create"]:
            captured_pr_cmds.append(args)
            return subprocess.CompletedProcess(args, 0, "https://github.com/acme/repo/pull/99\n", "")
        return real_run(args, cwd=cwd, capture_output=True, text=True, timeout=timeout, check=False)

    monkeypatch.setattr("software_factory.tools._run_cmd", fake_run)
    pr_res = create_draft_pr("feat: new feature", "Details", tool_context=zero_ctx)
    assert pr_res == {
        "ok": True,
        "url": "https://github.com/acme/repo/pull/99",
        "branch": "factory/pr-1",
        "draft": True,
    }
    assert len(captured_pr_cmds) == 1
    assert "--draft" in captured_pr_cmds[0]
    assert "--base" not in captured_pr_cmds[0]
    assert _git(clone, "status", "--porcelain") == ""

    # 5. Non-empty base passes --base
    (clone / "another.py").write_text("ok2 = True\n", encoding="utf-8")
    pr_res_base = create_draft_pr("feat: base", "Details", base="main", tool_context=zero_ctx)
    assert pr_res_base["ok"] is True
    assert "--base" in captured_pr_cmds[1]
    assert "main" in captured_pr_cmds[1]

    # 6. Forked GitHub origin always targets origin (-R fork --head branch), never upstream
    fork_clone = tmp_path / "fork_clone"
    subprocess.run(["git", "clone", str(bare), str(fork_clone)], check=True, capture_output=True)
    _git(fork_clone, "checkout", "-b", "factory/issue-1-20261230000000000")
    (fork_clone / "fork_change.py").write_text("fork = True\n", encoding="utf-8")
    fork_pr_cmds: list[list[str]] = []

    def fake_fork_run(
        args: list[str], cwd: Path | str | None = None, timeout: int = 120
    ) -> subprocess.CompletedProcess[str]:
        if args[-3:] == ["remote", "get-url", "origin"]:
            return subprocess.CompletedProcess(
                args, 0, "https://github.com/sw-factory-agy/sw-factory-sample-app-items-py.git\n", ""
            )
        if args[:3] == ["gh", "pr", "create"]:
            fork_pr_cmds.append(args)
            return subprocess.CompletedProcess(
                args, 0, "https://github.com/sw-factory-agy/sw-factory-sample-app-items-py/pull/2\n", ""
            )
        return real_run(args, cwd=cwd, capture_output=True, text=True, timeout=timeout, check=False)

    monkeypatch.setattr("software_factory.tools._run_cmd", fake_fork_run)
    fork_ctx = SimpleNamespace(
        state={
            "qa_verdict": "PASS",
            "workspace_path": str(fork_clone),
            "base_ref": "origin/main",
            "target_repo": "sw-factory-agy/sw-factory-sample-app-items-py",
        }
    )
    fork_res = create_draft_pr("feat: fork pr", "Details", tool_context=fork_ctx)
    assert fork_res["ok"] is True
    assert fork_res["url"] == "https://github.com/sw-factory-agy/sw-factory-sample-app-items-py/pull/2"
    assert len(fork_pr_cmds) == 1
    assert "-R" in fork_pr_cmds[0]
    assert fork_pr_cmds[0][fork_pr_cmds[0].index("-R") + 1] == "sw-factory-agy/sw-factory-sample-app-items-py"
    assert "--head" in fork_pr_cmds[0]
    assert fork_pr_cmds[0][fork_pr_cmds[0].index("--head") + 1] == "factory/issue-1-20261230000000000"


def test_build_atlassian_mcp_toolset_modes() -> None:
    assert build_atlassian_mcp_toolset(FactoryConfig()) is None
    assert build_atlassian_mcp_toolset(FactoryConfig(atlassian_mcp_url="https://mcp.atlassian.com/v2/mcp")) is None
    assert (
        build_atlassian_mcp_toolset(
            FactoryConfig(
                jira_url="https://jira.example.com",
                jira_username="user@example.com",
                jira_api_token="secret",
            )
        )
        is None
    )

    basic_toolset = build_atlassian_mcp_toolset(
        FactoryConfig(
            atlassian_mcp_url="https://mcp.atlassian.com/v2/mcp",
            jira_username="user@example.com",
            jira_api_token="secret",
        )
    )
    assert isinstance(basic_toolset, McpToolset)
    assert isinstance(basic_toolset._connection_params, StreamableHTTPConnectionParams)
    assert basic_toolset._connection_params.url == "https://mcp.atlassian.com/v2/mcp"
    assert basic_toolset._connection_params.headers["Authorization"].startswith("Basic ")

    bearer_toolset = build_atlassian_mcp_toolset(
        FactoryConfig(
            atlassian_mcp_url="https://mcp.atlassian.com/v2/mcp",
            atlassian_mcp_token="svc-token-123",
        )
    )
    assert isinstance(bearer_toolset, McpToolset)
    assert isinstance(bearer_toolset._connection_params, StreamableHTTPConnectionParams)
    assert bearer_toolset._connection_params.headers == {"Authorization": "Bearer svc-token-123"}


def test_comment_on_github_issue_handles_url_numeric_and_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []

    def fake_run(args: list[str], cwd: Path | str | None = None, timeout: int = 120) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        if args[3] == "999":
            return subprocess.CompletedProcess(args, 1, "", "issue not found")
        return subprocess.CompletedProcess(args, 0, "https://github.com/acme/app/issues/12#issuecomment-1\n", "")

    monkeypatch.setattr("software_factory.tools._run_cmd", fake_run)

    # Full issue URL omits -R
    url_res = comment_on_github_issue(
        issue_ref="https://github.com/acme/app/issues/12",
        pr_url="https://github.com/acme/app/pull/55",
        repo="acme/app",
    )
    assert url_res == {
        "ok": True,
        "source": "github",
        "issue_ref": "https://github.com/acme/app/issues/12",
        "pr_url": "https://github.com/acme/app/pull/55",
    }
    assert calls[0] == [
        "gh",
        "issue",
        "comment",
        "https://github.com/acme/app/issues/12",
        "--body",
        "Draft PR opened: https://github.com/acme/app/pull/55",
    ]

    # Numeric issue passes -R repo
    num_res = comment_on_github_issue(
        issue_ref="12",
        pr_url="https://github.com/acme/app/pull/55",
        repo="acme/app",
    )
    assert num_res["ok"] is True
    assert calls[1] == [
        "gh",
        "issue",
        "comment",
        "12",
        "--body",
        "Draft PR opened: https://github.com/acme/app/pull/55",
        "-R",
        "acme/app",
    ]

    # Error path returns ok=False cleanly
    err_res = comment_on_github_issue(issue_ref="999", pr_url="https://github.com/acme/app/pull/55", repo="acme/app")
    assert err_res["ok"] is False
    assert "issue not found" in err_res["error"]


def test_prepare_workspace_tracks_ticket_source_without_stale_bleed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seed = _init_git_repo(tmp_path / "seed", {"pyproject.toml": "[project]\nname='x'\n"})
    bare_dir = tmp_path / "org"
    bare_dir.mkdir()
    bare = bare_dir / "app.git"
    subprocess.run(["git", "clone", "--bare", str(seed), str(bare)], check=True, capture_output=True)
    monkeypatch.setenv("FACTORY_WORKSPACES_DIR", str(tmp_path / "ws"))

    # Turn 1: GitHub issue fetched, then workspace prepared (using real ADK State, which has no .pop())
    ctx = SimpleNamespace(
        state=State(
            value={
                "ticket_source": "github",
                "github_issue_ref": "https://github.com/acme/app/issues/1",
                "github_issue_repo": "acme/app",
                "_github_issue_pending": True,
            },
            delta={},
        )
    )
    res1 = prepare_workspace(repo=f"file://{bare}", ticket_id="issue-1", tool_context=ctx)
    assert res1["ok"] is True
    assert res1["ticket_source"] == "github"
    assert ctx.state["github_issue_ref"] == "https://github.com/acme/app/issues/1"
    assert ctx.state["jira_issue_key"] == ""

    # Turn 2 in same session: Jira key auto-detected and stale GitHub issue ref + summary cleared/replaced
    ctx.state["ticket_summary"] = "Stale GitHub issue summary"
    res2 = prepare_workspace(
        repo=f"file://{bare}",
        ticket_id="PROJ-42",
        ticket_summary="PROJ-42: Add dark mode",
        tool_context=ctx,
    )
    assert res2["ok"] is True
    assert res2["ticket_source"] == "jira"
    assert ctx.state["jira_issue_key"] == "PROJ-42"
    assert ctx.state["ticket_summary"] == "PROJ-42: Add dark mode"
    assert ctx.state["github_issue_ref"] == ""
    assert ctx.state["github_issue_repo"] == ""

    # Turn 3: Explicit ticket_source='jira' handles lowercase keys
    res3 = prepare_workspace(repo=f"file://{bare}", ticket_id="eng-7", ticket_source="jira", tool_context=ctx)
    assert res3["ticket_source"] == "jira"
    assert ctx.state["jira_issue_key"] == "ENG-7"

    # Turn 4: Generic issue-9 without fetch_github_issue is not misclassified as Jira
    res4 = prepare_workspace(repo=f"file://{bare}", ticket_id="issue-9", tool_context=ctx)
    assert res4["ticket_source"] == ""
    assert ctx.state["jira_issue_key"] == ""


def test_dry_run_github_user_repo_issue_and_auth_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GITHUB_REPO", raising=False)
    monkeypatch.setattr("software_factory.tools.shutil.which", lambda name: "/usr/bin/gh" if name == "gh" else None)

    # 1. Auth failure
    monkeypatch.setattr(
        "software_factory.tools._run_cmd",
        lambda args, cwd=None, timeout=120: subprocess.CompletedProcess(args, 1, "", "not logged in"),
    )
    auth_fail = dry_run_github()
    assert auth_fail["ok"] is False
    assert auth_fail["stage"] == "auth"

    # 2. User, repo, and issue GET paths
    def fake_run(args: list[str], cwd: Path | str | None = None, timeout: int = 120) -> subprocess.CompletedProcess[str]:
        if args[:3] == ["gh", "auth", "status"]:
            return subprocess.CompletedProcess(args, 0, "Logged in as octocat", "")
        if args == ["gh", "api", "user"]:
            return subprocess.CompletedProcess(
                args, 0, json.dumps({"login": "octocat", "html_url": "https://github.com/octocat"}), ""
            )
        if args == ["gh", "api", "repos/acme/app"]:
            return subprocess.CompletedProcess(
                args,
                0,
                json.dumps(
                    {
                        "full_name": "acme/app",
                        "default_branch": "main",
                        "private": False,
                        "permissions": {"push": True},
                        "html_url": "https://github.com/acme/app",
                    }
                ),
                "",
            )
        if args[:3] == ["gh", "issue", "view"]:
            return subprocess.CompletedProcess(
                args,
                0,
                json.dumps(
                    {
                        "number": 7,
                        "title": "Add search",
                        "body": "Details",
                        "url": "https://github.com/acme/app/issues/7",
                        "labels": [{"name": "feature"}],
                    }
                ),
                "",
            )
        return subprocess.CompletedProcess(args, 1, "", "unexpected cmd")

    monkeypatch.setattr("software_factory.tools._run_cmd", fake_run)

    user_res = dry_run_github()
    assert user_res["ok"] is True
    assert user_res["kind"] == "user"
    assert user_res["login"] == "octocat"

    repo_res = dry_run_github(repo="acme/app")
    assert repo_res["ok"] is True
    assert repo_res["kind"] == "repo"
    assert repo_res["push_access"] is True

    issue_res = dry_run_github(repo="acme/app", issue_ref="7")
    assert issue_res["ok"] is True
    assert issue_res["kind"] == "issue"
    assert issue_res["number"] == 7
    assert issue_res["title"] == "Add search"


@pytest.mark.anyio
async def test_dry_run_atlassian_config_success_and_mcp_error() -> None:
    # 1. Missing config fails fast
    unconfigured = await dry_run_atlassian(FactoryConfig())
    assert unconfigured["ok"] is False
    assert unconfigured["stage"] == "config"

    class _FakeTool:
        def __init__(self, name: str, result: Any, calls: list[dict[str, Any]]) -> None:
            self.name = name
            self._result = result
            self._calls = calls

        async def run_async(self, *, args: dict[str, Any], tool_context: Any) -> Any:
            self._calls.append({"tool": self.name, "args": args})
            return self._result

    class _FakeToolset:
        def __init__(self, tools: list[_FakeTool]) -> None:
            self._tools = tools
            self.closed = False

        async def get_tools(self) -> list[_FakeTool]:
            return self._tools

        async def close(self) -> None:
            self.closed = True

    # 2. Successful getJiraIssue GET call via Bearer token
    calls: list[dict[str, Any]] = []
    ts_ok = _FakeToolset(
        [
            _FakeTool(
                "getJiraIssue",
                {"content": [{"type": "text", "text": '{"key": "PROJ-42", "summary": "Add search"}'}], "isError": False},
                calls,
            )
        ]
    )
    cfg = FactoryConfig(
        atlassian_mcp_url="https://mcp.atlassian.com/v2/mcp",
        atlassian_mcp_token="svc-tok",
        jira_url="https://acme.atlassian.net",
    )
    ok_res = await dry_run_atlassian(cfg, issue_key="PROJ-42", toolset_factory=lambda _c: ts_ok)
    assert ok_res["ok"] is True
    assert ok_res["auth_scheme"] == "Bearer"
    assert ok_res["tool"] == "getJiraIssue"
    assert "PROJ-42" in ok_res["response_preview"]
    assert calls == [{"tool": "getJiraIssue", "args": {"cloudId": "https://acme.atlassian.net", "issueIdOrKey": "PROJ-42"}}]
    assert ts_ok.closed is True

    # 3. MCP isError response (e.g. API token permission denied) surfaces as ok=False
    err_calls: list[dict[str, Any]] = []
    ts_err = _FakeToolset(
        [
            _FakeTool(
                "searchJiraIssuesUsingJql",
                {
                    "content": [
                        {
                            "type": "text",
                            "text": '{"error":true,"message":"You don\'t have permission to connect via API token."}',
                        }
                    ],
                    "isError": True,
                },
                err_calls,
            )
        ]
    )
    basic_cfg = FactoryConfig(
        atlassian_mcp_url="https://mcp.atlassian.com/v2/mcp",
        jira_url="https://acme.atlassian.net",
        jira_username="dev@example.com",
        jira_api_token="tok",
    )
    err_res = await dry_run_atlassian(basic_cfg, toolset_factory=lambda _c: ts_err)
    assert err_res["ok"] is False
    assert err_res["stage"] == "get"
    assert err_res["auth_scheme"] == "Basic"
    assert "permission to connect via API token" in err_res["error"]
    assert ts_err.closed is True
