from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from google.adk.tools.mcp_tool import (
    McpToolset,
    StdioConnectionParams,
    StreamableHTTPConnectionParams,
)

from software_factory.config import FactoryConfig
from software_factory.tools import (
    build_atlassian_mcp_toolset,
    create_draft_pr,
    detect_stack,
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


def test_prepare_workspace_local_worktree_reuse_reattach_and_state_reset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repo = _init_git_repo(
        tmp_path / "ext_repo",
        {"package.json": '{"name": "ext-node"}\n', "index.js": "console.log(1);\n"},
    )
    workspaces_dir = tmp_path / "workspaces"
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

    first = prepare_workspace(target=str(repo), ticket_id="Issue 7", tool_context=ctx)
    assert first["ok"] is True
    ws_path = Path(first["workspace_path"])
    assert ws_path == (workspaces_dir / "worktrees" / "issue-7").resolve()
    assert first["branch"] == "factory/issue-7"
    assert first["base_ref"] == "main"
    assert first["stack"] == "nodejs"
    assert first["test_command"] == "npm test"
    assert first["repo_kind"] == "local"
    assert first["scope_subdir"] == ""
    assert (ws_path / "index.js").is_file()

    # Verify per-run state reset + populated workspace keys.
    assert ctx.state["workspace_path"] == str(ws_path)
    assert ctx.state["tech_spec"] == ""
    assert ctx.state["swe_summary"] == ""
    assert ctx.state["qa_verdict"] == ""
    assert ctx.state["qa_feedback"] == ""
    assert ctx.state["loop_iteration"] == 0
    assert ctx.state["swe_error"] == ""

    # Calling again reuses the existing worktree cleanly.
    second = prepare_workspace(target=str(repo), ticket_id="Issue 7")
    assert second["ok"] is True
    assert Path(second["workspace_path"]) == ws_path

    # Remove the worktree directory while leaving branch factory/issue-7 intact, then re-attach.
    _git(repo, "worktree", "remove", "--force", str(ws_path))
    assert not ws_path.exists()
    reattached = prepare_workspace(target=str(repo), ticket_id="Issue 7")
    assert reattached["ok"] is True
    assert ws_path.exists()
    assert _git(ws_path, "rev-parse", "--abbrev-ref", "HEAD") == "factory/issue-7"


def test_prepare_workspace_sample_app_scopes_files_tests_and_diff(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Targeting a subdirectory like sample_apps/items excludes root factory code and factory tests."""
    mono = _init_git_repo(
        tmp_path / "monorepo",
        {
            "pyproject.toml": "[project]\nname='factory'\n",
            "software_factory/agent.py": "root_agent = None\n",
            "tests/test_factory.py": "def test_factory(): assert True\n",
            "sample_apps/items/main.py": "app = 'items'\n",
            "sample_apps/items/tests/test_app.py": "def test_items(): assert True\n",
        },
    )
    workspaces_dir = tmp_path / "sample_ws"
    monkeypatch.setenv("FACTORY_WORKSPACES_DIR", str(workspaces_dir))

    ctx = SimpleNamespace(state={})
    res = prepare_workspace(
        target=str(mono / "sample_apps" / "items"),
        ticket_id="items-scope-1",
        tool_context=ctx,
    )
    assert res["ok"] is True, res
    ws_path = Path(res["workspace_path"])
    scoped_path = Path(res["scoped_workspace_path"])
    assert res["scope_subdir"] == "sample_apps/items"
    assert scoped_path == (ws_path / "sample_apps" / "items").resolve()
    assert res["stack"] == "python"
    assert res["test_command"] == f"uv run pytest {scoped_path / 'tests'}"
    assert ctx.state["scoped_workspace_path"] == str(scoped_path)

    # Summary only lists sample_apps/items files, never factory code or root factory tests.
    assert "main.py" in res["repo_summary"]
    assert "tests/" in res["repo_summary"]
    assert "software_factory" not in res["repo_summary"]
    assert "test_factory.py" not in res["repo_summary"]

    # Scoped git diff ignores edits outside sample_apps/items/.
    (ws_path / "tests" / "test_factory.py").write_text("# modified factory test\n", encoding="utf-8")
    (ws_path / "sample_apps" / "items" / "main.py").write_text("app = 'items-v2'\n", encoding="utf-8")
    scoped_diff = get_git_diff(ws_path, base_ref=res["base_ref"], scope_subdir="sample_apps/items")
    assert "items-v2" in scoped_diff
    assert "test_factory.py" not in scoped_diff


def test_prepare_workspace_remote_file_clone_and_refresh(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seed = _init_git_repo(tmp_path / "seed", {"pyproject.toml": "[project]\nname='remote'\n"})
    bare_dir = tmp_path / "org"
    bare_dir.mkdir()
    bare = bare_dir / "remote-app.git"
    subprocess.run(["git", "clone", "--bare", str(seed), str(bare)], check=True, capture_output=True)

    workspaces_dir = tmp_path / "ws"
    monkeypatch.setenv("FACTORY_WORKSPACES_DIR", str(workspaces_dir))

    first = prepare_workspace(target=f"file://{bare}", ticket_id="rem-1")
    assert first["ok"] is True
    clone_path = Path(first["workspace_path"])
    assert clone_path == (workspaces_dir / "repos" / "org-remote-app").resolve()
    assert first["branch"] == "factory/rem-1"
    assert first["stack"] == "python"
    assert first["scope_subdir"] == ""

    # Advance remote default branch and ensure re-running prepare_workspace fetches and resets.
    (seed / "new_from_remote.py").write_text("VALUE = 42\n", encoding="utf-8")
    _git(seed, "add", "-A")
    _git(seed, "commit", "-m", "remote update")
    _git(seed, "push", str(bare), "main")

    refreshed = prepare_workspace(target=f"file://{bare}", ticket_id="rem-1")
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
            return subprocess.CompletedProcess(args, 0, "", "")
        return subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=timeout, check=False)

    monkeypatch.setattr("software_factory.tools._run_cmd", fake_run)
    res = prepare_workspace(target="acme/widget", ticket_id="gh-10")
    assert res["ok"] is True
    assert res["repo_kind"] == "github"
    assert res["stack"] == "nodejs"
    assert any(cmd[:3] == ["gh", "repo", "clone"] for cmd in calls)


def test_prepare_workspace_rejects_non_git_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("FACTORY_WORKSPACES_DIR", str(tmp_path / "ws"))
    plain = tmp_path / "not_a_repo"
    plain.mkdir()
    res = prepare_workspace(target=str(plain), ticket_id="t1")
    assert res["ok"] is False
    assert "not a git repository" in res["error"]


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


def test_build_atlassian_mcp_toolset_modes() -> None:
    assert build_atlassian_mcp_toolset(FactoryConfig()) is None
    assert (
        build_atlassian_mcp_toolset(
            FactoryConfig(jira_url="https://jira.example.com", jira_username="user")
        )
        is None
    )

    stdio_toolset = build_atlassian_mcp_toolset(
        FactoryConfig(
            jira_url="https://jira.example.com",
            jira_username="user@example.com",
            jira_api_token="secret",
        )
    )
    assert isinstance(stdio_toolset, McpToolset)
    assert isinstance(stdio_toolset._connection_params, StdioConnectionParams)
    assert stdio_toolset._connection_params.server_params.command == "uvx"
    assert stdio_toolset._connection_params.server_params.args == ["mcp-atlassian"]
    assert stdio_toolset._connection_params.server_params.env["JIRA_URL"] == "https://jira.example.com"

    http_toolset = build_atlassian_mcp_toolset(
        FactoryConfig(atlassian_mcp_url="https://mcp.example.com/atlassian")
    )
    assert isinstance(http_toolset, McpToolset)
    assert isinstance(http_toolset._connection_params, StreamableHTTPConnectionParams)
    assert http_toolset._connection_params.url == "https://mcp.example.com/atlassian"
