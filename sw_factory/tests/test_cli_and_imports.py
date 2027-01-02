from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from software_factory import cli
from software_factory.config import FactoryConfig


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_offline_root_agent_imports_without_adc_or_api_keys() -> None:
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in {
            "GOOGLE_API_KEY",
            "GEMINI_API_KEY",
            "GOOGLE_CLOUD_PROJECT",
            "GOOGLE_APPLICATION_CREDENTIALS",
        }
    }
    code = (
        "from software_factory.agent import app as app_a, root_agent as a; "
        "from software_factory import app as app_b, root_agent as b; "
        "assert a is b; "
        "assert app_a is app_b; "
        "assert app_a.name == 'software_factory'; "
        "assert app_a.root_agent is a; "
        "assert app_a.context_cache_config is not None; "
        "print(a.name)"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "software_factory_coordinator"


def test_cli_help_and_check_subcommands() -> None:
    help_res = subprocess.run(
        ["uv", "run", "factory", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_res.returncode == 0, help_res.stderr
    assert "Software Factory CLI" in help_res.stdout
    assert "check" in help_res.stdout
    assert "warmup" in help_res.stdout
    assert "dry-run" in help_res.stdout
    assert "run" in help_res.stdout

    check_res = subprocess.run(
        ["uv", "run", "factory", "check"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert check_res.returncode == 0, check_res.stderr
    assert "Software Factory Offline Check" in check_res.stdout
    assert "software_factory_coordinator" in check_res.stdout
    assert "managed_agent_env:" in check_res.stdout
    assert "github_repo:" in check_res.stdout


def test_cli_warmup_subcommand(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.setattr(cli, "load_config", lambda: FactoryConfig(project="demo-proj", workspaces_dir=tmp_path))

    async def fake_warmup(cfg: FactoryConfig) -> str:
        return "env_warm_999"

    monkeypatch.setattr(cli, "warmup_team_lead_environment", fake_warmup)
    rc = cli.main(["warmup"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "env_warm_999" in out
    assert "managed_agent_env.json" in out


def test_cli_dry_run_github_and_atlassian_subcommands(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    gh_calls: list[dict[str, str]] = []

    def fake_gh(*, repo: str = "", issue_ref: str = "") -> dict[str, object]:
        gh_calls.append({"repo": repo, "issue_ref": issue_ref})
        return {
            "ok": True,
            "kind": "issue",
            "number": 1,
            "title": "Sample issue",
            "url": "https://github.com/acme/app/issues/1",
            "labels": ["enhancement"],
        }

    monkeypatch.setattr(cli, "dry_run_github", fake_gh)
    rc_gh = cli.main(["dry-run", "github", "--issue", "https://github.com/acme/app/issues/1"])
    assert rc_gh == 0
    assert gh_calls == [{"repo": "acme/app", "issue_ref": "https://github.com/acme/app/issues/1"}]
    assert "GitHub Dry-Run OK" in capsys.readouterr().out

    atl_calls: list[dict[str, str]] = []

    async def fake_atl(cfg: FactoryConfig, *, issue_key: str = "", site_url: str = "") -> dict[str, object]:
        atl_calls.append({"issue_key": issue_key, "site_url": site_url})
        return {
            "ok": True,
            "url": "https://mcp.atlassian.com/v2/mcp",
            "auth_scheme": "Bearer",
            "tool_count": 26,
            "tool": "getJiraIssue",
            "response_preview": '{"key": "PROJ-42"}',
        }

    monkeypatch.setattr(cli, "load_config", lambda: FactoryConfig(atlassian_mcp_url="https://mcp.atlassian.com/v2/mcp", atlassian_mcp_token="tok"))
    monkeypatch.setattr(cli, "dry_run_atlassian", fake_atl)
    rc_atl = cli.main(["dry-run", "atlassian", "--issue", "https://acme.atlassian.net/browse/PROJ-42"])
    assert rc_atl == 0
    assert atl_calls == [{"issue_key": "PROJ-42", "site_url": "https://acme.atlassian.net"}]
    assert "Atlassian Dry-Run OK" in capsys.readouterr().out

    # Unsupported provider fails cleanly with argparse exit code 2.
    with pytest.raises(SystemExit) as exc_unknown:
        cli.main(["dry-run", "unknown"])
    assert exc_unknown.value.code == 2


def test_cli_run_requires_issue_and_repo_and_delegates(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("GITHUB_REPO", raising=False)

    # Missing --issue fails with argparse exit code 2.
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["run"])
    assert exc_info.value.code == 2

    # --task is no longer a supported argument.
    with pytest.raises(SystemExit) as exc_task:
        cli.main(["run", "--task", "something"])
    assert exc_task.value.code == 2

    # Numeric --issue without --repo or GITHUB_REPO fails with exit code 2.
    with pytest.raises(SystemExit) as exc_repo:
        cli.main(["run", "--issue", "42"])
    assert exc_repo.value.code == 2

    captured_prompts: list[str] = []

    async def fake_execute_run(prompt: str) -> str:
        captured_prompts.append(prompt)
        return "Completed run."

    monkeypatch.setattr(cli, "_execute_run", fake_execute_run)
    rc = cli.main(["run", "--issue", "42", "--repo", "acme/app", "--ticket-id", "gh-42"])
    assert rc == 0
    assert len(captured_prompts) == 1
    assert "GitHub Repo: acme/app" in captured_prompts[0]
    assert "GitHub Issue: 42" in captured_prompts[0]
    assert "Ticket ID: gh-42" in captured_prompts[0]
    assert "Completed run." in capsys.readouterr().out

    # Full GitHub issue URL infers both repo and default issue-<num> ticket ID.
    rc_url = cli.main(["run", "--issue", "https://github.com/geshan/sw-factory-sample-app-items-py/issues/7"])
    assert rc_url == 0
    assert len(captured_prompts) == 2
    assert "GitHub Repo: geshan/sw-factory-sample-app-items-py" in captured_prompts[1]
    assert "GitHub Issue: https://github.com/geshan/sw-factory-sample-app-items-py/issues/7" in captured_prompts[1]
    assert "Ticket ID: issue-7" in captured_prompts[1]
    assert "Ticket Source: github" in captured_prompts[1]


def test_cli_run_jira_issue_validation_and_delegation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_prompts: list[str] = []

    async def fake_execute_run(prompt: str) -> str:
        captured_prompts.append(prompt)
        return ""

    monkeypatch.setattr(cli, "_execute_run", fake_execute_run)

    # --issue and --jira-issue are mutually exclusive.
    with pytest.raises(SystemExit) as exc_both:
        cli.main(["run", "--issue", "1", "--jira-issue", "PROJ-42", "--repo", "acme/app"])
    assert exc_both.value.code == 2

    # Fails cleanly if Atlassian MCP is not configured.
    monkeypatch.setattr(cli, "load_config", lambda: FactoryConfig())
    with pytest.raises(SystemExit) as exc_no_mcp:
        cli.main(["run", "--jira-issue", "https://acme.atlassian.net/browse/PROJ-42", "--repo", "acme/app"])
    assert exc_no_mcp.value.code == 2

    # Fails cleanly if Atlassian MCP URL is set without auth credentials.
    monkeypatch.setattr(
        cli,
        "load_config",
        lambda: FactoryConfig(atlassian_mcp_url="https://mcp.atlassian.com/v2/mcp"),
    )
    with pytest.raises(SystemExit) as exc_no_auth:
        cli.main(["run", "--jira-issue", "https://acme.atlassian.net/browse/PROJ-42", "--repo", "acme/app"])
    assert exc_no_auth.value.code == 2

    # With Atlassian MCP URL + auth configured, rejects unparseable Jira input without --ticket-id.
    monkeypatch.setattr(
        cli,
        "load_config",
        lambda: FactoryConfig(
            atlassian_mcp_url="https://mcp.atlassian.com/v2/mcp",
            atlassian_mcp_token="svc-token",
        ),
    )
    with pytest.raises(SystemExit) as exc_bad_url:
        cli.main(["run", "--jira-issue", "https://acme.atlassian.net/projects", "--repo", "acme/app"])
    assert exc_bad_url.value.code == 2

    # Rejects missing --repo when GITHUB_REPO is unset.
    with pytest.raises(SystemExit) as exc_no_repo:
        cli.main(["run", "--jira-issue", "https://acme.atlassian.net/browse/PROJ-42"])
    assert exc_no_repo.value.code == 2

    # Supports Jira browse URL, board selectedIssue URL, and plain Jira key.
    rc1 = cli.main(["run", "--jira-issue", "https://acme.atlassian.net/browse/PROJ-42", "--repo", "acme/app"])
    assert rc1 == 0
    assert "GitHub Repo: acme/app" in captured_prompts[0]
    assert "Jira Issue: https://acme.atlassian.net/browse/PROJ-42" in captured_prompts[0]
    assert "Jira Issue Key: PROJ-42" in captured_prompts[0]
    assert "Jira Site (cloudId): https://acme.atlassian.net" in captured_prompts[0]
    assert "Ticket ID: PROJ-42" in captured_prompts[0]
    assert "Ticket Source: jira" in captured_prompts[0]

    rc2 = cli.main(
        [
            "run",
            "--jira-issue",
            "https://acme.atlassian.net/jira/software/projects/PROJ/boards/1?selectedIssue=PROJ-77",
            "--repo",
            "acme/app",
        ]
    )
    assert rc2 == 0
    assert "Jira Issue Key: PROJ-77" in captured_prompts[1]
    assert "Ticket ID: PROJ-77" in captured_prompts[1]

    rc3 = cli.main(["run", "--jira-issue", "eng-9", "--repo", "acme/app"])
    assert rc3 == 0
    assert "Jira Issue Key: ENG-9" in captured_prompts[2]
    assert "Ticket ID: ENG-9" in captured_prompts[2]


@pytest.mark.anyio
async def test_cli_execute_run_streams_live_progress(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from google.adk.events import Event
    from google.genai.types import Content, FunctionCall, FunctionResponse, Part

    class _FakeSessionService:
        async def create_session(self, **kwargs):
            return type("S", (), {"id": "sess-1"})()

    class _FakeRunner:
        def __init__(self, **kwargs) -> None:
            self.session_service = _FakeSessionService()

        async def run_async(self, **kwargs):
            yield Event(
                invocation_id="i1",
                author="software_factory_coordinator",
                content=Content(
                    role="model",
                    parts=[Part(function_call=FunctionCall(name="prepare_workspace", args={"repo": "geshan/sw-factory-sample-app-items-py"}))],
                ),
            )
            yield Event(
                invocation_id="i1",
                author="software_factory_coordinator",
                content=Content(
                    role="user",
                    parts=[
                        Part(
                            function_response=FunctionResponse(
                                name="prepare_workspace",
                                response={"ok": True, "branch": "factory/issue-1", "stack": "python"},
                            )
                        )
                    ],
                ),
            )
            yield Event(
                invocation_id="i1",
                author="software_engineer",
                partial=True,
                content=Content(role="model", parts=[Part(text="Done ")]),
            )
            yield Event(
                invocation_id="i1",
                author="software_engineer",
                partial=True,
                content=Content(role="model", parts=[Part(text="working.")]),
            )
            yield Event(
                invocation_id="i1",
                author="software_engineer",
                partial=False,
                content=Content(role="model", parts=[Part(text="Done working.")]),
            )

    monkeypatch.setattr(cli, "InMemoryRunner", _FakeRunner)
    result = await cli._execute_run("GitHub Repo: geshan/sw-factory-sample-app-items-py\nGitHub Issue: 1")
    out = capsys.readouterr().out
    assert result == ""
    assert "Starting Software Factory run..." in out
    assert "[software_factory_coordinator] -> prepare_workspace(repo='geshan/sw-factory-sample-app-items-py')" in out
    assert "[software_factory_coordinator] <- prepare_workspace: ok=True, branch=factory/issue-1, stack=python" in out
    assert out.count("Done working.") == 1
