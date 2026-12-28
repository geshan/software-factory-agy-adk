from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from software_factory import cli


REPO_ROOT = Path(__file__).resolve().parent.parent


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
        "from software_factory.agent import root_agent as a; "
        "from software_factory import root_agent as b; "
        "assert a is b; "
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
    assert "sample_app" in check_res.stdout


def test_cli_run_requires_task_or_issue_and_delegates(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["run"])
    assert exc_info.value.code == 2

    captured_prompts: list[str] = []

    async def fake_execute_run(prompt: str) -> str:
        captured_prompts.append(prompt)
        return "Completed local run."

    monkeypatch.setattr(cli, "_execute_run", fake_execute_run)
    rc = cli.main(
        ["run", "--task", "Add health check", "--issue", "42", "--repo", "acme/app", "--ticket-id", "gh-42"]
    )
    assert rc == 0
    assert len(captured_prompts) == 1
    assert "Ticket ID: gh-42" in captured_prompts[0]
    assert "GitHub Repo: acme/app" in captured_prompts[0]
    assert "GitHub Issue: 42" in captured_prompts[0]
    assert "Task: Add health check" in captured_prompts[0]
    assert "Completed local run." in capsys.readouterr().out
