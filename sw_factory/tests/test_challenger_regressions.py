from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from software_factory.tools import get_git_diff, prepare_workspace


def _git(repo: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def _init_remote_seed(tmp_path: Path) -> tuple[Path, Path]:
    seed = tmp_path / "seed"
    seed.mkdir()
    subprocess.run(["git", "init", "-b", "main", str(seed)], check=True, capture_output=True)
    _git(seed, "config", "user.name", "Test User")
    _git(seed, "config", "user.email", "test@example.com")
    (seed / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    _git(seed, "add", "-A")
    _git(seed, "commit", "-m", "initial")

    bare_dir = tmp_path / "org"
    bare_dir.mkdir()
    bare = bare_dir / "demo-app.git"
    subprocess.run(["git", "clone", "--bare", str(seed), str(bare)], check=True, capture_output=True)
    return seed, bare


def test_prepare_workspace_remote_repo_resets_conflicting_dirty_tracked_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Dirty tracked modifications from a prior run must not break checkout when upstream advances."""
    seed, bare = _init_remote_seed(tmp_path)
    monkeypatch.setenv("FACTORY_WORKSPACES_DIR", str(tmp_path / "ws"))

    first = prepare_workspace(target=f"file://{bare}", ticket_id="t1")
    assert first["ok"] is True
    (Path(first["workspace_path"]) / "app.py").write_text("VALUE = 999\n", encoding="utf-8")

    (seed / "app.py").write_text("VALUE = 2\n", encoding="utf-8")
    _git(seed, "add", "app.py")
    _git(seed, "commit", "-m", "upstream update")
    _git(seed, "push", str(bare), "main")

    second = prepare_workspace(target=f"file://{bare}", ticket_id="t2")
    assert second["ok"] is True, second
    ws2 = Path(second["workspace_path"])
    assert (ws2 / "app.py").read_text(encoding="utf-8") == "VALUE = 2\n"
    assert get_git_diff(ws2, base_ref=second["base_ref"]) == "No git changes detected."


def test_prepare_workspace_remote_repo_cleans_untracked_files_across_tickets(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Untracked files left by a prior failed ticket must not leak into a new ticket."""
    _, bare = _init_remote_seed(tmp_path)
    monkeypatch.setenv("FACTORY_WORKSPACES_DIR", str(tmp_path / "ws"))

    first = prepare_workspace(target=f"file://{bare}", ticket_id="t1")
    assert first["ok"] is True
    (Path(first["workspace_path"]) / "leftover_from_t1.py").write_text("STALE = True\n", encoding="utf-8")

    second = prepare_workspace(target=f"file://{bare}", ticket_id="t2")
    assert second["ok"] is True, second
    ws2 = Path(second["workspace_path"])
    assert not (ws2 / "leftover_from_t1.py").exists()
    assert get_git_diff(ws2, base_ref=second["base_ref"]) == "No git changes detected."
