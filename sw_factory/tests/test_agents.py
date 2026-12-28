from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from google.adk.agents import LlmAgent, LoopAgent, ManagedAgent, SequentialAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.agents.run_config import RunConfig, StreamingMode
from google.adk.events import Event
from google.adk.models.base_llm import BaseLlm
from google.adk.runners import InMemoryRunner
from google.adk.sessions import InMemorySessionService
from google.adk.tools.mcp_tool import McpToolset
from google.antigravity import LocalAgentConfig, types as agy_types
from google.antigravity.hooks.policy import Decision
from google.genai.types import Content, Part

from software_factory.agent import _publish_draft_pr_if_passed, build_root_agent
from software_factory.agents import (
    QaEngineerAgent,
    SoftwareEngineerAgent,
    build_team_lead_agent,
    parse_qa_verdict,
)
from software_factory.config import FactoryConfig
from software_factory.tools import create_draft_pr


class _FakeResponse:
    def __init__(self, text: str) -> None:
        self._text = text

    async def text(self) -> str:
        return self._text


class _FakeAntigravityAgent:
    def __init__(self, config: LocalAgentConfig, response_text: str, recorder: list[dict[str, Any]]) -> None:
        self.config = config
        self._response_text = response_text
        self._recorder = recorder

    async def __aenter__(self) -> _FakeAntigravityAgent:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None

    async def chat(self, prompt: str) -> _FakeResponse:
        self._recorder.append({"instance": self, "config": self.config, "prompt": prompt})
        return _FakeResponse(self._response_text)


def _init_git_repo(repo_dir: Path) -> Path:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", "main", str(repo_dir)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo_dir), "config", "user.name", "Test"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo_dir), "config", "user.email", "test@example.com"], check=True, capture_output=True)
    (repo_dir / "app.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo_dir), "add", "-A"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo_dir), "commit", "-m", "init"], check=True, capture_output=True)
    return repo_dir


async def _make_invocation_context(
    agent: Any,
    state: dict[str, Any],
    invocation_id: str = "inv-1",
    events: list[Event] | None = None,
) -> InvocationContext:
    session_service = InMemorySessionService()
    session = await session_service.create_session(app_name="test", user_id="user", state=state)
    if events:
        session.events.extend(events)
    return InvocationContext(
        session_service=session_service,
        invocation_id=invocation_id,
        agent=agent,
        session=session,
    )


@pytest.mark.anyio
async def test_team_lead_managed_agent_and_after_callback_scoping() -> None:
    cfg = FactoryConfig(project="demo-proj")
    team_lead = build_team_lead_agent(cfg)
    assert isinstance(team_lead, ManagedAgent)
    assert team_lead.name == "team_lead"
    assert team_lead.agent_id == "antigravity-preview-05-2026"
    assert team_lead.environment == {"type": "remote"}

    # Instruction callable formats stack, test command, and scope guidance.
    ro_ctx_inv = await _make_invocation_context(
        team_lead,
        {
            "ticket_summary": "Add GET /stats",
            "repo_summary": "Stack: python",
            "stack": "python",
            "test_command": "uv run pytest /tmp/ws/sample_apps/items/tests",
            "scope_subdir": "sample_apps/items",
            "workspace_path": "/tmp/ws",
            "scoped_workspace_path": "/tmp/ws/sample_apps/items",
        },
    )
    rendered = team_lead.instruction(ReadonlyContext(ro_ctx_inv))
    assert "Add GET /stats" in rendered
    assert "uv run pytest /tmp/ws/sample_apps/items/tests" in rendered
    assert "sample_apps/items/" in rendered

    # Callback captures only latest non-partial, non-thought team_lead text in current invocation_id.
    events = [
        Event(
            invocation_id="inv-old",
            author="team_lead",
            content=Content(role="model", parts=[Part(text="OLD SPEC")]),
        ),
        Event(
            invocation_id="inv-current",
            author="other_agent",
            content=Content(role="model", parts=[Part(text="OTHER AGENT")]),
        ),
        Event(
            invocation_id="inv-current",
            author="team_lead",
            partial=True,
            content=Content(role="model", parts=[Part(text="PARTIAL CHUNK")]),
        ),
        Event(
            invocation_id="inv-current",
            author="team_lead",
            content=Content(role="model", parts=[Part(text="internal thought", thought=True), Part(text="FINAL SPEC")]),
        ),
    ]
    ctx = await _make_invocation_context(
        team_lead,
        {"tech_spec": "stale spec"},
        invocation_id="inv-current",
        events=events,
    )
    cb_ctx = CallbackContext(ctx)
    team_lead.after_agent_callback(cb_ctx)
    assert cb_ctx.state["tech_spec"] == "FINAL SPEC"

    # If current invocation emitted no non-partial team_lead text, stale tech_spec is cleared.
    empty_ctx = await _make_invocation_context(
        team_lead,
        {"tech_spec": "stale spec"},
        invocation_id="inv-empty",
        events=events,
    )
    empty_cb_ctx = CallbackContext(empty_ctx)
    team_lead.after_agent_callback(empty_cb_ctx)
    assert empty_cb_ctx.state["tech_spec"] == ""


@pytest.mark.anyio
async def test_swe_fails_closed_without_sdk_when_missing_state() -> None:
    calls: list[dict[str, Any]] = []
    swe = SoftwareEngineerAgent(
        name="software_engineer",
        config=FactoryConfig(),
        agent_factory=lambda cfg: _FakeAntigravityAgent(cfg, "done", calls),
    )

    ctx = await _make_invocation_context(swe, {"tech_spec": "", "workspace_path": ""})
    events = [ev async for ev in swe.run_async(ctx)]
    assert len(events) == 1
    assert calls == []
    delta = events[0].actions.state_delta
    assert delta["loop_iteration"] == 1
    assert delta["swe_summary"] == ""
    assert "missing required state" in delta["swe_error"]


@pytest.mark.anyio
async def test_swe_configures_local_agent_policies_and_workspace(tmp_path: Path) -> None:
    ws = _init_git_repo(tmp_path / "ws")
    scoped_ws = ws / "sample_apps" / "items"
    scoped_ws.mkdir(parents=True)
    calls: list[dict[str, Any]] = []
    swe = SoftwareEngineerAgent(
        name="software_engineer",
        config=FactoryConfig(project="my-proj", location="global", antigravity_model="gemini-4-hydrogen"),
        agent_factory=lambda cfg: _FakeAntigravityAgent(cfg, "Implemented feature + tests.", calls),
    )

    ctx = await _make_invocation_context(
        swe,
        {
            "tech_spec": "Add /items/{id} DELETE",
            "workspace_path": str(ws),
            "scoped_workspace_path": str(scoped_ws),
            "stack": "python",
            "test_command": f"uv run pytest {scoped_ws / 'tests'}",
            "scope_subdir": "sample_apps/items",
            "qa_feedback": "Fix 404 edge case",
            "loop_iteration": 1,
        },
    )
    events = [ev async for ev in swe.run_async(ctx)]
    assert len(events) == 2
    assert "Starting iteration 2" in events[0].content.parts[0].text
    assert len(calls) == 1

    agy_cfg: LocalAgentConfig = calls[0]["config"]
    assert agy_cfg.vertex is True
    assert agy_cfg.project == "my-proj"
    assert agy_cfg.location == "global"
    assert agy_cfg.model == "gemini-4-hydrogen"
    assert agy_cfg.workspaces == [str(scoped_ws.resolve())]

    policy_names = {(p.tool, p.decision, p.name) for p in agy_cfg.policies or []}
    assert ("*", Decision.APPROVE, "allow_all") in policy_names
    assert ("edit_file", Decision.DENY, "workspace_only") in policy_names
    assert ("create_file", Decision.DENY, "workspace_only") in policy_names
    assert ("view_file", Decision.DENY, "workspace_only") in policy_names

    assert "Fix 404 edge case" in calls[0]["prompt"]
    assert events[-1].actions.state_delta == {
        "loop_iteration": 2,
        "swe_summary": "Implemented feature + tests.",
        "swe_error": "",
    }


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("All checks good.\nVERDICT: PASS", "PASS"),
        ("Initial thought VERDICT: PASS\nWait, missing test.\nVERDICT: FAIL", "FAIL"),
        ("No explicit verdict line here", "FAIL"),
        ("", "FAIL"),
        ("VERDICT: UNKNOWN", "FAIL"),
    ],
)
def test_parse_qa_verdict_is_strict(text: str, expected: str) -> None:
    assert parse_qa_verdict(text) == expected


@pytest.mark.anyio
async def test_qa_fails_closed_when_spec_missing_or_swe_errored(tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []
    qa = QaEngineerAgent(
        name="qa_engineer",
        config=FactoryConfig(),
        agent_factory=lambda cfg: _FakeAntigravityAgent(cfg, "VERDICT: PASS", calls),
    )

    ctx = await _make_invocation_context(
        qa,
        {"tech_spec": "Spec", "workspace_path": str(tmp_path), "swe_error": "boom"},
    )
    events = [ev async for ev in qa.run_async(ctx)]
    assert len(events) == 1
    assert calls == []
    assert events[0].actions.escalate is False
    assert events[0].actions.state_delta["qa_verdict"] == "FAIL"
    assert "SWE error: boom" in events[0].actions.state_delta["qa_feedback"]


@pytest.mark.anyio
async def test_qa_uses_fresh_read_only_session_per_run(tmp_path: Path) -> None:
    ws = _init_git_repo(tmp_path / "qa_ws")
    scoped_ws = ws / "sample_apps" / "items"
    scoped_ws.mkdir(parents=True)
    (ws / "root_factory.py").write_text("SECRET = 1\n", encoding="utf-8")
    (scoped_ws / "app.py").write_text("x = 2\n", encoding="utf-8")

    calls: list[dict[str, Any]] = []
    qa = QaEngineerAgent(
        name="qa_engineer",
        config=FactoryConfig(project="p1"),
        agent_factory=lambda cfg: _FakeAntigravityAgent(cfg, "Looks great.\nVERDICT: PASS", calls),
    )

    ctx1 = await _make_invocation_context(
        qa,
        {
            "tech_spec": "Update x to 2",
            "workspace_path": str(ws),
            "scoped_workspace_path": str(scoped_ws),
            "scope_subdir": "sample_apps/items",
            "base_ref": "main",
            "stack": "python",
            "test_command": f"uv run pytest {scoped_ws / 'tests'}",
            "swe_summary": "Updated app.py",
        },
        invocation_id="inv-1",
    )
    ctx2 = await _make_invocation_context(
        qa,
        {
            "tech_spec": "Update x to 2",
            "workspace_path": str(ws),
            "scoped_workspace_path": str(scoped_ws),
            "scope_subdir": "sample_apps/items",
            "base_ref": "main",
            "stack": "python",
            "test_command": f"uv run pytest {scoped_ws / 'tests'}",
            "swe_summary": "Updated app.py",
        },
        invocation_id="inv-2",
    )

    ev1 = [ev async for ev in qa.run_async(ctx1)][-1]
    ev2 = [ev async for ev in qa.run_async(ctx2)][-1]

    assert len(calls) == 2
    assert calls[0]["instance"] is not calls[1]["instance"]
    assert calls[0]["config"].conversation_id is None
    assert calls[1]["config"].conversation_id is None
    assert calls[0]["config"].workspaces == [str(scoped_ws.resolve())]

    policies = calls[0]["config"].policies or []
    assert any(p.tool == "edit_file" and p.decision == Decision.DENY and p.name == "" for p in policies)
    assert any(p.tool == "create_file" and p.decision == Decision.DENY and p.name == "" for p in policies)
    assert any(p.tool == "*" and p.decision == Decision.APPROVE and p.name == "allow_all" for p in policies)
    assert any(p.name == "workspace_only" for p in policies)
    assert "x = 2" in calls[0]["prompt"]
    assert "root_factory.py" not in calls[0]["prompt"]

    assert ev1.actions.escalate is True
    assert ev1.actions.state_delta["qa_verdict"] == "PASS"
    assert ev2.actions.escalate is True


@pytest.mark.anyio
async def test_loop_agent_exits_early_on_pass(tmp_path: Path) -> None:
    ws = _init_git_repo(tmp_path / "loop_pass")
    swe_calls: list[dict[str, Any]] = []
    qa_calls: list[dict[str, Any]] = []
    qa_verdicts = iter(["Missing edge case\nVERDICT: FAIL", "All tests pass\nVERDICT: PASS"])

    swe = SoftwareEngineerAgent(
        name="software_engineer",
        config=FactoryConfig(),
        agent_factory=lambda cfg: _FakeAntigravityAgent(cfg, "SWE attempt", swe_calls),
    )
    qa = QaEngineerAgent(
        name="qa_engineer",
        config=FactoryConfig(),
        agent_factory=lambda cfg: _FakeAntigravityAgent(cfg, next(qa_verdicts), qa_calls),
    )
    loop = LoopAgent(name="swe_qa_loop", sub_agents=[swe, qa], max_iterations=3)

    runner = InMemoryRunner(agent=loop, app_name="test_loop")
    session = await runner.session_service.create_session(
        app_name="test_loop",
        user_id="u1",
        state={
            "tech_spec": "Implement endpoint",
            "workspace_path": str(ws),
            "base_ref": "main",
            "stack": "python",
            "test_command": "uv run pytest",
            "loop_iteration": 0,
        },
    )

    events = [
        ev
        async for ev in runner.run_async(
            user_id="u1",
            session_id=session.id,
            new_message=Content(role="user", parts=[Part(text="run loop")]),
        )
    ]
    updated = await runner.session_service.get_session(app_name="test_loop", user_id="u1", session_id=session.id)
    assert updated is not None
    assert len(swe_calls) == 2
    assert len(qa_calls) == 2
    assert updated.state["loop_iteration"] == 2
    assert updated.state["qa_verdict"] == "PASS"
    assert any(ev.actions.escalate for ev in events)


@pytest.mark.anyio
async def test_loop_agent_caps_at_three_iterations_on_repeated_fail_and_blocks_pr(tmp_path: Path) -> None:
    ws = _init_git_repo(tmp_path / "loop_fail")
    swe_calls: list[dict[str, Any]] = []
    qa_calls: list[dict[str, Any]] = []

    swe = SoftwareEngineerAgent(
        name="software_engineer",
        config=FactoryConfig(),
        agent_factory=lambda cfg: _FakeAntigravityAgent(cfg, "Attempted fix", swe_calls),
    )
    qa = QaEngineerAgent(
        name="qa_engineer",
        config=FactoryConfig(),
        agent_factory=lambda cfg: _FakeAntigravityAgent(cfg, "Tests still failing.\nVERDICT: FAIL", qa_calls),
    )
    loop = LoopAgent(name="swe_qa_loop", sub_agents=[swe, qa], max_iterations=3)

    runner = InMemoryRunner(agent=loop, app_name="test_loop_fail")
    session = await runner.session_service.create_session(
        app_name="test_loop_fail",
        user_id="u1",
        state={
            "tech_spec": "Implement endpoint",
            "workspace_path": str(ws),
            "base_ref": "main",
            "stack": "python",
            "test_command": "uv run pytest",
            "loop_iteration": 0,
        },
    )

    events = [
        ev
        async for ev in runner.run_async(
            user_id="u1",
            session_id=session.id,
            new_message=Content(role="user", parts=[Part(text="run loop")]),
        )
    ]
    updated = await runner.session_service.get_session(app_name="test_loop_fail", user_id="u1", session_id=session.id)
    assert updated is not None
    assert len(swe_calls) == 3
    assert len(qa_calls) == 3
    assert updated.state["loop_iteration"] == 3
    assert updated.state["qa_verdict"] == "FAIL"
    assert not any(ev.actions.escalate for ev in events)

    pr_result = create_draft_pr(
        title="Should be blocked",
        body="Blocked by QA",
        workspace_path=str(ws),
        tool_context=SimpleNamespace(state=updated.state),
    )
    assert pr_result == {"ok": False, "error": "QA verdict is not PASS"}


def test_build_root_agent_structure_and_optional_mcp() -> None:
    plain_root = build_root_agent(FactoryConfig())
    assert isinstance(plain_root, LlmAgent)
    assert plain_root.name == "software_factory_coordinator"
    assert plain_root.model == "gemini-4-hydrogen"
    assert not any(isinstance(t, McpToolset) for t in plain_root.tools)

    assert len(plain_root.sub_agents) == 1
    pipeline = plain_root.sub_agents[0]
    assert isinstance(pipeline, SequentialAgent)
    assert pipeline.name == "factory_pipeline"
    assert pipeline.after_agent_callback is _publish_draft_pr_if_passed
    assert [a.name for a in pipeline.sub_agents] == ["team_lead", "swe_qa_loop"]
    qa_loop = pipeline.sub_agents[1]
    assert isinstance(qa_loop, LoopAgent)
    assert qa_loop.max_iterations == 3
    assert [a.name for a in qa_loop.sub_agents] == ["software_engineer", "qa_engineer"]

    mcp_root = build_root_agent(FactoryConfig(atlassian_mcp_url="https://mcp.example.com/sse"))
    assert any(isinstance(t, McpToolset) for t in mcp_root.tools)


@pytest.mark.anyio
async def test_swe_streams_tool_calls_and_sse_chunks(tmp_path: Path) -> None:
    ws = _init_git_repo(tmp_path / "stream_ws")

    class _StreamingFakeResponse:
        @property
        def chunks(self):
            async def _gen():
                yield agy_types.ToolCall(name="edit_file", args={"path": "sample_apps/items/main.py"})
                yield agy_types.ToolCall(name="run_command", args={"CommandLine": "uv run pytest"})
                yield agy_types.Text(step_index=1, text="Implemented ")
                yield agy_types.Text(step_index=1, text="and tested.")

            return _gen()

        async def text(self) -> str:
            return "Implemented and tested."

    class _StreamingFakeAgent:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            return None

        async def chat(self, prompt: str) -> _StreamingFakeResponse:
            return _StreamingFakeResponse()

    swe = SoftwareEngineerAgent(
        name="software_engineer",
        config=FactoryConfig(),
        agent_factory=lambda cfg: _StreamingFakeAgent(),
    )
    ctx = await _make_invocation_context(
        swe,
        {"tech_spec": "Add filter", "workspace_path": str(ws), "stack": "python", "test_command": "uv run pytest"},
    )
    ctx.run_config = RunConfig(streaming_mode=StreamingMode.SSE)
    events = [ev async for ev in swe.run_async(ctx)]

    texts = [ev.content.parts[0].text for ev in events if ev.content and ev.content.parts]
    assert any("[tool] edit_file: sample_apps/items/main.py" in t for t in texts)
    assert any("[tool] run_command: uv run pytest" in t for t in texts)
    assert [ev.content.parts[0].text for ev in events if ev.partial] == ["Implemented ", "and tested."]
    assert events[-1].partial is not True
    assert events[-1].actions.state_delta["swe_summary"] == "Implemented and tested."


def test_publish_draft_pr_callback_gates_on_qa_verdict(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    called: list[dict[str, Any]] = []

    def fake_create_draft_pr(**kwargs: Any) -> dict[str, Any]:
        called.append(kwargs)
        return {"ok": True, "url": "https://github.com/acme/repo/pull/7", "branch": "factory/task-1", "draft": True}

    monkeypatch.setattr("software_factory.agent.create_draft_pr", fake_create_draft_pr)

    fail_ctx = SimpleNamespace(
        state={
            "qa_verdict": "FAIL",
            "qa_feedback": "Missing test case",
            "workspace_path": str(tmp_path),
            "branch": "factory/task-1",
            "ticket_id": "task-1",
        }
    )
    fail_content = _publish_draft_pr_if_passed(fail_ctx)
    assert called == []
    assert "No Draft PR was opened" in fail_content.parts[0].text
    assert fail_ctx.state["pr_result"]["ok"] is False

    pass_ctx = SimpleNamespace(
        state={
            "qa_verdict": "PASS",
            "qa_feedback": "VERDICT: PASS",
            "swe_summary": "Added priority filter",
            "workspace_path": str(tmp_path),
            "branch": "factory/task-1",
            "ticket_id": "task-1",
            "ticket_summary": "Add priority filtering",
        }
    )
    pass_content = _publish_draft_pr_if_passed(pass_ctx)
    assert len(called) == 1
    assert "https://github.com/acme/repo/pull/7" in pass_content.parts[0].text
    assert pass_ctx.state["pr_result"]["ok"] is True
