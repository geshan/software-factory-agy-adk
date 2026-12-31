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
from software_factory.agents.team_lead import warmup_team_lead_environment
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

    # Instruction callable formats stack, test command, and workspace path.
    ro_ctx_inv = await _make_invocation_context(
        team_lead,
        {
            "ticket_summary": "Add GET /stats",
            "repo_summary": "Stack: python",
            "stack": "python",
            "test_command": "uv run pytest",
            "workspace_path": "/tmp/ws",
        },
    )
    rendered = team_lead.instruction(ReadonlyContext(ro_ctx_inv))
    assert "Add GET /stats" in rendered
    assert "uv run pytest" in rendered
    assert "/tmp/ws" in rendered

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
async def test_warmup_team_lead_environment_caches_and_reuses_env_id(tmp_path: Path) -> None:
    created_calls: list[dict[str, Any]] = []

    class _FakeInteractions:
        async def create(self, **kwargs: Any):
            created_calls.append(kwargs)

            async def _gen():
                yield SimpleNamespace(interaction=SimpleNamespace(environment_id="env_prewarmed_42"))

            return _gen()

    class _FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.aio = SimpleNamespace(interactions=_FakeInteractions())

    cfg = FactoryConfig(project="demo-proj", workspaces_dir=tmp_path)
    env_id = await warmup_team_lead_environment(cfg, client_factory=lambda **kw: _FakeClient(**kw))
    assert env_id == "env_prewarmed_42"
    assert len(created_calls) == 1
    assert created_calls[0]["agent"] == cfg.managed_agent_id
    assert created_calls[0]["environment"] == {"type": "remote"}

    team_lead = build_team_lead_agent(cfg)
    assert team_lead.environment == "env_prewarmed_42"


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
            "branch": "factory/issue-1-20261229201903123",
            "stack": "python",
            "test_command": "uv run pytest",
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
    assert agy_cfg.workspaces == [str(ws.resolve())]

    policy_names = {(p.tool, p.decision, p.name) for p in agy_cfg.policies or []}
    assert ("*", Decision.APPROVE, "allow_all") in policy_names
    assert ("edit_file", Decision.DENY, "workspace_only") in policy_names
    assert ("create_file", Decision.DENY, "workspace_only") in policy_names
    assert ("view_file", Decision.DENY, "workspace_only") in policy_names

    assert "Fix 404 edge case" in calls[0]["prompt"]
    assert "factory/issue-1-20261229201903123" in calls[0]["prompt"]
    assert "README.md" in calls[0]["prompt"]
    assert "README.md" in agy_cfg.system_instructions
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
    (ws / "app.py").write_text("x = 2\n", encoding="utf-8")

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
            "base_ref": "main",
            "stack": "python",
            "test_command": "uv run pytest",
            "swe_summary": "Updated app.py",
        },
        invocation_id="inv-1",
    )
    ctx2 = await _make_invocation_context(
        qa,
        {
            "tech_spec": "Update x to 2",
            "workspace_path": str(ws),
            "base_ref": "main",
            "stack": "python",
            "test_command": "uv run pytest",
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
    assert calls[0]["config"].workspaces == [str(ws.resolve())]

    policies = calls[0]["config"].policies or []
    assert any(p.tool == "edit_file" and p.decision == Decision.DENY and p.name == "" for p in policies)
    assert any(p.tool == "create_file" and p.decision == Decision.DENY and p.name == "" for p in policies)
    assert any(p.tool == "*" and p.decision == Decision.APPROVE and p.name == "allow_all" for p in policies)
    assert any(p.name == "workspace_only" for p in policies)
    assert "x = 2" in calls[0]["prompt"]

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

    url_only_root = build_root_agent(FactoryConfig(atlassian_mcp_url="https://mcp.atlassian.com/v2/mcp"))
    assert not any(isinstance(t, McpToolset) for t in url_only_root.tools)

    mcp_root = build_root_agent(
        FactoryConfig(atlassian_mcp_url="https://mcp.atlassian.com/v2/mcp", atlassian_mcp_token="svc-tok")
    )
    assert any(isinstance(t, McpToolset) for t in mcp_root.tools)


@pytest.mark.anyio
async def test_swe_streams_tool_calls_and_sse_chunks(tmp_path: Path) -> None:
    ws = _init_git_repo(tmp_path / "stream_ws")

    class _StreamingFakeResponse:
        @property
        def chunks(self):
            async def _gen():
                yield agy_types.ToolCall(name="edit_file", args={"path": "items/main.py"})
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
    assert any("[tool] edit_file: items/main.py" in t for t in texts)
    assert any("[tool] run_command: uv run pytest" in t for t in texts)
    assert [ev.content.parts[0].text for ev in events if ev.partial] == ["Implemented ", "and tested."]
    assert events[-1].partial is not True
    assert events[-1].actions.state_delta["swe_summary"] == "Implemented and tested."


@pytest.mark.anyio
async def test_swe_update_ticket_after_pr_github_and_jira(monkeypatch: pytest.MonkeyPatch) -> None:
    gh_calls: list[dict[str, Any]] = []

    def fake_comment_on_github_issue(*, issue_ref: str, pr_url: str, repo: str = "") -> dict[str, Any]:
        gh_calls.append({"issue_ref": issue_ref, "pr_url": pr_url, "repo": repo})
        return {"ok": True, "source": "github", "issue_ref": issue_ref, "pr_url": pr_url}

    monkeypatch.setattr(
        "software_factory.agents.software_engineer.comment_on_github_issue",
        fake_comment_on_github_issue,
    )

    # 1. GitHub issue -> only comments PR link via gh helper, does not launch Antigravity SDK
    sdk_calls: list[dict[str, Any]] = []
    swe_gh = SoftwareEngineerAgent(
        name="software_engineer",
        config=FactoryConfig(),
        agent_factory=lambda cfg: _FakeAntigravityAgent(cfg, "should not run", sdk_calls),
    )
    gh_res = await swe_gh.update_ticket_after_pr(
        state={
            "ticket_source": "github",
            "github_issue_ref": "https://github.com/acme/repo/issues/3",
            "github_issue_repo": "acme/repo",
        },
        pr_url="https://github.com/acme/repo/pull/10",
    )
    assert gh_res["ok"] is True
    assert gh_res["source"] == "github"
    assert sdk_calls == []
    assert gh_calls == [
        {
            "issue_ref": "https://github.com/acme/repo/issues/3",
            "pr_url": "https://github.com/acme/repo/pull/10",
            "repo": "acme/repo",
        }
    ]

    # 2. Jira ticket without Atlassian MCP configured -> skipped gracefully
    jira_skip = await swe_gh.update_ticket_after_pr(
        state={"ticket_source": "jira", "jira_issue_key": "PROJ-42"},
        pr_url="https://github.com/acme/repo/pull/10",
    )
    assert jira_skip["ok"] is False
    assert jira_skip["skipped"] is True
    assert jira_skip["source"] == "jira"
    assert sdk_calls == []

    # 3. Jira ticket with Bearer auth on Atlassian v2 remote MCP -> moves to In Progress/next status + comments PR link
    jira_http_calls: list[dict[str, Any]] = []
    swe_jira_http = SoftwareEngineerAgent(
        name="software_engineer",
        config=FactoryConfig(
            project="demo-proj",
            atlassian_mcp_url="https://mcp.atlassian.com/v2/mcp",
            atlassian_mcp_token="svc-token-xyz",
        ),
        agent_factory=lambda cfg: _FakeAntigravityAgent(
            cfg, "Moved PROJ-42 to In Progress and posted PR link.", jira_http_calls
        ),
    )
    jira_res = await swe_jira_http.update_ticket_after_pr(
        state={
            "ticket_source": "jira",
            "jira_issue_key": "PROJ-42",
            "jira_site_url": "https://acme.atlassian.net",
        },
        pr_url="https://github.com/acme/repo/pull/10",
    )
    assert jira_res["ok"] is True
    assert jira_res["source"] == "jira"
    assert jira_res["issue_key"] == "PROJ-42"
    assert len(jira_http_calls) == 1
    agy_cfg: LocalAgentConfig = jira_http_calls[0]["config"]
    assert len(agy_cfg.mcp_servers or []) == 1
    assert isinstance(agy_cfg.mcp_servers[0], agy_types.McpStreamableHttpServer)
    assert agy_cfg.mcp_servers[0].url == "https://mcp.atlassian.com/v2/mcp"
    assert agy_cfg.mcp_servers[0].headers == {"Authorization": "Bearer svc-token-xyz"}
    policy_summary = {(p.tool, p.decision) for p in agy_cfg.policies or []}
    assert ("*", Decision.DENY) in policy_summary
    assert ("atlassian/*", Decision.APPROVE) in policy_summary
    prompt = jira_http_calls[0]["prompt"]
    assert "PROJ-42" in prompt
    assert "https://acme.atlassian.net" in prompt
    assert "In Progress" in prompt
    assert "https://github.com/acme/repo/pull/10" in prompt

    # 4. Jira ticket with Basic auth API token on Atlassian v2 remote MCP -> configures Basic header
    jira_basic_calls: list[dict[str, Any]] = []
    swe_jira_basic = SoftwareEngineerAgent(
        name="software_engineer",
        config=FactoryConfig(
            atlassian_mcp_url="https://mcp.atlassian.com/v2/mcp",
            jira_url="https://acme.atlassian.net",
            jira_username="dev@example.com",
            jira_api_token="secret-token",
        ),
        agent_factory=lambda cfg: _FakeAntigravityAgent(cfg, "Updated PROJ-99.", jira_basic_calls),
    )
    basic_res = await swe_jira_basic.update_ticket_after_pr(
        state={"ticket_source": "jira", "jira_issue_key": "PROJ-99"},
        pr_url="https://github.com/acme/repo/pull/11",
    )
    assert basic_res["ok"] is True
    assert len(jira_basic_calls) == 1
    basic_srv = jira_basic_calls[0]["config"].mcp_servers[0]
    assert isinstance(basic_srv, agy_types.McpStreamableHttpServer)
    assert basic_srv.url == "https://mcp.atlassian.com/v2/mcp"
    assert basic_srv.headers["Authorization"].startswith("Basic ")
    assert "https://acme.atlassian.net" in jira_basic_calls[0]["prompt"]


@pytest.mark.anyio
async def test_publish_draft_pr_callback_gates_on_qa_verdict_and_updates_ticket(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    called: list[dict[str, Any]] = []
    gh_comments: list[dict[str, Any]] = []

    def fake_create_draft_pr(**kwargs: Any) -> dict[str, Any]:
        called.append(kwargs)
        return {"ok": True, "url": "https://github.com/acme/repo/pull/7", "branch": "factory/issue-1", "draft": True}

    def fake_comment_on_github_issue(*, issue_ref: str, pr_url: str, repo: str = "") -> dict[str, Any]:
        gh_comments.append({"issue_ref": issue_ref, "pr_url": pr_url, "repo": repo})
        return {"ok": True, "source": "github", "issue_ref": issue_ref, "pr_url": pr_url}

    monkeypatch.setattr("software_factory.agent.create_draft_pr", fake_create_draft_pr)
    monkeypatch.setattr(
        "software_factory.agents.software_engineer.comment_on_github_issue",
        fake_comment_on_github_issue,
    )

    fail_ctx = SimpleNamespace(
        state={
            "qa_verdict": "FAIL",
            "qa_feedback": "Missing test case",
            "workspace_path": str(tmp_path),
            "branch": "factory/issue-1",
            "ticket_id": "issue-1",
            "ticket_source": "github",
            "github_issue_ref": "https://github.com/acme/repo/issues/1",
        }
    )
    fail_content = await _publish_draft_pr_if_passed(fail_ctx)
    assert called == []
    assert gh_comments == []
    assert "No Draft PR was opened" in fail_content.parts[0].text
    assert fail_ctx.state["pr_result"]["ok"] is False

    # GitHub issue PASS -> opens Draft PR and comments PR link on issue
    pass_gh_ctx = SimpleNamespace(
        state={
            "qa_verdict": "PASS",
            "qa_feedback": "VERDICT: PASS",
            "swe_summary": "Added priority filter",
            "workspace_path": str(tmp_path),
            "branch": "factory/issue-1",
            "ticket_id": "issue-1",
            "ticket_source": "github",
            "github_issue_ref": "https://github.com/acme/repo/issues/1",
            "github_issue_repo": "acme/repo",
            "ticket_summary": "Add priority filtering",
        }
    )
    pass_gh_content = await _publish_draft_pr_if_passed(pass_gh_ctx)
    assert len(called) == 1
    assert len(gh_comments) == 1
    assert gh_comments[0]["pr_url"] == "https://github.com/acme/repo/pull/7"
    assert "https://github.com/acme/repo/pull/7" in pass_gh_content.parts[0].text
    assert "GitHub issue commented" in pass_gh_content.parts[0].text
    assert pass_gh_ctx.state["pr_result"]["ok"] is True
    assert pass_gh_ctx.state["ticket_update_result"]["ok"] is True

    # Jira ticket PASS -> resolves pipeline's SoftwareEngineerAgent and updates Jira via MCP
    jira_calls: list[dict[str, Any]] = []
    root = build_root_agent(
        FactoryConfig(atlassian_mcp_url="https://mcp.atlassian.com/v2/mcp", atlassian_mcp_token="svc-tok"),
        swe_agent_factory=lambda cfg: _FakeAntigravityAgent(
            cfg, "Moved PROJ-42 to In Progress and commented PR link.", jira_calls
        ),
        include_mcp=False,
    )
    pipeline = root.sub_agents[0]
    pass_jira_ctx = SimpleNamespace(
        _invocation_context=SimpleNamespace(agent=pipeline),
        state={
            "qa_verdict": "PASS",
            "qa_feedback": "VERDICT: PASS",
            "swe_summary": "Implemented Jira feature",
            "workspace_path": str(tmp_path),
            "branch": "factory/proj-42",
            "ticket_id": "PROJ-42",
            "ticket_source": "jira",
            "jira_issue_key": "PROJ-42",
            "ticket_summary": "Implement Jira feature",
        },
    )
    pass_jira_content = await _publish_draft_pr_if_passed(pass_jira_ctx)
    assert len(jira_calls) == 1
    assert "PROJ-42" in jira_calls[0]["prompt"]
    assert "https://github.com/acme/repo/pull/7" in jira_calls[0]["prompt"]
    assert "Jira ticket PROJ-42 updated" in pass_jira_content.parts[0].text
    assert pass_jira_ctx.state["ticket_update_result"]["ok"] is True
