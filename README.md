# Software Factory PoC (Google ADK + Antigravity SDK)

A proof-of-concept multi-agent software factory built with **Google ADK (`>=2.17.1`)**, the local **Google Antigravity Python SDK (`google-antigravity`)**, **Vertex AI Gemini models**, and **`uv`**.

Given a GitHub Issue, a Jira ticket (via optional Atlassian MCP), or a plain-text task, the factory plans a technical specification, implements code and unit tests inside an isolated git worktree or cloned repository, gates quality through a fresh-session read-only QA review loop, and opens a Draft Pull Request when QA passes.

## Four-Agent Hybrid Architecture (No A2A)

The factory keeps strictly one agent per file and coordinates everything in-process (no A2A protocol):

1. **Coordinator (`sw_factory/software_factory/agent.py`)**: Root ADK `LlmAgent` (`root_agent`, default `gemini-4-hydrogen`). Fetches tickets (`gh` CLI or optional Atlassian MCP), prepares an isolated workspace, and hands off to `factory_pipeline` (`SequentialAgent` + `LoopAgent(max_iterations=3)`) as a `sub_agent` so all stage events stream live in ADK Web UI and CLI; `factory_pipeline`'s `after_agent_callback` opens a Draft PR only when `qa_verdict == "PASS"`.
2. **Team Lead (`sw_factory/software_factory/agents/team_lead.py`)**: ADK `ManagedAgent` (`google.adk.agents.ManagedAgent`, default `antigravity-preview-05-2026` on Vertex AI `global` with `environment={"type": "remote"}`). Turns the ticket, repository summary, and detected stack into a crisp technical specification and acceptance criteria.
3. **Software Engineer (`sw_factory/software_factory/agents/software_engineer.py`)**: ADK `BaseAgent` wrapping local `google.antigravity.Agent` (`LocalAgentConfig`, default `gemini-4-hydrogen`). Implements features and unit tests in the target workspace, runs `uv run pytest` or `npm test`, and fixes QA feedback on retries. Uses a workspace-scoped PoC permission shortcut (`policy.allow_all()` + `policy.workspace_only`).
4. **QA Engineer (`sw_factory/software_factory/agents/qa_engineer.py`)**: ADK `BaseAgent` wrapping a **fresh** local `google.antigravity.Agent` session (zero shared context with SWE) with read-only SDK policies (`policy.deny("edit_file")` and `policy.deny("create_file")`). Inspects `git diff`, checks spec adherence and qualitative test thoroughness, runs tests, and returns `VERDICT: PASS` (escalating to exit the loop) or `VERDICT: FAIL`.

If QA does not pass within `LoopAgent(max_iterations=3)` (1 initial build plus up to 2 remediation loops), the factory escalates the QA report to the user and does not open a PR.

## Prerequisites

- **`uv`** (with Python `>=3.11`)
- **Google Cloud ADC** with Vertex AI enabled (`GOOGLE_GENAI_USE_VERTEXAI=TRUE`, `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION=global`, `gcloud auth application-default login` if not running in Cloud Shell; no `GEMINI_API_KEY` required)
- **`gh` CLI** (`gh auth login`) for GitHub Issues, external repo cloning, and Draft PRs
- **Optional `agy` CLI** for interactive Antigravity CLI demos (see `CODELAB.md` for `agy --dangerously-skip-permissions` guidance)
- **Optional Atlassian/Jira MCP** (`JIRA_URL`, `JIRA_USERNAME`, `JIRA_API_TOKEN`, or `ATLASSIAN_MCP_URL`)

## Quickstart

```bash
# 1. Install dependencies from uv.lock
uv sync

# 2. Configure environment variables (set GOOGLE_CLOUD_PROJECT)
cp .env.example .env

# 3. Verify config, tools, gh CLI, and offline agent wiring
uv run factory check

# 4. Run the test suite (sw_factory/tests + sample_apps/items/tests)
uv run pytest

# 5. Or run only the factory tests
uv run pytest sw_factory/tests

# 6. Launch ADK Web UI or CLI
uv run adk web sw_factory
uv run adk run sw_factory/software_factory

# 7. Or run directly via the factory CLI (streams live progress; add --verbose for SDK logs)
uv run factory run --task "Add priority filtering to GET /items" --target sample_apps/items
uv run factory run --issue 1 --repo <owner/repo> --target sample_apps/items
```

## Sample Apps

Bundled demo target apps live under `sample_apps/`:

- **[`sample_apps/items/`](sample_apps/items/README.md)**: In-memory FastAPI JSON API (`service.py`, `main.py`, `tests/test_app.py`) with its own standalone run and test instructions in [`sample_apps/items/README.md`](sample_apps/items/README.md).
- **Scoped execution**: When targeting `sample_apps/items` (the default for `uv run factory run`) or any subdirectory inside a repository, the factory isolates the repository summary, Antigravity SDK `workspace_only` policies, git diffs/commits, and `pytest` command (`uv run pytest <worktree>/sample_apps/items/tests`) strictly to that subdirectory so factory code and root factory tests are never pulled in.

## Workshop Guide

Follow **[`CODELAB.md`](CODELAB.md)** for the full step-by-step Google Cloud Shell workshop, including pre-clone architecture walkthrough, PoC permission shortcuts, `sample_apps/items/` Issue-to-Draft-PR demo, and external Python/Node.js repository workflows.
