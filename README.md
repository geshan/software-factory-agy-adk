# Basic Software Factory (Google ADK + Antigravity SDK)

A basic multi-agent software factory built with **Google ADK (`>=2.17.1`)**, the local **Google Antigravity Python SDK (`google-antigravity`)**, **Vertex AI Gemini models**, and **`uv`**.

Given a GitHub Issue (or a Jira ticket via optional Atlassian MCP) targeting a GitHub repository, the factory clones the repo into `.factory_workspaces/repos/`, plans a technical specification, implements code and unit tests on a dedicated `factory/<ticket-id>-<YYYYMMDDHHMMSSmmm>` branch, gates quality through a fresh-session read-only QA review loop, and opens a Draft Pull Request when QA passes.

## Four-Agent Hybrid Architecture

The factory keeps strictly one agent per file and coordinates everything in-process:

1. **Coordinator (`sw_factory/software_factory/agent.py`)**: Root ADK `LlmAgent` (`root_agent`, default `gemini-4-hydrogen`). Fetches issues (`gh` CLI or optional Atlassian MCP), clones or refreshes the target GitHub repository, and hands off to `factory_pipeline` (`SequentialAgent` + `LoopAgent(max_iterations=3)`) as a `sub_agent` so all stage events stream live in ADK Web UI and CLI; `factory_pipeline`'s `after_agent_callback` opens a Draft PR only when `qa_verdict == "PASS"`.
2. **Team Lead (`sw_factory/software_factory/agents/team_lead.py`)**: ADK `ManagedAgent` (`google.adk.agents.ManagedAgent`, default `antigravity-preview-05-2026` on Vertex AI `global` with `environment={"type": "remote"}`). Turns the issue, repository summary, and detected stack into a crisp technical specification and acceptance criteria.
3. **Software Engineer (`sw_factory/software_factory/agents/software_engineer.py`)**: ADK `BaseAgent` wrapping local `google.antigravity.Agent` (`LocalAgentConfig`, default `gemini-4-hydrogen`). Implements features and unit tests in the cloned repo, runs `uv run pytest` or `npm test`, and fixes QA feedback on retries. Uses a workspace-scoped PoC permission shortcut (`policy.allow_all()` + `policy.workspace_only`).
4. **QA Engineer (`sw_factory/software_factory/agents/qa_engineer.py`)**: ADK `BaseAgent` wrapping a **fresh** local `google.antigravity.Agent` session (zero shared context with SWE) with read-only SDK policies (`policy.deny("edit_file")` and `policy.deny("create_file")`). Inspects `git diff`, checks spec adherence and qualitative test thoroughness, runs tests, and returns `VERDICT: PASS` (escalating to exit the loop) or `VERDICT: FAIL`.

If QA does not pass within `LoopAgent(max_iterations=3)` (1 initial build plus up to 2 remediation loops), the factory escalates the QA report to the user and does not open a PR.

## Prerequisites

- **`uv`** (with Python `>=3.11`)
- **Google Cloud ADC** with Vertex AI enabled (`GOOGLE_GENAI_USE_VERTEXAI=TRUE`, `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION=global`, `gcloud auth application-default login` if not running in Cloud Shell; no `GEMINI_API_KEY` required)
- **`gh` CLI** (`gh auth login`) for GitHub Issues, repo cloning, and Draft PRs
- **Optional Atlassian v2 Remote MCP** (`ATLASSIAN_MCP_URL=https://mcp.atlassian.com/v2/mcp` plus `ATLASSIAN_MCP_TOKEN`, or `JIRA_USERNAME` + `JIRA_API_TOKEN` + optional `JIRA_URL`)

## Quickstart

```bash
# 1. Install dependencies from uv.lock
uv sync

# 2. Configure environment variables (set GOOGLE_CLOUD_PROJECT and optional GITHUB_REPO)
cp .env.example .env

# 3. Verify config, tools, gh CLI, and offline agent wiring (optional: live GET dry-runs & Team Lead warmup)
uv run factory check
uv run factory dry-run github
uv run factory dry-run atlassian
uv run factory warmup

# 4. Run the factory unit test suite
uv run pytest

# 5. Launch ADK Web UI or interactive ADK CLI
uv run adk web sw_factory
uv run adk run sw_factory/software_factory

# 6. Or run directly via the factory CLI against a GitHub issue or Jira ticket (streams live progress; add --verbose for SDK logs)
uv run factory run --repo <owner/repo> --issue 1
uv run factory run --issue https://github.com/<owner>/<repo>/issues/1
uv run factory run --repo <owner/repo> --jira-issue https://<your-domain>.atlassian.net/browse/PROJ-42
```

## Sample Target Repository

Use **[sw-factory-sample-app-items-py](https://github.com/geshan/sw-factory-sample-app-items-py)** (a standalone FastAPI + pytest sample app) as the default Python target repo for workshop demos: fork it under your GitHub account, create an issue on your fork, and point `uv run factory run` or `adk web sw_factory` at your fork.

### Example issue

You can run this:

```bash
uv run factory run --issue https://github.com/geshan/sw-factory-sample-app-items-py/issues/1
```

## Workshop Guide

Follow **[`codelab/CODELAB.md`](codelab/CODELAB.md)** for the full step-by-step Google Cloud Shell workshop, including pre-clone architecture walkthrough, Python (`sw-factory-sample-app-items-py`) Issue-to-Draft-PR walkthrough, and Node.js repository walkthroughs.
