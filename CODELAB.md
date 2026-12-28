# Software Factory Codelab: Google ADK + Antigravity SDK in Google Cloud Shell

In this hands-on workshop, you will run a 4-agent **Software Factory** proof of concept using **Google ADK (`>=2.17.1`)**, the local **Google Antigravity Python SDK (`google-antigravity`)**, **Vertex AI Gemini models**, and **`uv`** inside Google Cloud Shell.

By the end of the lab, you will:

1. Understand the 4-agent hybrid architecture (`LlmAgent`, `ManagedAgent`, and two local `google-antigravity` `BaseAgent` workers) and why no A2A protocol is needed.
2. Run the factory against the bundled `sample_apps/items/` FastAPI service from a GitHub Issue through to a Draft Pull Request.
3. Run the factory against external Python (`uv`/`pytest`) and Node.js (`package.json`/`npm test`) repositories cloned into `.factory_workspaces/repos/`.

## Workshop Prerequisites

Before starting, ensure you have:

- A **Google Cloud Project** with the **Vertex AI API** (`aiplatform.googleapis.com`) enabled and billing active.
- Access to **Google Cloud Shell** (or a local terminal with `gcloud`, `git`, `python >= 3.11`, and `gh` installed).
- A **GitHub account** to fork the repository, create a sample issue, and inspect a Draft Pull Request.
- Optional: **Node.js and `npm`** if you want to run Walkthrough B against a Node.js target repository.
- Optional: **Atlassian/Jira credentials** (`JIRA_URL`, `JIRA_USERNAME`, `JIRA_API_TOKEN`) or an `ATLASSIAN_MCP_URL` endpoint if you want to test Jira MCP ticket fetching.

## 1. Project Structure & Architecture (Read Before Cloning)

Review the repository structure and agent design before cloning the codebase so every file and runtime boundary makes sense as you run the lab.

### Repository Layout

```text
software-factory-agy-adk/
├── pyproject.toml                   # uv project definition, ADK + Antigravity deps, `factory` CLI script
├── uv.lock                          # Locked dependency graph for reproducible `uv sync`
├── .env.example                     # Template for Vertex AI ADC, model IDs, workspace dir, and Jira MCP
├── README.md                        # Quickstart and architecture overview
├── CODELAB.md                       # This Cloud Shell workshop guide
├── sample_apps/
│   └── items/                       # Bundled FastAPI + in-memory JSON service (no external DB)
│       ├── README.md                # Standalone instructions to run and test `items`
│       ├── service.py               # Pure-Python item/task domain logic
│       ├── main.py                  # FastAPI endpoints: GET /health, GET/POST /items, PATCH /items/{id}
│       └── tests/test_app.py        # pytest + FastAPI TestClient suite
├── sw_factory/                      # Software Factory codebase and test suite (segregated from sample_apps)
│   ├── software_factory/            # Four-agent hybrid implementation (strictly 1 agent per file)
│   │   ├── __init__.py              # Exports `agent` and `root_agent` for `adk web sw_factory` / `adk run`
│   │   ├── config.py                # FactoryConfig, .env loading, Jira MCP mode, safe slug helpers
│   │   ├── tools.py                 # Stack detection, git worktrees/clones, diffing, gh CLI & Jira MCP
│   │   ├── cli.py                   # `factory` CLI (`check` and `run` subcommands)
│   │   ├── agent.py                 # Agent 1: Root ADK LlmAgent + SequentialAgent + LoopAgent(3)
│   │   └── agents/
│   │       ├── team_lead.py         # Agent 2: ADK ManagedAgent (tech spec & acceptance criteria)
│   │       ├── software_engineer.py # Agent 3: ADK BaseAgent wrapping local Antigravity Agent
│   │       └── qa_engineer.py       # Agent 4: ADK BaseAgent wrapping fresh read-only Antigravity Agent
│   └── tests/                       # Unit & orchestration tests for config, tools, agents, and CLI
└── .factory_workspaces/             # Gitignored runtime workspaces created during runs
    ├── worktrees/<ticket-id>/       # Isolated git worktrees for monorepo `sample_apps/items/` runs
    └── repos/<repo-slug>/           # Cloned external Python or Node.js repositories
```

### Orchestration Flow (`SequentialAgent` + `LoopAgent(max_iterations=3)`)

This PoC intentionally avoids the Agent2Agent (A2A) network protocol. Instead, ADK coordinates all four agents in-process:

```text
User / CLI / adk web
        |
        v
[1. software_factory_coordinator (LlmAgent in agent.py)]
  - Calls fetch_github_issue (or Atlassian MCP) if a ticket reference is given
  - Calls prepare_workspace (creates worktree or clones external repo, detects stack)
  - Transfers to factory_pipeline (sub_agent, streaming live events)
        |
        v
[SequentialAgent: factory_pipeline]
  |
  +-> [2. team_lead (ManagedAgent in team_lead.py)]
  |     Writes crisp technical specification & acceptance criteria into state["tech_spec"]
  |
  +-> [LoopAgent: swe_qa_loop (max_iterations=3)]
        |
        +-> [3. software_engineer (BaseAgent -> local Antigravity Agent)]
        |     Implements feature + unit tests in workspace, runs pytest or npm test
        |
        +-> [4. qa_engineer (BaseAgent -> fresh read-only Antigravity Agent)]
              Inspects git diff, verifies spec + test thoroughness, runs tests
              - On VERDICT: PASS -> sets escalate=True, exits LoopAgent early
              - On VERDICT: FAIL -> returns feedback for next SWE retry (max 2 retries)
        |
        v
[factory_pipeline after_agent_callback (_publish_draft_pr_if_passed)]:
  - If state["qa_verdict"] == "PASS": calls create_draft_pr (`gh pr create --draft`)
  - If still FAIL after 3 iterations: escalates QA findings to the human (NO PR opened)
```

### Why QA Runs in a Fresh Read-Only Session

The **QA Engineer** (`sw_factory/software_factory/agents/qa_engineer.py`) has two deliberate safeguards:

1. **Fresh Antigravity Session**: Every QA run instantiates a brand-new `google.antigravity.Agent` with no shared `conversation_id` from the Software Engineer. Sharing SWE's conversation history would bias QA into accepting SWE's assumptions ("grading its own homework").
2. **SDK-Level Read-Only Policy**: QA configures `policy.deny("edit_file")` and `policy.deny("create_file")` on top of workspace containment. QA can read files, inspect `git diff`, and execute test commands (`uv run pytest` or `npm test`), while the SDK blocks it from editing application code or weakening tests to force a passing build.

## 2. PoC Permission Shortcuts (Important Security Notes)

This workshop uses two explicit permission shortcuts to keep Cloud Shell demos fast and frictionless. **Do not copy these shortcuts unchanged into production environments.**

### Shortcut 1: `policy.allow_all()` in `software_engineer.py` and `qa_engineer.py`

Both `sw_factory/software_factory/agents/software_engineer.py` and `sw_factory/software_factory/agents/qa_engineer.py` build `LocalAgentConfig` with:

- **SWE**: `policies=[policy.allow_all(), *policy.workspace_only([workspace])]`
- **QA**: `policies=[policy.allow_all(), policy.deny("edit_file"), policy.deny("create_file"), *policy.workspace_only([workspace])]`

Why this works for the PoC and how Antigravity enforces safety:

- **Workspace containment stays active**: Passing `*policy.workspace_only([workspace])` keeps `localharness` workspace containment enabled so file operations remain scoped to the isolated worktree or cloned repo directory.
- **Policy precedence keeps QA read-only**: Antigravity evaluates policies in strict precedence order (`Specific Deny > Specific Ask > Specific Allow > Wildcard Deny > Wildcard Ask > Wildcard Allow`). That is why `policy.deny("edit_file")` and `policy.deny("create_file")` still block file writes in QA even when `policy.allow_all()` is present.
- **Production upgrade**: Replace `policy.allow_all()` with an explicit allowlist of approved tools/commands and configure `RunCommandConfig(enable_sandbox=True)` for shell command execution. Both agent files mark this with a `# shortcut:` comment.

### Shortcut 2: `agy --dangerously-skip-permissions` (Optional `agy` CLI)

If you also invoke the standalone Antigravity CLI (`agy`) during Cloud Shell exploration or scripted demos, passing:

```bash
agy --dangerously-skip-permissions
```

bypasses interactive confirmation prompts for file edits and shell commands.

- **When to use it**: Only inside an ephemeral, sandboxed workshop environment like Google Cloud Shell where you want unattended CLI demos.
- **Interactive alternative**: Outside demos, run `agy` **without** `--dangerously-skip-permissions` so you review and confirm each sensitive action interactively.

## 3. Google Cloud Shell Setup

Open **Google Cloud Shell** in your browser (`https://shell.cloud.google.com`) and complete the following steps.

### Step 3.1: Fork the Repository on GitHub

Walkthrough A creates a GitHub Issue and opens a Draft PR on your own repository so you do not need write access to upstream.

1. Open the repository on GitHub and click **Fork** to create `https://github.com/<YOUR_GITHUB_USERNAME>/software-factory-agy-adk`.
2. Note your fork slug (`<YOUR_GITHUB_USERNAME>/software-factory-agy-adk`) for the commands below.

### Step 3.2: Check or Install `uv`

In Cloud Shell, verify whether `uv` is installed:

```bash
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh
```

If you just installed `uv`, reload your shell PATH (for example `source "$HOME/.local/bin/env"` or open a new Cloud Shell tab) and confirm:

```bash
uv --version
```

### Step 3.3: Clone Your Fork and Sync Dependencies

Clone your fork and install the locked Python environment with `uv sync`:

```bash
git clone https://github.com/<YOUR_GITHUB_USERNAME>/software-factory-agy-adk.git
cd software-factory-agy-adk
uv sync
```

`uv sync` installs `google-adk`, `google-antigravity`, `fastapi`, `pydantic`, `python-dotenv`, `pytest`, and `httpx` into a project-local `.venv/`.

### Step 3.4: Configure `.env` and Vertex AI ADC

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

Set your active Google Cloud project and verify Vertex AI is enabled:

```bash
export GOOGLE_CLOUD_PROJECT=$(gcloud config get-value project)
echo "Using project: $GOOGLE_CLOUD_PROJECT"
gcloud services enable aiplatform.googleapis.com --project="$GOOGLE_CLOUD_PROJECT"
```

Open `.env` and set `GOOGLE_CLOUD_PROJECT` (plus optional `GITHUB_REPO`):

```dotenv
GOOGLE_GENAI_USE_VERTEXAI=TRUE
GOOGLE_CLOUD_PROJECT=<your-gcp-project-id>
GOOGLE_CLOUD_LOCATION=global

FACTORY_MODEL=gemini-4-hydrogen
ANTIGRAVITY_MODEL=gemini-4-hydrogen
MANAGED_AGENT_ID=antigravity-preview-05-2026

FACTORY_WORKSPACES_DIR=.factory_workspaces
GITHUB_REPO=<YOUR_GITHUB_USERNAME>/software-factory-agy-adk
```

Notice that **no `GEMINI_API_KEY` is required**. Everything authenticates through Vertex AI Application Default Credentials (ADC) with `GOOGLE_CLOUD_LOCATION=global`.

Verify ADC is active (if running outside Cloud Shell or if ADC is missing, run `gcloud auth application-default login`):

```bash
gcloud auth application-default print-access-token > /dev/null 2>&1 || gcloud auth application-default login
```

### Step 3.5: Authenticate the GitHub CLI (`gh`)

Verify `gh` is installed and logged in so the factory can read GitHub Issues, clone external repos, and create Draft PRs:

```bash
gh auth status || gh auth login
```

If prompted by `gh auth login`, choose **GitHub.com**, **HTTPS**, and authenticate via browser or token.

### Step 3.6: Optional Atlassian/Jira MCP Configuration

If you want to fetch tickets from Jira, add either set of variables to `.env`:

- **Local stdio MCP server (`uvx mcp-atlassian`)**:
  ```dotenv
  JIRA_URL=https://your-domain.atlassian.net
  JIRA_USERNAME=you@example.com
  JIRA_API_TOKEN=your-atlassian-api-token
  ```
- **Remote Streamable HTTP MCP endpoint**:
  ```dotenv
  ATLASSIAN_MCP_URL=https://your-atlassian-mcp-endpoint/mcp
  ```

When these variables are unset, Jira MCP stays disabled and the factory works cleanly with GitHub Issues and plain-text tasks.

### Step 3.7: Verify the Installation Offline

Run the built-in checks and test suite before calling live models:

```bash
uv run factory --help
uv run factory check
uv run pytest
```

Confirm all tests in `sw_factory/tests/` and `sample_apps/items/tests/` pass and `uv run factory check` reports your config, stack tools, `gh` status, and `root_agent` wiring.

## 4. Walkthrough A: Monorepo `sample_apps/items/` (GitHub Issue to Draft PR)

In this walkthrough, you will add a real feature to the bundled `sample_apps/items/` FastAPI service starting from a GitHub Issue on your fork (see [`sample_apps/items/README.md`](sample_apps/items/README.md) to run and test the API standalone). When targeting `sample_apps/items`, the factory automatically scopes the repository summary, Antigravity SDK `workspace_only` policies, git diffs, commits, and `pytest` command strictly to `sample_apps/items/` so factory code and root factory tests are never pulled in.

### Step 4.1: Create a Sample GitHub Issue on Your Fork

Create an issue in your fork describing a small, testable feature for `sample_apps/items/`:

```bash
gh issue create \
  --repo <YOUR_GITHUB_USERNAME>/software-factory-agy-adk \
  --title "Add priority filtering and item summary endpoint to sample_apps/items" \
  --body "Enhance sample_apps/items/service.py and sample_apps/items/main.py with:
1. Optional query parameter \`priority\` on GET /items (valid values: low, medium, high; return 422 on invalid priority if validated, or filter cleanly).
2. DELETE /items/{item_id} endpoint returning 204 (or 404 when not found).
3. GET /items/summary endpoint returning counts by status (open, done) and priority.
4. Add unit and FastAPI TestClient tests in sample_apps/items/tests/test_app.py covering all new behaviors and edge cases."
```

Note the issue number printed by `gh issue create` (for example, `#1`).

### Step 4.2: Run the Factory (CLI or ADK Web UI)

You can run Walkthrough A using either the `factory` CLI or the ADK Web UI.

#### Option 1: Run via `factory` CLI

```bash
uv run factory run \
  --issue 1 \
  --repo <YOUR_GITHUB_USERNAME>/software-factory-agy-adk \
  --target sample_apps/items
```

#### Option 2: Run via ADK Web UI (`adk web`)

1. Start the ADK Web server in Cloud Shell:
   ```bash
   uv run adk web sw_factory --host 0.0.0.0 --port 8000
   ```
2. Click **Web Preview** in Cloud Shell and select **Preview on port 8000**.
3. Select `software_factory` from the agent dropdown.
4. Send a prompt such as:
   ```text
   Implement GitHub issue #1 from <YOUR_GITHUB_USERNAME>/software-factory-agy-adk in sample_apps/items and open a Draft PR if QA passes.
   ```

(For an interactive terminal chat without the web UI, you can also run `uv run adk run sw_factory/software_factory`.)

### Step 4.3: Watch the Team Lead -> SWE -> QA Loop

As the pipeline executes, observe the sequence of events:

1. **Workspace preparation**: `prepare_workspace` creates an isolated git worktree at `.factory_workspaces/worktrees/issue-1/` on branch `factory/issue-1`, scopes to `sample_apps/items/`, and sets `stack="python"` with `test_command="uv run pytest <worktree>/sample_apps/items/tests"` (running only the `items` test suite).
2. **Team Lead (`ManagedAgent`)**: Produces a structured technical specification and acceptance criteria saved to `tech_spec`.
3. **Software Engineer (`google.antigravity.Agent`)**: Scoped by `policy.workspace_only` to `sample_apps/items/`, edits `service.py`, `main.py`, and `tests/test_app.py` inside the worktree, then runs the scoped `pytest` command.
4. **QA Engineer (fresh read-only `google.antigravity.Agent`)**: Reads only the `sample_apps/items/` diff via `get_git_diff`, checks spec adherence and test thoroughness, and runs the scoped `pytest` command.
   - If QA returns `VERDICT: FAIL`, the `LoopAgent` passes `qa_feedback` back to SWE for up to 2 remediation attempts (`max_iterations=3`).
   - If QA returns `VERDICT: PASS`, QA emits `escalate=True` to exit the loop early, and `factory_pipeline`'s `after_agent_callback` opens the Draft PR.

### Step 4.4: Inspect the Resulting Draft PR and Worktree

List and inspect the Draft PR created on your fork:

```bash
gh pr list --repo <YOUR_GITHUB_USERNAME>/software-factory-agy-adk
gh pr view <PR_NUMBER> --repo <YOUR_GITHUB_USERNAME>/software-factory-agy-adk
```

Inspect the isolated git worktree locally:

```bash
git worktree list
git -C .factory_workspaces/worktrees/issue-1 status
```

If QA fails after all 3 loop iterations, no Draft PR is opened and the factory prints the final QA findings so you can review what failed.

## 5. Walkthrough B: External Python & Node.js Repositories

The same factory works against external repositories cloned into `.factory_workspaces/repos/<repo-slug>/`.

### How Automatic Stack Detection Works

In `sw_factory/software_factory/tools.py`, `detect_stack(workspace_path)` inspects the target repository root:

- **Python**: Finds `pyproject.toml`, `requirements.txt`, or `*.py` files -> sets `stack="python"` and `test_command="uv run pytest"`.
- **Node.js**: Finds `package.json` -> sets `stack="nodejs"` and `test_command="npm test"`.

Team Lead, Software Engineer, and QA Engineer read `stack` and `test_command` from session state so their specs, code changes, test files, and test commands automatically adapt to Python or Node.js.

### Step 5.1: Run Against an External Python Repository

Pick a small Python repository you own (or fork one under your GitHub account) that uses `pytest`:

```bash
uv run factory run \
  --target <YOUR_GITHUB_USERNAME>/<python-repo> \
  --repo <YOUR_GITHUB_USERNAME>/<python-repo> \
  --issue <ISSUE_NUMBER>
```

Or run with a plain-text task instead of a GitHub Issue:

```bash
uv run factory run \
  --target <YOUR_GITHUB_USERNAME>/<python-repo> \
  --task "Add a CLI --version flag and unit test covering it" \
  --ticket-id py-version-flag
```

`prepare_workspace` clones the repository into `.factory_workspaces/repos/<repo-slug>/` (or fetches updates if already cloned), creates branch `factory/<ticket-id>`, runs the Team Lead -> SWE -> QA loop with `uv run pytest`, and opens a Draft PR on `origin` if QA passes.

### Step 5.2: Run Against an External Node.js Repository

First confirm Node.js and `npm` are available in Cloud Shell:

```bash
node --version && npm --version
```

Run the factory against a Node.js repository you own (with a `package.json` `"test"` script):

```bash
uv run factory run \
  --target <YOUR_GITHUB_USERNAME>/<node-repo> \
  --task "Add input validation to the health endpoint and cover it in npm test" \
  --ticket-id node-health-validation
```

Or from a GitHub Issue on that repository:

```bash
uv run factory run \
  --repo <YOUR_GITHUB_USERNAME>/<node-repo> \
  --issue <ISSUE_NUMBER>
```

`prepare_workspace` clones into `.factory_workspaces/repos/<repo-slug>/`, `detect_stack` sets `stack="nodejs"` and `test_command="npm test"`, and the SWE/QA agents implement and verify the change using `npm test`.

> **Tip (Local-Only Repositories)**: If you pass a local git repository path (`--target /path/to/local-repo`) that has no `origin` remote, `create_draft_pr` safely skips pushing and reports the local branch name instead of failing.

## 6. Troubleshooting & Cleanup

### Common Issues

- **Vertex AI permission or API errors (`403` / `API has not been used`)**:
  Verify `GOOGLE_GENAI_USE_VERTEXAI=TRUE`, `GOOGLE_CLOUD_PROJECT`, and `GOOGLE_CLOUD_LOCATION=global` are set in `.env`, run `gcloud services enable aiplatform.googleapis.com --project="$GOOGLE_CLOUD_PROJECT"`, and refresh ADC with `gcloud auth application-default login`.
- **ManagedAgent `404 Agent not found` or slow first turn**:
  On Vertex AI (`global`), use `MANAGED_AGENT_ID=antigravity-preview-05-2026` (the `09-2026` ID targets the Gemini Developer API, not Vertex AI) and keep `environment={"type": "remote"}` on `ManagedAgent`. The first Team Lead turn can take 60 to 90 seconds while Google provisions the remote container.
- **Antigravity SDK `Invalid rule trigger: CORTEX_MEMORY_TRIGGER_UNSPECIFIED`**:
  This non-fatal `localharness` stderr warning appears if a Markdown rule file in `~/.gemini/config/rules/` is missing YAML frontmatter. Add `trigger: model_decision` (or `trigger: always_on`) frontmatter to that rule file to silence it.
- **`gh` CLI errors when reading issues or creating Draft PRs**:
  Run `gh auth status`. If running a plain-text task without GitHub access, use `--task "..."` against `sample_apps/items` or a local repo without an `origin` remote.
- **External Node.js repo fails `npm test` due to missing `node_modules`**:
  Install dependencies once inside the cloned workspace (`npm --prefix .factory_workspaces/repos/<repo-slug> ci`) and re-run the factory.
- **QA fails all 3 iterations (`qa_verdict == "FAIL"`)**:
  By design, no Draft PR is opened. Read the printed QA feedback, refine the issue/task description if ambiguous, or inspect the worktree directly under `.factory_workspaces/`.
- **Stale worktree or branch collision**:
  `prepare_workspace` reuses existing worktrees and attaches existing `factory/<ticket-id>` branches automatically. If you want a completely fresh start for a ticket, remove its worktree first (see Cleanup below).

### Cleanup

Remove temporary workshop worktrees and cloned external repositories when finished:

```bash
# List active git worktrees
git worktree list

# Remove a specific worktree cleanly
git worktree remove .factory_workspaces/worktrees/issue-1 --force

# Or prune all runtime workspaces (worktrees + cloned external repos)
rm -rf .factory_workspaces/*
git worktree prune
```
