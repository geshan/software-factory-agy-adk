author: Geshan Manandhar
summary: Run a basic software factory (GitHub -> Code -> PR) using Google Antigravity SDK and Google ADK
id: codelab-software-factory-agy-adk
categories: codelab,markdown
environments: Web
status: Published
feedback link: https://geshan.com.np

# Run a basic software factory with Google Antigravity SDK + Google ADK in Google Cloud Shell


## Introduction
Duration: 0:02:00

In this hands-on workshop, you will run a 4-agent basic **Software Factory**  using **Google ADK**, the **Google Antigravity Python SDK (`google-antigravity`)**, **Vertex AI Gemini models**, and **`uv`** inside Google Cloud Shell.

By the end of the lab, you will:

1. Understand the 4-agent hybrid architecture (`LlmAgent`, `ManagedAgent`, and two local `google-antigravity` `BaseAgent` workers).
2. Fork the standalone Python sample app repository ([sw-factory-sample-app-items-py](https://github.com/geshan/sw-factory-sample-app-items-py)) and run the factory from a GitHub Issue through to a Draft Pull Request.
3. Run the factory against any GitHub Python (`uv`/`pytest`) or Node.js (`package.json`/`npm test`) repository cloned into `.factory_workspaces/repos/`.

## Workshop prerequisites
Duration: 0:02:00

Before starting, ensure you have:

- A **Google Cloud account** with an active billing account (you will create the project and activate Gemini Platform in the next step). You should already have credits to run this workshop by now.
- Access to **Google Cloud Shell** (or a local terminal with `gcloud`, `git`, `python >= 3.11`, and `gh` installed). Google Cloud Shell already has those commands installed and ready to use.
- A **GitHub account** to fork the simple Python sample app repository, create a sample issue, and inspect a Draft Pull Request.
- Optional: **Node.js and `npm`** if you want to run Walkthrough B against a Node.js target repository.

## Gemini Platform on GCP
Duration: 0:07:00

Before running the software factory, create a dedicated Google Cloud project and activate **Gemini Platform** (formerly Vertex AI) so the factory can call Gemini models and ADK Managed Agents through `aiplatform.googleapis.com`.

1. Go to the Google Cloud Console [Create a Project](https://console.cloud.google.com/projectcreate) page and create a new project with **Project name** and **Project ID** set to `software-factory-agy-adk` (if the ID is already taken globally, click **Edit** to pick a unique ID such as `software-factory-agy-adk-<initials>`), then click **Create**:

   ![Create a new GCP project software-factory-agy-adk](images/gcp-create-project.jpg)

2. Once the project is created, make sure `software-factory-agy-adk` is selected in the top project switcher or the project just created notification as seen below:

![Select the project software-factory-agy-adk in the top project switcher](images/gcp-project-switcher.jpg)

3. Open **Gemini Platform** from the Google Cloud Console by typing `gemini platform` in the top search bar (click the `Product page` one):

   ![Search gemini platform on Google Cloud Console](images/gcp-search-gemini-platform.jpg)

4. Click **Gemini Platform** in the search results.

5. On the **Gemini Platform** Overview page, click **Enable APIs** (in the top banner or under **Set up** -> **Get started with Generative AI**) to activate the required APIs. This can take a minute:

   ![Enable Gemini Platform APIs on Google Cloud Console](images/gcp-enable-gemini-platform-apis.jpg)


6. Then click `Enable` on the overlay as seen below:

![Click Enable on the overlay](images/gcp-enable-gemini-platform-apis-click-enable.jpg)


It will take some time and enable needed APIs. You can see a notification on the top right that the APIs are now enabled.

### Or activate via Google Cloud Shell

You can also activate the required API (`aiplatform.googleapis.com`) directly from [Google Cloud Shell](https://shell.cloud.google.com) instead of the Console UI:

```bash
gcloud config set project software-factory-agy-adk
gcloud services enable aiplatform.googleapis.com --project=software-factory-agy-adk
```

## Google Cloud Shell and gh CLI setup
Duration: 0:12:00

Open **Google Cloud Shell** in your browser by clicking the Cloud shell icon on the top right of any page on Google Cloud Platform UI:

![Google Cloud Shell icon](images/gcp-cloud-shell-icon.jpg)

You will need to `Authorize` it by clicking `Authorize` in the pop up window asking for permission.

### Check all needed CLIs are working

Run the following command to verify `git`, GitHub CLI `gh`, `python`, and `uv` are working on Google Cloud Shell:

```bash
echo "----"
git --version
gh --version
python --version
uv --version
```

It will give the following output:

![gcloud, gh, python, uv CLI versions](images/gcp-cloud-shell-cli-versions.jpg)

Gcloud CLI (`gcloud`) is also set up on Google Cloud Console. You can run `gcloud --version` to see the version.

### Create a projects directory

Create a projects directory in user's home directory to house all the things we will do in this workshop with:

```bash
mkdir -p projects && cd projects
```

Now you will authenticate the GitHub CLI (`gh`).

### Authenticate the GitHub CLI (`gh`)

Login with GitHub token so the factory can read GitHub Issues, clone external repos, and create Draft PRs.

Create a GitHub token on the GitHub website by visiting [Personal access tokens](https://github.com/settings/tokens). Make sure to give it at least `repo`, `write:packages`, `read:packages`, and `delete_repo` permissions as seen below (note this is classic token):

![GitHub token classic](images/github-token-classic.jpg)

Select the `repo` access as follows:

![GitHub token classic repo access](images/github-token-classic-repo-access.jpg)

Also select `read:org` access as seen below:

![GitHub token classic org access](images/github-token-classic-org-access.jpg)

Then scroll down and click `Generate token` button. A token will be generated starting with `ghp_`, copy it and save it in a safe place. You will need the token in the next step.

Copy the generated token and paste it with:

```bash
echo "ghp_<your-long-token-here>" | gh auth login --with-token
```

After that check the GitHub CLI auth status with:

```bash
gh auth status
```

It should show that you are logged in as follows:

![GitHub CLI auth status](images/gcp-cloud-shell-gh-login-and-auth-status.jpg)

Set the Git protocol in GitHub CLI to HTTPS and wire `gh` as Git's credential helper so `git push` reuses your token without prompting for a username or password:

```bash
gh config set git_protocol https
gh auth setup-git
```

You can fork the repo next.

### Fork and clone the factory

Fork and clone the software factory repository to your GitHub account in one step using `gh`:

```bash
gh repo fork geshan/software-factory-agy-adk --default-branch-only=true --clone=true
```

After the fork is done make note of the repo URI which will be `<YOUR_GITHUB_USERNAME>/software-factory-agy-adk`.

### Sync Dependencies

Enter the cloned directory and install the locked Python environment with `uv sync`:

```bash
cd software-factory-agy-adk
uv sync
```

`uv sync` installs `google-adk`, `google-antigravity`, `pydantic`, `python-dotenv`, and `pytest` and related dependencies into a project-local `.venv/`. It looks like the below:

![uv sync](images/gcp-cloud-shell-uv-sync-done.jpg)

Next configure the environment variables required by the factory using `.env.example` file.

### Configure `.env`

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

Open `.env` and set `GOOGLE_CLOUD_PROJECT`:

```dotenv
GOOGLE_GENAI_USE_VERTEXAI=TRUE
GOOGLE_CLOUD_PROJECT=software-factory-agy-adk
GOOGLE_CLOUD_LOCATION=global

FACTORY_MODEL=gemini-4-hydrogen
ANTIGRAVITY_MODEL=gemini-4-hydrogen
MANAGED_AGENT_ID=antigravity-preview-05-2026

FACTORY_WORKSPACES_DIR=.factory_workspaces
GITHUB_REPO=<YOUR_GITHUB_USERNAME>/sw-factory-sample-app-items-py
```

Everything authenticates through Vertex AI Application Default Credentials (ADC) with `GOOGLE_CLOUD_LOCATION=global`.

Verify ADC is active (if running outside Cloud Shell or if ADC is missing, run `gcloud auth application-default login`):

```bash
gcloud auth application-default print-access-token > /dev/null 2>&1 || gcloud auth application-default login
```

### Verify the Installation Offline

Run the built-in checks and test suite before calling live models:

```bash
uv run pytest
uv run factory --help
uv run factory check
```

Confirm all tests in `sw_factory/tests/` pass and `uv run factory check` reports your config, tools, `gh` status, and `root_agent` wiring.

Your `uv run factory check` should show as follows:

![Factory check result](images/factory-check-result.jpg)

Next, you will understand about Software Factory Architecture and Design.

## Project structure & architecture
Duration: 0:04:00

Review the repository structure and agent design so every file and runtime boundary makes sense before you run the factory. This is an important read.

### Repository layout

```text
software-factory-agy-adk/
├── pyproject.toml                   # uv project definition, ADK + Antigravity deps, `factory` CLI script
├── uv.lock                          # Locked dependency graph for reproducible `uv sync`
├── .env.example                     # Template for Vertex AI ADC, model IDs, and workspace dir
├── README.md                        # Quickstart and architecture overview
├── codelab/
│   ├── CODELAB.md                   # This Cloud Shell workshop guide
│   └── images/                      # Workshop screenshots and diagrams
├── sw_factory/                      # Software Factory codebase and test suite
│   ├── software_factory/            # Four-agent hybrid implementation (strictly 1 agent per file)
│   │   ├── __init__.py              # Exports `app`, `agent`, and `root_agent` for `adk web sw_factory` / `adk run`
│   │   ├── config.py                # FactoryConfig, .env loading, safe slug helpers
│   │   ├── tools.py                 # Stack detection, GitHub repo cloning, diffing, Draft PR & issue comments
│   │   ├── cli.py                   # `factory` CLI (`check` and `run` subcommands)
│   │   ├── agent.py                 # Agent 1: Root ADK LlmAgent + SequentialAgent + LoopAgent(3)
│   │   └── agents/
│   │       ├── team_lead.py         # Agent 2: ADK ManagedAgent (tech spec & acceptance criteria)
│   │       ├── software_engineer.py # Agent 3: ADK BaseAgent wrapping local Antigravity Agent
│   │       └── qa_engineer.py       # Agent 4: ADK BaseAgent wrapping fresh read-only Antigravity Agent
│   └── tests/                       # Unit & orchestration tests for config, tools, agents, and CLI
└── .factory_workspaces/             # Gitignored runtime workspaces created during runs
    └── repos/<repo-slug>/           # Cloned target GitHub Python or Node.js repositories
```

### Orchestration flow

ADK coordinates all four agents in-process with `SequentialAgent` and `LoopAgent(max_iterations=3)`:

![Software Factory Orchestration Flow (Google ADK + Antigravity SDK)](images/orchestration-flow.jpg)

- **Coordinator (`agent.py`)**: Fetches the GitHub issue with `gh`, clones the target repo into `.factory_workspaces/repos/` on a new `factory/issue-<num>-<timestamp>` branch, detects the stack (Python or Node.js), and transfers to `factory_pipeline`.
- **Team Lead (`team_lead.py`)**: Runs as an ADK `ManagedAgent` on Vertex AI to write a technical specification and acceptance criteria into session state (`tech_spec`).
- **Software Engineer (`software_engineer.py`)**: Runs a local Google Antigravity SDK agent scoped to the workspace to implement the code and tests, run `uv run pytest` or `npm test`, and update docs once tests pass.
- **QA Engineer (`qa_engineer.py`)**: Runs in a fresh, read-only Antigravity SDK session to inspect `git diff`, verify spec coverage, and run the test suite; on `VERDICT: FAIL`, `LoopAgent` sends feedback back to the Software Engineer (up to 3 total attempts).
- **Delivery gate (`after_agent_callback`)**: On `VERDICT: PASS`, commits and pushes the branch, opens a Draft PR on the target repo/fork, and comments the PR link on the GitHub issue; if QA fails all 3 attempts, no PR is opened and the QA report is escalated to you.

### Why QA runs in a fresh read-only session

The **QA engineer** (`sw_factory/software_factory/agents/qa_engineer.py`) has two deliberate safeguards:

1. **Fresh Antigravity session**: Every QA run instantiates a brand-new `google.antigravity.Agent` with no shared `conversation_id` from the Software Engineer. Sharing SWE's conversation history would bias QA into accepting SWE's assumptions ("grading its own homework").
2. **SDK-level read-only policy**: QA configures `policy.deny("edit_file")` and `policy.deny("create_file")` on top of workspace containment. QA can read files, inspect `git diff`, and execute test commands (`uv run pytest` or `npm test`), while the SDK blocks it from editing application code or weakening tests to force a passing build.

> **PoC security note:** To keep Cloud Shell demos unattended, both local Antigravity agents pair `policy.allow_all()` with `policy.workspace_only([workspace])` (specific `policy.deny(...)` rules still take precedence). In production, replace `policy.allow_all()` with an explicit tool allowlist and enable command sandboxing (`RunCommandConfig(enable_sandbox=True)`).

## Walkthrough A: Python sample repo
Duration: 0:15:00

In this walkthrough, you will add a real feature to the standalone Python FastAPI sample repository ([geshan/sw-factory-sample-app-items-py](https://github.com/geshan/sw-factory-sample-app-items-py)) starting from a GitHub Issue on your fork and ending with a Draft Pull Request.

### Fork the sample repo and create a GitHub issue

Fork `geshan/sw-factory-sample-app-items-py` sample Python [repo](https://github.com/geshan/sw-factory-sample-app-items-py) to your GitHub account with `gh repo fork geshan/sw-factory-sample-app-items-py --clone=false`. 

It will output:

```
✓ Created fork <YOUR_GITHUB_USERNAME>/sw-factory-sample-app-items-py
```

Make note of the <YOUR_GITHUB_USERNAME>/sw-factory-sample-app-items-py repo URI.

In the forked repository, go to the settings page and enable `Issues` under `Features` by clicking the checkbox:

![Enable issues on forked repo](images/enable-issues-on-forked-repo.jpg)

Then create an issue on your fork by executing the following in the Cloud Shell:

```bash
gh issue create \
  --repo <YOUR_GITHUB_USERNAME>/sw-factory-sample-app-items-py \
  --title "Add search item by title" \
  --body "It should add the following feature with tests:
* Search for items by title with a partial match; for example, if the title is 'Recommended reading', it should show up when searched for 'reco' or 'read'
* Add tests for the item search by title"
```

The issue will be created:

![Issue created on the forked repo](images/issue-created-on-forked-repo.jpg)

Note the issue number printed by `gh issue create` (for example, `#1`).

### Run the Factory

You can run walkthrough A using either the `factory` CLI or the ADK Web UI.

#### Run via `factory` CLI

```bash
uv run factory run \
  --repo <YOUR_GITHUB_USERNAME>/sw-factory-sample-app-items-py \
  --issue 1
```

(You can also pass a full issue URL directly without `--repo`: `uv run factory run --issue https://github.com/<YOUR_GITHUB_USERNAME>/sw-factory-sample-app-items-py/issues/1`.)

The run looks like the below:

![Run factory](images/run-factory.jpg)

It takes 3-5 minutes for the whole task to be done and the draft PR to be opened. So have patience.

It will look as follows when the task is done:

![Factory ran and opened a draft PR](images/factory-completed-draft-pr.jpg)

The steps it took to get to the draft PR.

### Watch the Team Lead -> SWE -> QA Loop

As the pipeline executes, observe the sequence of events:

1. **Workspace preparation**: `prepare_workspace` clones `<YOUR_GITHUB_USERNAME>/sw-factory-sample-app-items-py` into `.factory_workspaces/repos/<user>-sw-factory-sample-app-items-py/`, strips any `upstream` remote so PRs always target your fork, checks out branch `factory/issue-1-<YYYYMMDDHHMMSSmmm>`, and detects `stack="python"` with `test_command="uv run pytest"`.
2. **Team Lead (`ManagedAgent`)**: Produces a structured technical specification and acceptance criteria saved to `tech_spec`.
3. **Software Engineer (`google.antigravity.Agent`)**: Scoped by `policy.workspace_only` to the cloned repository, edits `items/service.py`, `items/main.py`, and `tests/test_app.py`, runs `uv run pytest`, and updates existing docs (such as `README.md`) once tests pass.
4. **QA Engineer (fresh read-only `google.antigravity.Agent`)**: Reads the diff via `get_git_diff`, checks spec adherence and test thoroughness, and runs `uv run pytest`.
   - If QA returns `VERDICT: FAIL`, the `LoopAgent` passes `qa_feedback` back to SWE for up to 2 remediation attempts (`max_iterations=3`).
   - If QA returns `VERDICT: PASS`, QA emits `escalate=True` to exit the loop early, `factory_pipeline`'s `after_agent_callback` commits, pushes `factory/issue-1-<YYYYMMDDHHMMSSmmm>`, and opens the Draft PR on your target repo/fork, and `SoftwareEngineerAgent` posts the Draft PR link as a comment on the GitHub issue.

### Check the Draft PR

The easiest way to see the draft PR is to go to the Pull Requests page of the (forked) repo:

![Draft PR on the forked repo](images/draft-pr.jpg)

Or you can run gh commands if you want to see them in the CLI:

```bash
gh pr list --repo <YOUR_GITHUB_USERNAME>/sw-factory-sample-app-items-py
gh pr view <PR_NUMBER> --repo <YOUR_GITHUB_USERNAME>/sw-factory-sample-app-items-py
```

Inspect the cloned repository locally:

```bash
git -C .factory_workspaces/repos/<YOUR_GITHUB_USERNAME>-sw-factory-sample-app-items-py status
```

If QA fails after all 3 loop iterations, no draft PR is opened and the factory prints the final QA findings so you can review what failed.

Let's test how the new search by title feature works by running the items todo app with:

```bash
uv run uvicorn items.main:app --reload --port 8080
```

And test it out.

#### Run via ADK Web UI (`adk web`) - optional

1. Start the ADK Web server in Cloud Shell:
   ```bash
   uv run adk web sw_factory --host 0.0.0.0 --port 8080 --allow_origins 'regex:https://.*\.cloudshell\.dev'
   ```
2. Click **Web Preview** in Cloud Shell and select **Preview on port 8080**.
3. Select `software_factory` from the agent dropdown.
4. Send a prompt such as:
   ```text
   Implement GitHub issue #1 on <YOUR_GITHUB_USERNAME>/sw-factory-sample-app-items-py and open a Draft PR if QA passes.
   ```
It will look as below:

![ADK Web UI](images/adk-web-ui.jpg)

For an interactive terminal chat without the web UI, you can also run `uv run adk run sw_factory/software_factory`.

If we have time, you can try a Node.js repository too.

## Walkthrough B: Node.js GitHub repo
Duration: 0:06:00

The same factory works against any Python or Node.js GitHub repository cloned into `.factory_workspaces/repos/<repo-slug>/`.

### How automatic stack detection works

In `sw_factory/software_factory/tools.py`, `detect_stack(workspace_path)` inspects the cloned repository root:

- **Python**: Finds `pyproject.toml`, `requirements.txt`, or `*.py` files -> sets `stack="python"` and `test_command="uv run pytest"`.
- **Node.js**: Finds `package.json` -> sets `stack="nodejs"` and `test_command="npm test"`.

Team Lead, Software Engineer, and QA Engineer read `stack` and `test_command` from session state so their specs, code changes, test files, and test commands automatically adapt to Python or Node.js.

### Run Against an old Node.js GitHub Repository

First confirm Node.js and `npm` are available in Cloud Shell:

```bash
node --version && npm --version
```

Let's pick a 6 year old repo that shows how Node.js and Postgres works together. It is a  repo with quotes about software engineering. And of course, quotes have authors. 

The issue is to add search by author name, whic h is [issue no 44](https://github.com/geshan/nodejs-posgresql/issues/44). To get this done you can run:

```bash
uv run factory run \
  --repo geshan/nodejs-posgresql \
  --issue 44
```

`prepare_workspace` clones into `.factory_workspaces/repos/<repo-slug>/`, `detect_stack` sets `stack="nodejs"` and `test_command="npm test"`, and the SWE/QA agents implement and verify the change using `npm test` before opening a Draft PR.

It will not open a PR as you will not have access to open a PR on that repo. You can fork the repo and open PR if you wish.

## Troubleshooting
Duration: 0:04:00

### Common Issues

- **Vertex AI permission or API errors (`403` / `API has not been used`)**:
  Verify `GOOGLE_GENAI_USE_VERTEXAI=TRUE`, `GOOGLE_CLOUD_PROJECT`, and `GOOGLE_CLOUD_LOCATION=global` are set in `.env`, run `gcloud services enable aiplatform.googleapis.com --project="$GOOGLE_CLOUD_PROJECT"`, and refresh ADC with `gcloud auth application-default login`.
- **ManagedAgent `404 Agent not found` or slow first turn**:
  On Vertex AI (`global`), use `MANAGED_AGENT_ID=antigravity-preview-05-2026` (the `09-2026` ID targets the Gemini Developer API, not Vertex AI) and keep `environment={"type": "remote"}` on `ManagedAgent`. The first Team Lead turn can take 60 to 90 seconds while Google provisions the remote container.
- **Antigravity SDK `Invalid rule trigger: CORTEX_MEMORY_TRIGGER_UNSPECIFIED`**:
  This non-fatal `localharness` stderr warning appears if a Markdown rule file in `~/.gemini/config/rules/` is missing YAML frontmatter. Add `trigger: model_decision` (or `trigger: always_on`) frontmatter to that rule file to silence it.
- **`gh` CLI or `git push` authentication errors (`No anonymous write access`)**:
  Run `gh auth status` to verify your token has `repo` scope, then run `gh config set git_protocol https && gh auth setup-git` so `git push` reuses your `gh` token over HTTPS without prompting for a password.
- **`adk web` returns `403 Forbidden` on `/dev-ui/*.js` in Cloud Shell Web Preview**:
  Make sure you start `adk web` with both `--host 0.0.0.0` and `--allow_origins 'regex:https://.*\.cloudshell\.dev'` so ADK's origin check allows Cloud Shell's HTTPS preview domain.
- **Node.js repo fails `npm test` due to missing `node_modules`**:
  Install dependencies once inside the cloned workspace (`npm --prefix .factory_workspaces/repos/<repo-slug> ci`) and re-run the factory.
- **QA fails all 3 iterations (`qa_verdict == "FAIL"`)**:
  By design, no Draft PR is opened. Read the printed QA feedback, refine the GitHub Issue description if ambiguous, or inspect the cloned repo under `.factory_workspaces/repos/`.

## Next steps
Duration: 0:02:00

This is a basic (bare bones) implementation of a software factory. You can extend it by adding more agents, tools, and features. 

For example, a Jira MCP is already configured that you can use. You can also productionize the software factory by adding more features, such as:

1. Add more agents as per need
2. Set it up as an ADK agent on GCP over [Agent Runtime](https://adk.dev/deploy/agent-runtime/)
3. Productionize the code execution and updates by leveraging [Code execution](https://adk.dev/integrations/code-exec-agent-runtime/) for secure and sandboxed execution.


## Cleanup
Duration: 0:03:00

Remove cloned target repositories when finished:

```bash
rm -rf .factory_workspaces/*
```

You can delete the GCP project if you want by running:

```
gcloud projects delete software-factory-agy-adk
```

This will delete the whole GCP project.

