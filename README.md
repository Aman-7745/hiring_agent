# LLMOps Hiring Agent

An AI-assisted hiring workspace for screening resumes against a job description. The agent plans a recruiter’s request, executes the plan one tool call at a time, updates a candidate tracker, organizes resume files, and writes email drafts for shortlisted candidates.

The project is intentionally designed as a safe, local workspace: email is drafted but never sent, file operations are validated, and screening decisions use only criteria present in the job description.

## What the project does

The seeded role is **Junior ML Engineer**. The job description defines these must-haves:

- Python
- SQL
- Hands-on experience with scikit-learn, PyTorch, or TensorFlow
- Git
- At least two years of work experience

It also defines six optional skills: AWS, Docker, LangChain, MLflow, Spark, and Kubernetes. Candidates meeting every must-have are shortlisted and receive a score from 0–6 based on optional skills. Candidates missing a must-have are rejected with score 0.

## Architecture

```text
Recruiter task
      |
      v
Planner LLM  --> ordered one-action plan
      |
      v
Executor LLM --> calls one workspace tool per step
      |
      v
Responder LLM --> concise final answer
      |
      v
workspace/ (resumes, tracker, folders, drafts)
```

The planner sees a workspace snapshot containing paths and tracker rows, but not resume contents. The executor reads files only when a plan step asks it to. This keeps the workflow explicit and prevents guessed filenames or parallel writes to `candidates.csv`.

## Repository layout

```text
.
├── pyproject.toml                 # project metadata and dependencies
├── .python-version                # pinned Python version used by uv
├── main.py                        # command-line runner
├── src/hiring_agent/
│   ├── app/
│   │   ├── agent.py               # LangGraph plan/execute/respond workflow
│   │   ├── clients.py             # OpenAI clients and logging
│   │   ├── tools.py               # LLM-facing workspace tools
│   │   └── workspace.py           # files, tracker, validation, seed/reset logic
│   └── frontend/agent_app.py      # Streamlit interface
├── workspace/                     # mutable working data
├── workspace_original/             # copy of the initial seeded workspace
└── goldens/                       # expected tracker data for evaluation
```

## Requirements

- Python 3.12–3.14 (Python 3.15 is currently incompatible with some dependencies)
- [`uv`](https://docs.astral.sh/uv/)
- An OpenAI API key

The project uses LangChain, LangGraph, LangChain OpenAI, LangChain Chroma, Streamlit, DagsHub, and python-dotenv. Exact installed versions are recorded in `uv.lock`.

## Installation

From the repository root:

```bash
uv python install 3.14
uv python pin 3.14
uv sync
```

The source uses a `src` layout. If package discovery is configured in `pyproject.toml`, install the project in editable mode with:

```bash
uv pip install -e .
```

Do not use `-- chromadb` in a requirements file; comments begin with `#`. `langchain-chroma` already brings in the Chroma integration.

## Environment variables

Create a `.env` file in the repository root:

```dotenv
OPENAI_API_KEY=your_key_here
```

Optional observability/evaluation variables used by the wider project can also be placed in `.env`, such as `LANGFUSE_SECRET_KEY`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_BASE_URL`, and `DAGSHUB_USER_TOKEN`. Never commit real credentials.

## Run the CLI

Run the default example:

```bash
uv run python main.py
```

Run a custom recruiter task:

```bash
uv run python main.py "Screen all resumes, shortlist qualifying candidates, and draft interview invites"
```

`main.py` resets `workspace/` before every run, builds the agent, prints the generated plan and step results, then prints the final response and workspace snapshot. This makes CLI runs reproducible, but it also means changes from a previous CLI run are intentionally discarded.

## Run the Streamlit UI

```bash
uv run streamlit run src/hiring_agent/frontend/agent_app.py
```

The UI displays the job description, resumes, shortlisted and rejected folders, email drafts, and the candidate tracker. Enter a task in the agent panel and review the visible workspace changes after the run. Drafts are saved under `workspace/drafts/`; they are never sent.

If Python cannot import `hiring_agent`, use the temporary fallback:

```bash
PYTHONPATH=src uv run streamlit run src/hiring_agent/frontend/agent_app.py
```

For a permanent installable-package setup, add setuptools package discovery to `pyproject.toml`, then run `uv pip install -e .`:

```toml
[build-system]
requires = ["setuptools>=61"]
build-backend = "setuptools.build_meta"

[tool.setuptools.packages.find]
where = ["src"]
```

## Available tools

The executor can call these tools, one at a time:

| Tool | Purpose |
|---|---|
| `list_files` | List files directly inside a workspace folder |
| `read_file` | Read one workspace file |
| `add_candidate` | Add one screened candidate to `candidates.csv` |
| `update_candidate` | Change one field on an existing tracker row |
| `move_file` | Move or rename one file without overwriting |
| `draft_email` | Save one email draft in `drafts/` |
| `delete_file` | Delete one file; this is not undoable |

All tools convert validation failures into text beginning with `Error:` so the agent can report the issue rather than crashing.

## Workspace and tracker

The active workspace is `workspace/`. Its main items are:

- `job_description.md` — screening criteria and scoring rule
- `resumes/` — resumes waiting to be screened
- `shortlisted/` — resumes moved after a positive decision
- `rejected/` — resumes moved after a negative decision
- `drafts/` — saved email drafts
- `candidates.csv` — tracker created/updated by the workspace module

Tracker columns are:

```text
candidate_id, name, email, years_experience, must_haves_met,
nice_to_haves, fit_score, decision, resume_file, notes
```

The workspace module validates paths so operations stay inside `workspace/`, refuses duplicate candidate names, prevents overwrites, and only accepts the supported decisions `shortlisted` and `rejected`.

## Important implementation details

- `build_agent()` creates a LangGraph with `planner`, `executor`, and `responder` nodes.
- The planner returns a structured `Plan` containing ordered steps.
- The executor receives the current step and completed results, and is instructed to make at most one tool call.
- The responder summarizes only confirmed step results.
- `run_agent(agent, task, full=False)` returns the final response. Use `full=True` to inspect the plan and all step results.
- The workspace is not automatically reset by `run_agent`; callers decide whether to preserve or reset data. The CLI does reset it.
- Models are currently hardcoded in `src/hiring_agent/app/clients.py` as `gpt-5.4-mini` for planning and execution.

## Example tasks

```text
Which skills does the job description require?
Screen Ananya Rao's resume and add her to the tracker.
Screen all resumes and move each one to shortlisted or rejected.
Show the top three candidates from the tracker.
Draft interview invites for shortlisted candidates who have email addresses.
```

For tasks involving every resume, the planner must create a separate step for every file. The agent does not support sending emails, scheduling interviews, or making external calls; it reports those limitations and can save drafts where appropriate.

## Troubleshooting

### `ModuleNotFoundError: No module named 'hiring_agent'`

Run from the repository root and install the package:

```bash
uv pip install -e .
uv run python -m hiring_agent.app.agent
```

Or use `PYTHONPATH=src` for a one-off run.

### Python version mismatch

If uv says the pinned interpreter is incompatible with `requires-python`, pin a supported version:

```bash
uv python install 3.14
uv python pin 3.14
uv sync
```

### API key errors

Confirm that `.env` exists in the repository root and contains `OPENAI_API_KEY`. The key is loaded by `python-dotenv` when `clients.py` is imported.

### Existing workspace changes disappeared

This is expected when using `main.py`: it calls `reset_workspace()` at startup. Use the Streamlit app or call `run_agent()` directly if you need to preserve the current workspace.

## Safety and limitations

This is a development/demo hiring assistant, not an autonomous hiring system. It should screen only against job-related criteria, avoid protected or irrelevant attributes, and have its outputs reviewed by a human. File deletion cannot be undone, email drafts are not sent, and no scheduling or email-sending tool is implemented.
