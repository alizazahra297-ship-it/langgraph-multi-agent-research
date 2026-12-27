# LangGraph Multi-Agent Research and Report Generation System

An AI-powered research assistant built with **Python, LangGraph, and
LangChain**. A **Supervisor Agent** coordinates a **Research Agent**
and a **Summarization Agent** through a LangGraph workflow with a
custom state schema, **SQLite checkpointing**, and a
**Human-in-the-Loop** approval step. A **Streamlit** web interface
lets a user enter a topic, review the collected sources and draft
report, and approve the draft or reject it with feedback to trigger a
revision.

**The LLM runs locally through [Ollama](https://ollama.com)** — no API
key and no cost (Google Gemini is an *optional* alternative provider,
see Configuration). **Sources are real academic/general sources**:
Semantic Scholar, Crossref, arXiv, Wikipedia and DuckDuckGo (no key
needed), collected with authors, publication dates and DOIs where
available, and every citation links to a real collected URL/DOI.
There is no demo/fake/mock mode in the shipped app (mocks exist only
inside the test suite): if Ollama is not running, the system stops
and tells you exactly how to fix it instead of presenting template
text as real generation.

## How it works

```mermaid
flowchart TD
    START([User enters topic]) --> SUP[Supervisor Agent]
    SUP -->|plan_research| PLAN[Research Agent - plan only, no tools]
    PLAN --> SUP
    SUP -->|tool_approval| TAPPR[Human approval BEFORE tool execution]
    TAPPR --> SUP
    SUP -->|research| RES[Research Agent - collect + verify DOIs]
    SUP -->|summarize| SUM[Summarization Agent]
    SUP -->|human_review| HITL[Human Review - interrupt]
    SUP -->|revise| REV[Summarization Agent - revise]
    SUP -->|finalize| FIN[Finalize report]
    RES --> SUP
    SUM --> SUP
    HITL --> SUP
    REV --> SUP
    FIN --> END([Final report MD/PDF])
    RES -.-> TOOLS[Semantic Scholar / Crossref / arXiv / Wikipedia / DuckDuckGo]
    RES -.-> VERIFY[DOI lookup + reference verification]
    SUP -.-> DB[(SQLite checkpoint + history)]
```

1. The **Supervisor Agent** inspects the shared state after every step
   and decides what happens next (deterministic, rule-based routing).
   If a step fails transiently it routes a bounded retry
   (`MAX_RETRIES`); if the budget is exhausted the real error is
   raised, never hidden.
2. The **Research Agent** plans research questions (LLM only — no
   external tool runs yet), and after human approval collects real
   academic/general sources through the research tools (validated
   with Pydantic). It then **verifies collected DOI references**:
   the DOI lookup / reference-verification tools resolve up to
   `MAX_DOI_VERIFICATIONS` DOIs (Crossref, falling back to doi.org)
   and check the registered title/authors against the collected
   record. Each source is marked *verified*, *metadata mismatch*,
   *unresolved*, or *not checked* in the UI, the activity log, and
   the report references (`[DOI verified]` etc.). Verification
   failures are recorded honestly and never mark a source verified
   unless its DOI actually resolved and matched.
3. The **Summarization Agent** turns the findings into a structured
   Markdown report: executive summary, key findings, analysis
   comparing sources, limitations/research gaps, conclusion, and
   numbered citations. The References section is rebuilt from the
   actual collected sources, so citations always point to real
   URLs/DOIs.
4. The workflow **pauses twice** (LangGraph `interrupt()`):
   **(a) before critical tool execution** — the planned research
   tools/queries are shown and no external tool runs until a human
   approves (rejecting stops the run without executing tools); and
   **(b) with the draft report** — approve to finalise, or reject
   with feedback to send the draft back for revision (bounded by
   `MAX_REVISIONS`). Both pauses are checkpointed and survive an
   app restart.
5. All state is **checkpointed in SQLite** under a thread id, so a
   paused review survives an app restart and can be resumed later.

## Setup (step by step)

### 1. Install Ollama and download the model (once)

1. Install Ollama from <https://ollama.com> (Windows, macOS, Linux).
2. Open a terminal and download the default model (about 2 GB):

   ```bash
   ollama pull llama3.2:latest
   ```

3. Verify it is installed:

   ```bash
   ollama list
   ```

   You should see `llama3.2:latest` in the list. Make sure Ollama is
   running before using the project (open the Ollama app, or run
   `ollama serve` in a terminal).

   `llama3.2:latest` (the 3B Llama 3.2 model, about 2 GB) is the
   default for all agents and is sized for an 8 GB RAM Windows 10
   laptop: the project defaults to a 4096-token context, at most 6
   sources per run, bounded prompt text per source, and at most
   1024 output tokens per generation. Expect the model to use
   roughly 2.5–3.5 GB of RAM while generating; close other heavy
   apps (browser tabs, IDEs) before a run, and note the first
   generation after starting Ollama is slower while the model
   loads. A full report on CPU can take a few minutes.
   Alternatives: `qwen2.5:3b`, `phi3`, or `llama3.2:1b` for slower
   machines — download the model first (`ollama pull <model>`),
   then set `MODEL_NAME` in `.env`.

### 2. Install the project

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Check your Ollama setup

```bash
python scripts/check_ollama.py            # server + model check
python scripts/check_ollama.py --prompt   # also send a test prompt
```

On Windows, use `py scripts\check_ollama.py` if `python` is not on
your PATH. The check prints PASS/FAIL for each step and the exact
command to fix anything that is missing.

### 4. Run

```bash
streamlit run streamlit_app.py   # web interface (http://localhost:8501)
```

or in a terminal:

```bash
PYTHONPATH=src python -m research_system.cli "Your research topic"
# Windows PowerShell:
#   $env:PYTHONPATH="src"; python -m research_system.cli "Your research topic"
```

An internet connection is required while running, because sources are
collected live from Semantic Scholar, Crossref, arXiv, Wikipedia
and DuckDuckGo. Generation
itself is fully local through Ollama. On CPU, generating a full
report with a 3B model can take a few minutes — this is normal; the
interface shows a spinner while the agents work.

## Configuration

No configuration is required for the default Ollama setup. To change
anything, copy `.env.example` to `.env` and edit it:

| Variable | Default | Purpose |
| --- | --- | --- |
| `LLM_PROVIDER` | `ollama` | `ollama` (required/default), `gemini` (optional), or `openai-compatible` |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama server address |
| `MODEL_NAME` | `llama3.2:latest` | Model for the selected provider (Ollama model by default; must be pulled first) |
| `OLLAMA_MODEL` | — | Optional override of `MODEL_NAME` for Ollama (backward compatibility) |
| `OLLAMA_NUM_CTX` | `4096` | Ollama context window (sized for 8 GB RAM) |
| `OLLAMA_NUM_PREDICT` | `1024` | Max output tokens per generation |
| `GOOGLE_API_KEY` | — | Only for optional `LLM_PROVIDER=gemini` |
| `LLM_API_KEY` | — | Only for `LLM_PROVIDER=openai-compatible` |
| `LLM_BASE_URL` / `LLM_MODEL` | — / `gpt-4o-mini` | Hosted API endpoint/model |
| `TAVILY_API_KEY` | — | Optional: upgrades web search from DuckDuckGo to Tavily |
| `SEMANTIC_SCHOLAR_API_KEY` | — | Optional: raises Semantic Scholar rate limit |
| `DATABASE_PATH` | `data/checkpoints.db` | SQLite checkpoint + history file |
| `MAX_REVISIONS` | `2` | Maximum human-feedback revision rounds |
| `MAX_SOURCES` | `6` | Maximum sources collected per run |
| `MAX_RETRIES` | `1` | Bounded retries per failed workflow step |

Secrets are read from the environment only — never hard-coded, and
`.env` is excluded from Git by `.gitignore`.

## Teacher requirements — where each is implemented

Assignment: *Project 3: LangGraph Multi-Agent System with
Human-in-the-Loop* (supervisor-based workflow, LangGraph, persistent
SQLite/Redis checkpointing, custom state schemas, manual approval
interrupts for critical tool execution).

| Requirement | Implementation |
| --- | --- |
| Supervisor-based multi-agent workflow | `agents/supervisor.py` routes every step; Research + Summarization agents in `agents/` |
| LangGraph | `graph.py` StateGraph with conditional edges, nodes returning to the supervisor |
| Persistent SQLite checkpointing | `SqliteSaver` in `graph.py` (`DATABASE_PATH`), thread ids, restart-resume tested; history table in `history.py` |
| Custom state schemas | `state.py` TypedDict + reducers; Pydantic validation in `schemas.py` |
| Manual approval interrupts for critical tool execution | `tool_approval` interrupt node in `graph.py` pauses **before** research tools run, showing planned tools/queries in the UI; approve executes, reject stops without executing. A second interrupt approves the draft report |

## Optional: Google Gemini provider

Ollama is the default and required path and needs no key. If you
want to try Gemini instead:

1. Get a free API key from Google AI Studio:
   <https://aistudio.google.com/apikey>
2. Copy `.env.example` to `.env` and set:

   ```env
   LLM_PROVIDER=gemini
   GOOGLE_API_KEY=<your key>
   MODEL_NAME=gemini-2.5-flash
   ```

3. Run the project as usual. Selecting Gemini without a key stops
   with a clear configuration error. Never commit `.env` to GitHub.

## Research tools and API limits

| Tool | API | Key needed | Notes |
| --- | --- | --- | --- |
| Semantic Scholar search | `api.semanticscholar.org/graph/v1` | No (optional key raises limit) | Unauthenticated use is shared-rate-limited (~100 req/5 min); HTTP 429 is handled and other backends still contribute |
| Crossref search | `api.crossref.org/works` | No | Polite pool via User-Agent |
| DOI lookup | Crossref, falling back to doi.org CSL-JSON | No | Runs inside the workflow after tool approval, for collected DOI sources; works for Crossref and DataCite (e.g. arXiv) DOIs |
| Reference verification | DOI lookup + metadata match | No | Runs inside the workflow after collection (bounded by `MAX_DOI_VERIFICATIONS`); structured verdict per source, shown in Collected Sources and marked in report references; unresolved DOIs are reported as not verified |
| arXiv search | `export.arxiv.org/api` | No | Authors, date, abstract, DOI captured |
| Wikipedia search | `en.wikipedia.org/w/api.php` | No | Background sources |
| DuckDuckGo search | `ddgs` package | No | General web; Tavily key optionally replaces it |

All tools validate input/output with Pydantic, use timeouts and
bounded retries on transient errors, and never invent sources.

## Interface sections

Sidebar navigation: **Home Dashboard** (agent cards + session
metrics), **New Research** (topic + optional instructions, full
flow), **Research Progress** (stage indicator, questions, agent
log), **Collected Sources** (authors/year/DOI/venue + DOI verification status), **Research
Summary**, **Human Approval** (approve / reject with feedback),
**Final Report** (Markdown + PDF download), and **Previous Research
History** (reopen earlier sessions from SQLite).

## Architecture diagram

```mermaid
flowchart LR
    UI[Streamlit UI] --> SVC[ResearchService]
    SVC --> GRAPH[LangGraph workflow]
    GRAPH --> SUP[Supervisor]
    GRAPH --> RES[Research Agent]
    GRAPH --> SUM[Summarization Agent]
    RES --> TOOLS[Academic + general search tools]
    RES --> VERIFY[DOI lookup + reference verification]
    RES --> LLM[LLM layer]
    SUM --> LLM
    LLM --> OLLAMA[Ollama local - default]
    LLM -.-> GEMINI[Gemini - optional]
    GRAPH --> DB[(SQLite checkpoints)]
    SVC --> HIST[(SQLite history)]
    UI --> PDF[PDF export]
```

## Limitations

- Report quality depends on the local model; a 3B model is weaker
  than large hosted models and can still make mistakes — that is why
  human approval and real citations are built in.
- Source APIs can rate-limit (especially Semantic Scholar without a
  key) or be unreachable; the composite collector tolerates
  individual backend failures and reports them honestly.
- PDF export uses core Latin-1 fonts; characters outside that range
  are replaced in the PDF (Markdown download keeps full Unicode).
- Cloud deployment cannot reach a laptop's Ollama (see Deployment).

## Troubleshooting

- **"Could not reach the Ollama server"** — Ollama is not running.
  Open the Ollama app or run `ollama serve`, then try again. Run
  `python scripts/check_ollama.py` to confirm.
- **"Model … is not downloaded yet"** — run `ollama pull llama3.2:latest`
  (or the model named in the message), check with `ollama list`.
- **Generation is slow** — normal on CPU with a 3B model. Close heavy
  applications, or switch to a smaller model: `ollama pull
  llama3.2:1b` and set `MODEL_NAME=llama3.2:1b` in `.env`.
- **"Could not collect any real sources"** — check your internet
  connection; sources are fetched live. The error message lists what
  each search backend reported.
- **Windows: `python` not recognised** — use `py` instead, or
  reinstall Python with "Add python.exe to PATH" ticked. Activate the
  virtual environment with `.venv\Scripts\activate` (PowerShell may
  need `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once).

## Project structure

```
├── streamlit_app.py              # Streamlit web interface
├── scripts/check_ollama.py       # Ollama setup checker (run first)
├── requirements.txt              # Runtime dependencies
├── pyproject.toml                # Package metadata + pytest config
├── .env.example                  # Configuration template (no secrets)
├── .github/workflows/tests.yml   # CI: tests on Python 3.11 / 3.12
├── src/research_system/
│   ├── config.py                 # Environment-based settings
│   ├── state.py                  # Custom TypedDict state + reducers
│   ├── llm.py                    # Ollama (default) + Gemini/hosted LLM layer
│   ├── schemas.py                # Pydantic source/tool validation
│   ├── tools.py                  # DuckDuckGo/Wikipedia/arXiv/Tavily tools
│   ├── academic_tools.py         # Semantic Scholar/Crossref/DOI/verification
│   ├── history.py                # Previous-research history (SQLite)
│   ├── report_pdf.py             # Markdown -> PDF export (fpdf2)
│   ├── agents/
│   │   ├── supervisor.py         # Routing / coordination
│   │   ├── research.py           # Question planning + source collection
│   │   └── summarization.py      # Drafting + revision
│   ├── graph.py                  # LangGraph workflow + SQLite checkpointer
│   ├── service.py                # Start / resume / inspect API for the UI
│   └── cli.py                    # Terminal interface
├── tests/                        # Unit + integration tests (mocked boundary)
└── docs/
    ├── architecture.md
    ├── user-guide.md
    ├── deployment.md
    └── testing-report.md
```

## Running the tests

```bash
pip install -e ".[dev]"
python -m pytest -q
```

The suite covers the state reducers, real search-tool parsing and
error paths (network mocked at the boundary), agents, supervisor
routing, Ollama provider selection and its unavailable-server/model
error messages, the full graph run, both human-review paths (approve,
and reject → revise → approve), the revision limit, and checkpoint
resume after a simulated restart. Tests inject test doubles for the
LLM and search tool, so they need no Ollama server and no network —
that mocking exists only inside the test suite; the shipped
application always uses the real Ollama model and real sources.

## Deployment (deployed web app link)

Submission needs a GitHub repository link **and** a deployed web
app link. **Ollama is a local server**, so a cloud deployment cannot
reach the Ollama on your laptop: the deployed copy uses the
optional **Gemini** provider, while local/viva runs use Ollama.

Streamlit Community Cloud, step by step:

1. Push this project to GitHub (CI runs the tests on every push).
2. Get a free Gemini key: <https://aistudio.google.com/apikey>
3. Go to <https://share.streamlit.io>, sign in with GitHub, choose
   **New app**, select the repository/branch and `streamlit_app.py`.
4. In **Advanced settings → Secrets**, paste (template:
   `.streamlit/secrets.toml.example`):

   ```toml
   LLM_PROVIDER = "gemini"
   GOOGLE_API_KEY = "your-gemini-api-key"
   MODEL_NAME = "gemini-2.5-flash"
   ```

5. Deploy and copy the app URL for submission. The app reads these
   from Streamlit secrets automatically; no key is in the repo.

Local run stays Ollama (`streamlit run streamlit_app.py`, no key).
More detail in [docs/deployment.md](docs/deployment.md).

## Technologies

Python · LangGraph · LangChain · Ollama · Google Gemini (optional) ·
Semantic Scholar · Crossref · arXiv · Wikipedia · DuckDuckGo ·
Pydantic · SQLite · Streamlit · fpdf2 · Pytest · GitHub Actions

## License

No license has been chosen yet. Before publishing the repository,
the project owner should pick one (for example MIT for permissive
reuse, or no license file to keep all rights reserved) and add a
`LICENSE` file accordingly. All project code and documentation in
this repository are original work; third-party libraries are used
through their public APIs under their own permissive licenses.
