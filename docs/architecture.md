# Architecture

## Overview

The system is a LangGraph state machine in which a Supervisor Agent
coordinates two worker agents. Every node reads from and writes
partial updates to one shared state object; the supervisor decides
each next step, and a human reviewer approves or rejects the draft
before finalisation.

## Agents

| Agent | File | Responsibility |
| --- | --- | --- |
| Supervisor | `src/research_system/agents/supervisor.py` | Deterministic routing: research → summarize → human review → revise/finalize, based only on the current state. No LLM call is spent on routing, which keeps decisions predictable and unit-testable. |
| Research | `src/research_system/agents/research.py` | Plans research questions, collects real sources via the injected search tool (DuckDuckGo + Wikipedia + arXiv by default), writes findings notes. If no real sources can be collected the run stops with a clear error — placeholder sources are never substituted. |
| Summarization | `src/research_system/agents/summarization.py` | Produces the structured Markdown draft with numbered citations, and rewrites it when the reviewer rejects it with feedback. |

## Workflow graph

Defined in `src/research_system/graph.py`:

- Nodes: `supervisor`, `research`, `summarize`, `human_review`,
  `revise`, `finalize`.
- `START → supervisor`, then a **conditional edge** follows the
  supervisor's `next_step` decision.
- Every working node returns to `supervisor`, so coordination logic
  lives in exactly one place.
- `finalize → END`.

## Custom state schema

`ResearchState` (`src/research_system/state.py`) is a `TypedDict`
holding the topic, research questions, sources, findings, draft and
final reports, workflow status, the supervisor's routing decision,
the human decision/feedback, the revision counter, an activity log,
and collected errors.

Two fields use **reducers** so node updates merge instead of
overwriting:

- `sources` — merged with de-duplication by URL/title.
- `activity_log` and `errors` — append-only.

## Human-in-the-loop

The `human_review` node calls LangGraph's `interrupt()` with the
draft report as payload. Execution pauses and the caller (Streamlit
UI, CLI, or tests) receives the payload. Resuming uses
`Command(resume={"decision": "approve"})` or
`{"decision": "reject", "feedback": "..."}`. On rejection the
supervisor routes to `revise`; the revision counter bounds the loop
(`MAX_REVISIONS`), after which the report is finalised with a note
recording the outstanding feedback.

## Checkpointing and persistence

`SqliteSaver` (from `langgraph-checkpoint-sqlite`) stores every state
transition in a SQLite database (`CHECKPOINT_DB`, default
`data/checkpoints.db`), keyed by `thread_id`. Because the paused
human-review state is checkpointed, a completely new process pointed
at the same database file can resume the thread — this is covered by
an integration test that simulates a restart.

## LLM and tool layers

Agents depend on two small interfaces, never on a vendor SDK:

- `TextGenerator` (`src/research_system/llm.py`)
  - `OllamaLLM` — **the default and required path**. Local generation
    through LangChain's `ChatOllama` against an Ollama server
    (`OLLAMA_BASE_URL`, default `http://localhost:11434`; model
    `MODEL_NAME` (or `OLLAMA_MODEL`), default `llama3.2:latest`). No API key, no cost.
    Before a run, the service preflights the server (`GET /api/tags`)
    and fails fast with exact setup instructions if the server or
    model is unavailable; generation-time connection/model errors are
    translated into the same friendly guidance. Fake output is never
    substituted.
  - `OpenAICompatibleLLM` — optional hosted alternative, configured by
    `LLM_API_KEY` / `LLM_BASE_URL` / `LLM_MODEL` via `ChatOpenAI`.
  - There is deliberately **no demo/fake generator** in the shipped
    application. Tests inject a test double at this boundary.
- `SearchTool` (`src/research_system/tools.py`) — real sources only:
  - `DuckDuckGoSearchTool` — general web search via the `ddgs`
    package (no key). Results without real, citable URLs are dropped.
  - `WikipediaSearchTool` — official Wikipedia API (no key).
  - `ArxivSearchTool` — official arXiv API (no key).
  - `TavilySearchTool` — optional upgrade of the web backend when
    `TAVILY_API_KEY` is set.
  - `CompositeSearchTool` — runs the backends concurrently with a
    bounded wait, de-duplicates by URL, tolerates individual backend
    failures (logged), and raises `ToolError` with every backend's
    reason only when no usable source was collected at all.

The Summarization Agent additionally rebuilds the report's References
section from the actual collected sources (`ensure_references`), so
citations always point to real URLs regardless of what the LLM wrote.

## Service layer

`ResearchService` (`src/research_system/service.py`) wraps graph
invocation behind `start()`, `resume()`, and `get_state()` so the
Streamlit app stays a thin presentation layer and the same API is
exercised directly by the integration tests.

## Master-spec upgrade (academic tools, validation, history)

- **Academic tools** (`academic_tools.py`): Semantic Scholar Graph
  API search, Crossref works search, DOI lookup (Crossref with
  doi.org CSL-JSON fallback for DataCite/arXiv DOIs), and a
  reference-verification tool returning a structured Pydantic
  verdict. Semantic Scholar/Crossref together with
  arXiv/Wikipedia/DuckDuckGo (Tavily optional) feed the composite
  collector; sources carry authors, year/date, abstract, DOI and
  venue when available and are de-duplicated by DOI first, then
  URL/title. **DOI lookup and reference verification are integrated
  into the workflow**, not standalone: after collection (and only
  after the human approves tool execution), the Research Agent
  verifies up to `MAX_DOI_VERIFICATIONS` collected DOI references,
  enriches each source with `verification_status` /
  `verification_detail` in state, logs a verification summary, and
  the Summarization Agent's rebuilt References section marks
  `[DOI verified]` / `[DOI metadata mismatch]` /
  `[DOI unresolved]`. The planned-tools approval screen lists the
  DOI lookup and verification calls alongside the search backends,
  so the human approves them before any of them execute.
- **Validation** (`schemas.py`): Pydantic models validate tool
  inputs (`SearchInput`, `DOIInput`), every source record entering
  state (`SourceModel`), and verification output. LangGraph state
  remains a TypedDict covering topic, instructions, search results,
  sources, summary/findings, agent status, errors + retry counts,
  approval status/feedback, final report and metadata.
- **Supervisor retries**: working nodes are wrapped so a transient
  failure is recorded in state and re-routed by the supervisor
  within `MAX_RETRIES`; exhausting the budget re-raises the real
  error. Ollama availability errors are never retried or hidden.
- **LLM providers**: Ollama is the default/required runtime.
  `LLM_PROVIDER=gemini` (GOOGLE_API_KEY + MODEL_NAME) and
  `openai-compatible` are optional alternatives behind the same
  `TextGenerator` protocol; empty LLM responses are errors.
- **History** (`history.py`): sessions are indexed in SQLite
  (topic, status, timestamps, draft/final report) for the Previous
  Research History section; reopening uses the checkpointed state
  with the history record as fallback.
- **PDF export** (`report_pdf.py`): real PDF generation with fpdf2
  alongside the Markdown download.

```mermaid
flowchart TD
    UI[Streamlit sections] --> SVC[ResearchService]
    SVC --> G[LangGraph + SQLite checkpointer]
    G --> SUP[Supervisor: routing + bounded retry]
    G --> RES[Research Agent]
    G --> SUM[Summarization Agent]
    G --> TAPPR[Tool-approval interrupt - before tools]
    G --> HITL[Draft human-review interrupt]
    RES --> ACAD[Semantic Scholar / Crossref / arXiv]
    RES --> GEN[Wikipedia / DuckDuckGo / Tavily]
    RES --> VER[DOI lookup + reference verification]
    RES --> VAL[Pydantic validation]
    SVC --> HIST[History table]
    UI --> PDF[Markdown + PDF download]
```
