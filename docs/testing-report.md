# Testing Report

## Environment used for verification

- Python 3.12.3 (Linux)
- langgraph 1.3.5, langchain-core 1.9.6, langchain-ollama 1.2.0,
  langchain-openai 1.8.11, langgraph-checkpoint-sqlite 3.2.0
- ddgs 9.16.1, streamlit 1.69.0, python-dotenv 1.2.4, pytest 9.2.0
- pydantic 2.14.4, fpdf2 2.9.0, langchain-google-genai 4.6.1
- The test suite mocks at the boundary (fake LLM + fake search tool
  injected from `tests/fakes.py`), so it needs no Ollama server and
  no network. That mocking exists only in tests; the shipped
  application has no fake/demo mode.

## Result

```
87 passed (81 previous + 6 new for the llama3.2:latest default, 2026-12-24)
```

## What is covered

### Unit tests

- **State & config** (`tests/test_state_and_config.py`): initial-state
  defaults, empty-topic rejection, source-merge reducer
  de-duplication, Ollama as the default provider with default
  URL/model, provider aliases/validation (including that no demo
  provider exists), environment parsing, invalid numeric values.
- **Search tools** (`tests/test_tools.py`): HTML-stripping text
  cleaning, citation formatting, DuckDuckGo parsing (non-citable
  redirect URLs dropped) and failure path, Wikipedia parsing/HTTP
  request shape, arXiv Atom parsing and garbage rejection, Tavily
  parsing/HTTP shape, composite merge/de-duplication, composite
  surviving one backend failure, composite raising with reasons when
  all backends fail, default backend selection (DuckDuckGo +
  Wikipedia + arXiv; Tavily upgrade when keyed), HTTP retry
  behaviour. Network is mocked at the boundary throughout.
- **Ollama provider** (`tests/test_ollama.py`): default provider
  selection constructs `ChatOllama` with the configured model/URL,
  `/api/tags` parsing, unreachable-server and missing-model errors
  containing the exact `ollama pull …` instructions, untagged model
  name matching, generation-time connection/model errors translated
  into friendly guidance, and the service failing fast instead of
  producing fake output when Ollama is down.
- **Agents** (`tests/test_agents.py`): the full supervisor routing
  table, question parsing, research-agent run, search failure
  propagating as an error (no placeholder sources), summarization
  draft + revise, and the References section always listing the real
  collected URLs.

- **Academic tools, schemas, retries, history, PDF, Gemini**
  (`tests/test_academic_and_more.py`): Semantic Scholar/Crossref
  parsing with authors/year/DOI, Pydantic input/source validation,
  DOI lookup and reference verification (match, mismatch, and
  unresolved-is-not-verified) with mocked HTTP, arXiv
  authors/date/DOI capture, DOI-based de-duplication, supervisor
  retry routing, graph-level bounded retry (transient failure
  recovers; exhausted budget re-raises), history persistence and
  reopen, real PDF bytes, Gemini optional-provider key error,
  empty-LLM-response error, Streamlit compile.
- **Tool-approval interrupt** (`tests/test_tool_approval.py`):
  workflow pauses BEFORE any research tool executes (counting tool
  proves zero calls), approve executes tools then pauses with the
  draft, reject executes nothing and records feedback, and the
  tool-approval pause survives a restart on the same SQLite file.

### Integration tests (`tests/test_integration.py`)

- Full graph run pauses first at the tool-approval interrupt, then
  (after approval) at the human-review interrupt with draft,
  sources, and questions present.
- Approve path finalises the report; the activity log shows all
  three agents and the human decision.
- Reject → revise → approve path: revised draft addresses the
  feedback and pauses for review again.
- Revision limit: a second rejection at `MAX_REVISIONS=1` finalises
  with an explanatory note quoting the outstanding feedback.
- **Checkpoint persistence/resume after restart**: a run paused at
  human review is resumed and completed by a brand-new service/graph
  instance pointed at the same SQLite database file.
- Thread isolation between concurrent topics.
- Invalid resume decisions are rejected.

## Additional verification performed

- **Live Crossref + arXiv + Wikipedia through the tool code** (not
  mocked): the default composite returned 7 real sources for
  "multi-agent systems in education" with DOIs/authors (e.g.
  Crossref 10.5772/14807). **Live DOI lookup + reference
  verification**: 10.5772/14807 and the arXiv/DataCite DOI
  10.48550/arXiv.1706.03762 ("Attention Is All You Need", 2017)
  resolved and verified with matching metadata.
- **Live Semantic Scholar**: unauthenticated requests returned HTTP
  429 (shared rate limit) in the verification sandbox; the tool
  reported it honestly and the composite still delivered real
  sources from the other backends. Parsing/error paths are
  unit-tested with mocked responses; an optional
  `SEMANTIC_SCHOLAR_API_KEY` raises the limit.

- **Live Wikipedia + arXiv through the tool code** (not mocked):
  `CompositeSearchTool([Wikipedia, arXiv])` returned 4 real sources
  for "multi-agent systems in education" with real URLs
  (en.wikipedia.org, arxiv.org).
- **ChatOllama HTTP path end-to-end** against a local fake Ollama
  server implementing `/api/tags` and `/api/chat`: preflight, three
  generation calls, human-review pause, approve, and final report
  all worked through the real `langchain-ollama` client. This
  verifies client integration; it is not a real-model run.
- `scripts/check_ollama.py` with no server running: correctly
  reported FAIL with install/pull/verify instructions, exit code 1.
- CLI with no Ollama server: friendly error with setup steps, exit
  code 2, no fake report produced.
- Streamlit app compiles, served HTTP 200 headlessly, and the full
  UI flow (topic → tool approval → sources/DOI verification →
  draft approval → final report + Markdown/PDF download buttons)
  was driven with Streamlit AppTest against the real Ollama server
  (184.0 s; see verification report point 7).
- **DOI/reference-verification integration**
  (`tests/test_doi_verification_integration.py`, 9 tests): zero
  search/verification calls before approval and on reject,
  planned-tools listing, post-approval verification enrichment +
  summary/activity log, bounded verification with honest failure
  recording, duplicate-merge enrichment, citation markers,
  Streamlit secrets loader, checkpoint pause surviving separate
  OS processes, and the long-report PDF regression.
- `pip install -e ".[dev]"` (the CI install path) succeeded.

## Not verified (honest limits)

- **Owner's-laptop run** — update 2026-12-24: the default model is
  now `llama3.2:latest` and it was run end-to-end for real on the
  verification machine (see `docs/verification-report.md`, update
  section). Speed/quality on the owner's own Windows 10 laptop
  still to be confirmed via
  `python scripts/check_ollama.py --prompt` and a first real run.
- **Live DuckDuckGo results** — in the verification sandbox,
  DuckDuckGo requests hit DNS/proxy restrictions and redirect-style
  URLs, which the tool correctly filters out; the composite then
  still delivered real Wikipedia/arXiv sources. On a normal internet
  connection DuckDuckGo returns standard result URLs. If it is ever
  blocked, the other backends keep the system working with real
  sources.
- Live Tavily search with a real `TAVILY_API_KEY` — request
  construction and parsing are unit-tested with mocked transport.
- Live Gemini generation — no `GOOGLE_API_KEY` was available;
  provider selection and the missing-key error are unit-tested.
  Gemini is the documented cloud-deployment provider; local runs
  use Ollama.
- GitHub push, GitHub Actions run, and any cloud deployment —
  prepared and documented in `docs/deployment.md`; they need the
  owner's accounts. Note a cloud copy cannot use local Ollama.
