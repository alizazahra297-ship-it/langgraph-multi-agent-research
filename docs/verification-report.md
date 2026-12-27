# Verification Report — 10-Point Review (22 December 2026)

All results below are from commands actually executed on the
verification machine (4 CPU cores, 7.8 GiB RAM with little free,
Python 3.12.3, streamlit 1.69.0). Nothing is claimed verified unless
it was run. Mocks exist only inside `tests/`; the shipped app has no
fake/demo mode.

## 1. DOI lookup + reference verification integrated into the workflow

`DOILookupTool` and `ReferenceVerificationTool`
(`src/research_system/academic_tools.py`) are now called from the
actual research workflow, not standalone:

- `ResearchAgent.run()` (`src/research_system/agents/research.py`)
  collects sources, then `verify_sources()` runs reference
  verification for up to `MAX_DOI_VERIFICATIONS` (default 5,
  `.env.example`) sources with syntactically valid DOIs, with
  bounded concurrency (max 3 workers) and a 10 s lookup timeout.
- Each source is enriched in state with `verification_status`
  (`verified` / `unverified` = metadata mismatch / `unresolved` /
  `not_checked`) and `verification_detail`; missing
  authors/year/URL are filled from registered DOI metadata.
  Verification failures are recorded honestly per source and are
  not fatal to the run.
- `verification_summary` counts are stored in state, written to the
  activity log, shown in the UI **Collected Sources** section with
  per-source badges, and marked in report references
  (`[DOI verified]`, `[DOI metadata mismatch]`,
  `[DOI unresolved]`) by `format_citations()`.
- Verification runs only after tool-execution approval (point 3).

Live evidence from the real Ollama run (point 6):

```
[282.3s] PAUSED type=human_review sources=4
  [1] (crossref) Pro-Active Multi-Agent System in Virtual Education doi=10.5772/14807 verification=verified
  [2] (crossref) An Intelligent Agents and Multi-Agent Systems Course Involving NetLogo doi=10.4018/978-1-60960-080-8.ch002 verification=verified
  [3] (crossref) Knowledge management in education doi=10.1109/iama.2009.5228091 verification=verified
  [4] (arxiv) A Survey of Multi-Agent Deep Reinforcement Learning with Communication (arXiv) doi=- verification=not_checked
verification_summary: {'verified': 3, 'unverified': 0, 'unresolved': 0, 'not_checked': 1}
  - Reference verification (DOI lookup) checked 3 DOI source(s): 3 verified, 0 unverified (metadata mismatch), 0 unresolved, 1 not checked.
```

Final report references from that run include e.g.
`... DOI: 10.5772/14807. [DOI verified] https://doi.org/10.5772/14807`.

## 2. Academic tools connected to the Research Agent

Code-path trace (all invoked through `ResearchAgent`, which the
graph reaches only after tool approval):

| Tool | Wiring | Invoked from |
|---|---|---|
| Semantic Scholar | 1st backend in `CompositeSearchTool` via `create_search_tool()` (`tools.py`) | `ResearchAgent.collect_sources()` → `search_tool.search()` |
| Crossref | 2nd backend in composite | same |
| arXiv | 3rd backend in composite | same |
| Wikipedia | 4th backend in composite | same |
| DuckDuckGo | 5th backend by default | same |
| Tavily | replaces DuckDuckGo only when `TAVILY_API_KEY` is set | same |
| DOI lookup | `DOILookupTool` inside `ReferenceVerificationTool` | `verify_sources()` → `verification_tool.verify()` → `lookup.lookup()` |
| Reference verification | injected into / default-constructed by `ResearchAgent` (via `graph.py`/`service.py`) | `ResearchAgent.verify_sources()` after collection |

`planned_tools()` lists every backend plus `doi_lookup_tool` and
`reference_verification_tool`, so the approval screen shows exactly
what will run. Live composite check returned 7 real sources
(Crossref/arXiv/Wikipedia) for "multi-agent systems in education";
Semantic Scholar returned HTTP 429 (rate limit) and DuckDuckGo
timed out in the sandbox — both reported honestly, other backends
still delivered. Live verification:
`VERIFY 10.5772/14807 -> verified | DOI resolves and metadata matches.`

## 3. Human-in-the-loop audit

External-call audit (`grep` over `src/` + `streamlit_app.py`): the
only research-tool execution points are
`agents/research.py:111` (`search_tool.search`),
`agents/research.py:169` (`verification_tool.verify`), and
`academic_tools.py:300` (`lookup.lookup`, reachable only via
`verify`). Planning (`plan_questions()`) calls only the LLM — no
search/DOI/API call before approval. The Ollama `/api/tags`
preflight is a local model-server readiness check, not a research
tool. Streamlit and CLI both go through
`ResearchService.start()`/`resume()`, so neither can bypass the
graph interrupts.

Counting-tool tests (`tests/test_doi_verification_integration.py`,
`tests/test_tool_approval.py`) prove: at the tool-approval pause
search calls = 0 and verification calls = 0; on reject both remain
0; on approve search and verification run.

## 4. SQLite checkpointing across process restarts

Three **separate Python processes** against the same SQLite file
(pause at tool approval → exit → resume, approve tools → pause at
draft review → exit → resume, approve draft → complete):

```
$ python restart_check.py start (separate process)
PAUSED tool_approval supervisor_routed_to_tool_approval
$ python restart_check.py approve_tools (separate process)
PAUSED human_review True 3
$ python restart_check.py approve_draft (separate process)
FINAL completed True
```

The same scenario is covered by a pytest subprocess test.

## 5. Automated tests

```
$ .venv/bin/python -m pytest -q
........................................................................ [ 88%]
.........                                                                [100%]
81 passed in 6.84s
```

81 = 72 previous + 9 new (DOI-verification integration, HITL
counting incl. verification, bounded/honest verification failure,
duplicate-merge enrichment, citation markers, Streamlit secrets
loader, checkpoint subprocess restart, PDF long-report regression).

## 6. Real Ollama end-to-end — VERIFIED (small model override)

Real Ollama 0.40.25 (official linux-amd64 tarball) was installed
under `~/workspace/tools/ollama/` (no sudo/system paths; excluded
from the project ZIP) and served on `127.0.0.1:11434` with
`OLLAMA_NUM_PARALLEL=1`, `OLLAMA_MAX_LOADED_MODELS=1`. Note:
`ollama pull` hung in this sandbox (server manifest fetch timed
out after 5m0s), so the official `qwen2.5:0.5b` model blobs were
downloaded from `registry.ollama.ai` with curl into Ollama's model
store and SHA-256-verified against the manifest digests
(model blob `c5396e06…0515`, 397,807,936 bytes). It is the genuine
Ollama model, served by the genuine Ollama server:

```
$ ollama list
NAME            ID              SIZE      MODIFIED
qwen2.5:0.5b    a8b0c5157701    397 MB    3 minutes ago

$ OLLAMA_MODEL=qwen2.5:0.5b OLLAMA_NUM_CTX=4096 python scripts/check_ollama.py --prompt
[PASS] Ollama server is running at http://localhost:11434
[PASS] Model 'qwen2.5:0.5b' is installed
[PASS] Model replied: Hello, one use of multi-agent systems is in autonomous driving.
All checks passed.
```

The code default remains `llama3.2:3b`; the 0.5b model was used
only for this test via `OLLAMA_MODEL` override because the
verification machine had ~400 MiB RAM available. `MAX_SOURCES=4`
and `OLLAMA_NUM_CTX=4096` were also set for the test.

Real workflow through `ResearchService` (real Ollama generation,
real sources, both approvals):

```
provider=ollama model=qwen2.5:0.5b db=/tmp/e2e-ollama.db
[5.0s] PAUSED type=tool_approval planned_tools=['semantic_scholar_search_tool', 'crossref_search_tool', 'arxiv_search_tool', 'wikipedia_search_tool', 'duckduckgo_search_tool', 'doi_lookup_tool', 'reference_verification_tool']
questions: ['What are the challenges and benefits of using multi-agent systems in educational settings?', ... 4 questions total]
[282.3s] PAUSED type=human_review sources=4   (3 DOI-verified, see point 1)
[0.0s] FINAL status=completed report_chars=4667
markdown_bytes=4667 pdf_bytes=4262 pdf_magic=b'%PDF'
```

Honest limits: Semantic Scholar 429 and DuckDuckGo failure in the
sandbox (Crossref/arXiv/Wikipedia delivered); the 0.5b model's own
prose/references were weak (it invented a references list — the
system-appended real References section with `[DOI verified]`
markers is the authoritative one). Report quality with the default
`llama3.2:3b` on the owner's/friend's laptop still needs that run.

## 7. Streamlit complete flow — VERIFIED via AppTest + HTTP

Driven headlessly with Streamlit `AppTest` against the real Ollama
server above (same model override, fresh SQLite DB): initial
render → New Research → topic entry → **Run research** →
tool-approval screen → **Approve tool execution** → sources +
DOI verification + draft → **Approve and finalise** → final report
+ both download buttons:

```
[1.9s] initial run exception=ElementList()
titles: ['LangGraph Multi-Agent Research Assistant']
text_inputs: [('Research topic', '')]
buttons: ['Run research']
[5.5s] after submit exception=ElementList()
buttons now: ['Run research', 'Approve tool execution', 'Reject tool execution']
subheaders: ['Approval required before tool execution']
[182.0s] after tool approval exception=ElementList()
buttons now: ['Run research', 'Approve and finalise', 'Reject and request revision']
subheaders: ['Collected sources (4)', 'Draft report — your review is needed']
sources: 4 verification: {'verified': 2, 'unverified': 1, 'unresolved': 0, 'not_checked': 1} draft_chars: 4596
[184.0s] after draft approval exception=ElementList()
status: completed final_chars: 4596
download buttons: ['Download report (Markdown)', 'Download report (PDF)']
TOTAL 184.0 s
```

Markdown/PDF bytes were verified from the real final report
(point 6: 4667 / 4262 bytes, `%PDF` magic). AppTest cannot click
the actual browser download; button presence + generated bytes are
what was tested. Not tested: visual rendering in a real browser.
Headless serve check: `HTTP 200 bytes=2943` from
`streamlit run streamlit_app.py --server.headless true`.

## 8. Bugs found and fixed

1. **PDF export crash on real reports** — the real Ollama report
   raised `FPDFException: Not enough horizontal space to render a
   single character` because `multi_cell` left the cursor drifting
   right. Fixed with `new_x="LMARGIN", new_y="NEXT"` in
   `report_pdf.py`; regression test added. Real report now exports
   4262 PDF bytes.
2. **Duplicate-source merge overwrote canonical fields** — the
   first enrichment merge replaced the stored title with a duplicate
   record's title (2 existing tests failed). Fixed: non-verification
   fields only fill gaps; verification fields refresh.

## 9. Deployment solution

`docs/deployment.md` documents both paths step-by-step: local
Ollama run (viva/friend's laptop, `llama3.2:3b`) vs public hosting
(Streamlit Community Cloud + Gemini via secrets), GitHub push
steps, which links to submit, and limitations (cloud cannot reach
a laptop's Ollama; cloud SQLite is ephemeral).
`.streamlit/secrets.toml.example` is the template; the
config-from-secrets loader (`_load_streamlit_secrets`, environment
takes precedence) is unit-tested with an injected secrets dict.

## 10. Preservation and documentation

Existing features preserved (agents, checkpointing, HITL, history,
PDF/Markdown download, Gemini option). README, `docs/architecture.md`,
`docs/user-guide.md`, `docs/deployment.md`, `docs/testing-report.md`
updated for DOI-verification integration and new counts.

## Remaining unverified items (honest)

- `llama3.2:3b` (the default model) generation quality/speed on the
  owner's/friend's laptop — only `qwen2.5:0.5b` was run here due to
  RAM. Friend's-laptop run + screenshots still needed.
- Live Gemini generation (no API key available) and live Tavily
  (no key); both unit-tested with mocked transport.
- Live Semantic Scholar success (429 in sandbox) and live
  DuckDuckGo success (blocked/timed out in sandbox).
- GitHub push, CI run, Streamlit Cloud deployment and the deployed
  Web app link — need the owner's accounts.
- Visual UI in a real browser (AppTest + HTTP 200 only).

## Update 2026-12-24 — default model changed to `llama3.2:latest`

The owner downloaded `llama3.2:latest` (~2 GB) and asked for it as
the exact default LLM on an 8 GB RAM Windows 10 laptop. Changes
(existing implementation preserved, configuration/code only where
necessary):

- Default model is now `llama3.2:latest` everywhere (config,
  `.env.example`, `scripts/check_ollama.py`, Streamlit UI text,
  README/docs, friend instructions). `MODEL_NAME=llama3.2:latest`
  is the documented setting; `OLLAMA_MODEL` still works and takes
  precedence when set. With `LLM_PROVIDER=gemini` and no
  `MODEL_NAME`, the Gemini default (`gemini-2.5-flash`) still
  applies — Gemini remains optional/cloud-only and the local
  Ollama path needs no API key.
- Ollama base URL default confirmed: `http://localhost:11434`
  (`127.0.0.1:11434` equivalent).
- All three agents are wired to one shared LLM instance
  (`SupervisorAgent(llm)`, `ResearchAgent(llm, ...)`,
  `SummarizationAgent(llm)` in `graph.py`); no agent hardcodes a
  model. Supervisor routing stays rule-based (no generation call
  per routing decision — a deliberate saving on 8 GB RAM);
  Research and Summarization generate with the configured model.
- Compatibility: `langchain-ollama` 1.2.0 `ChatOllama` accepts
  `model`, `base_url`, `temperature`, `num_ctx`, `num_predict`
  (verified by constructing it with the new defaults);
  `langgraph` 1.3.5, `langchain-core` 1.9.6, `streamlit` 1.69.0.
  Agents use plain `invoke` + text parsing (no structured-output
  API), so nothing model-specific is required.
- 8 GB RAM optimisations: `OLLAMA_NUM_CTX` default 8192 → 4096,
  new `OLLAMA_NUM_PREDICT=1024` output cap, `MAX_SOURCES` default
  8 → 6, and prompt payloads now use
  `compact_sources_for_prompt` (one bounded text field per source,
  ≤700 chars, instead of snippet + full abstract) with bounded
  findings/draft text in the summarization prompts. Full source
  records remain in state/UI/references. Expected model RAM use
  ~2.5–3.5 GB; guidance added to README/user guide (close heavy
  apps, first generation slower, full report a few minutes).
- Research APIs and Human-in-the-Loop unchanged.

Actual verification output (this machine, official Ollama 0.40.25;
genuine `llama3.2:latest` blobs fetched from registry.ollama.ai,
model blob SHA-256
`dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff`
verified; `ollama list` equivalent `/api/tags` shows
`llama3.2:latest`, 3.2B, Q4_K_M, 2019393189 bytes):

```text
$ python scripts/check_ollama.py --prompt     (61.3s incl. model load)
Provider (LLM_PROVIDER): ollama
Server   (OLLAMA_BASE_URL): http://localhost:11434
Model    (MODEL_NAME):    llama3.2:latest
[PASS] Ollama server is running at http://localhost:11434
[PASS] Model 'llama3.2:latest' is installed
[PASS] Model replied: Hello, one use of multi-agent systems is in
       autonomous vehicles, where multiple sensors and systems
       work together to navigate and control the vehicle.
All checks passed.
```

Complete workflow, default settings (no env overrides;
`num_ctx=4096 num_predict=1024 max_sources=6`), topic
"Applications of multi-agent systems in education":

```text
[    0.0s] provider=ollama model=llama3.2:latest url=http://localhost:11434
[   20.2s] PAUSED tool_approval (4 real research questions, 7 planned tools)
[  374.3s] PAUSED human_review sources=6
           verification={'verified': 3, 'unverified': 0,
                         'unresolved': 0, 'not_checked': 3}
           draft_chars=3996
[  376.2s] FINAL status=completed report_chars=3996
           pdf_bytes=3628 pdf_magic=b'%PDF'
```

Sources were real (Crossref/arXiv/Wikipedia; Semantic Scholar 429
and DuckDuckGo blocked in this sandbox, handled honestly as
before), 3 DOI references verified live, and the generated report
was coherent with the system-appended real References section.
Total ~6.3 minutes on this shared-CPU sandbox; a typical 8 GB
laptop CPU should be comparable or faster.

Tests after the change: `87 passed` (81 previous + 6 new covering
the `llama3.2:latest` default, `MODEL_NAME` handling,
`OLLAMA_MODEL` precedence, Gemini default preservation, shared
LLM instance across agents, and prompt compaction).

Still unverified: the run on the owner's own Windows 10 laptop
(screenshots), live Gemini/Tavily (no keys), live Semantic
Scholar/DuckDuckGo success from this sandbox, GitHub push /
Streamlit Cloud deployment (owner's accounts), real-browser UI.


## Update — 2026-12-27: real laptop run confirmed + two quality fixes

The project was run on a real Windows laptop with Ollama
(`llama3.2:latest`), confirmed from screenshots shared by the
owner on 27 Dec 2026: topic "Applications of Multi-Agent AI
Systems in Education", 6 collected sources, DOI reference
verification summary "2 verified · 3 metadata mismatch ·
0 unresolved · 1 not checked", research summary/findings with
citations, draft approved and finalised ("This report is already
approved and finalised"), Final Report with References and both
Markdown/PDF download buttons, and the downloaded
`research-report.pdf` open in a browser tab.

Two quality issues visible in those screenshots were fixed:

1. **DOI author-matching false positives.** The 3 "metadata
   mismatch" verdicts were initials vs full first names for the
   same people (e.g. source author "M. Oloyede" vs Crossref
   registered "Muhtahir O. Oloyede"). Reference verification now
   normalizes names (case/accents/punctuation) and requires the
   same surname with compatible given names, where a single-letter
   initial matches the full first name it abbreviates and token
   subsets are allowed. Genuinely different authors (different
   surname, or conflicting full given names such as John vs Jane
   Smith) and title mismatches are still flagged.
2. **Near-duplicate references.** References 4 and 5 were the
   same work under slightly different DOIs
   (`10.6028/nist.ir.8605d` and `10.6028/nist.ir.8605d.ipd`).
   Source de-duplication now also merges records with identical
   normalized title, same first-author surname and same year,
   keeping the preferred record (DOI-verified first, then shorter
   canonical DOI, then richer metadata). Distinct papers with
   merely similar titles, a different year, or a different first
   author are not merged (exact normalized-title match required).

Tests after the fixes: `97 passed` (87 previous + 10 new in
`tests/test_reference_matching_dedup.py` covering
initials-vs-full-names verification, genuine author/title
mismatches still flagged, near-duplicate merging in both orders,
verified-record preference, and similar-title papers kept
separate).

Still pending: GitHub upload and deployed web-app link (owner's
accounts; this ZIP is the one to upload), description submission
confirmation, and viva preparation for 8 Jan 2027.
