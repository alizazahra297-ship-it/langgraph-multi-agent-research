# User Guide

## Before you start: Ollama

This project generates text with a **local Ollama model** — no API
key, no cost. One-time setup:

1. Install Ollama from <https://ollama.com>.
2. Download the model (about 2 GB):

   ```bash
   ollama pull llama3.2:latest
   ```

3. Verify: `ollama list` should show `llama3.2:latest`.
4. Install project dependencies and check everything:

   ```bash
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   python scripts/check_ollama.py --prompt
   ```

   The check must end with "All checks passed" before you run the
   app. If a step fails, it prints the exact command that fixes it.

The defaults are sized for an 8 GB RAM Windows 10 laptop
(4096-token context, up to 6 sources, bounded prompt/output size).
The model uses roughly 2.5–3.5 GB of RAM while generating, so
close heavy apps first; the first generation after starting Ollama
is slower while the model loads, and a full report can take a few
minutes on CPU.

Keep Ollama running while you use the project (open the Ollama app,
or run `ollama serve` in a terminal). An internet connection is also
required during a run, because sources are collected live from
Semantic Scholar, Crossref, arXiv, Wikipedia and DuckDuckGo.

## Starting the app

```bash
streamlit run streamlit_app.py
```

Open the local address Streamlit prints (usually
`http://localhost:8501`). The green banner confirms Ollama mode and
the model in use.

A terminal version is also available:

```bash
PYTHONPATH=src python -m research_system.cli "Your research topic"
# Windows PowerShell:
#   $env:PYTHONPATH="src"; python -m research_system.cli "Your research topic"
```

## Using the web interface

1. **Enter a research topic** (New Research section) and click
   **Run research**. The Research Agent plans questions, then the
   workflow **pauses before any external tool executes** and shows
   the planned tool calls (search backends plus DOI lookup /
   reference verification).
2. **Approve tool execution** to let the agents collect real
   sources and verify collected DOI references, or **Reject tool
   execution** to stop without running any tool. After approval,
   local generation on CPU can take a few minutes — wait for the
   spinner. The page then shows research questions, collected
   sources with authors/year/DOI and a DOI verification badge
   (✅ verified, ⚠️ metadata mismatch, ❌ unresolved), and the
   agent activity log including the verification summary.
3. **Review the draft report** (Human Approval section). Citations
   like `[1]` refer to the numbered sources; the References
   section lists their real URLs/DOIs and marks DOI verification
   results.
   - Click **Approve and finalise** to accept it. The final report
     is shown with **Download report (Markdown)** and
     **Download report (PDF)** buttons.
   - Or write feedback and click **Reject and request revision**.
     The Summarization Agent rewrites the draft addressing your
     feedback, and the revised draft returns for review (up to
     `MAX_REVISIONS`, default 2).

Earlier runs are listed under **Previous Research History** and can
be reopened; paused runs survive an app restart through SQLite
checkpointing.

## Changing the model

Download another model and point the project at it:

```bash
ollama pull qwen2.5:3b
```

Then copy `.env.example` to `.env` and set `MODEL_NAME=qwen2.5:3b`.
Smaller models (`llama3.2:1b`) are faster on weak laptops; larger
models write better but need more RAM and time. Run
`python scripts/check_ollama.py` after any change.

## Pausing and resuming

Each run has a thread id (shown on the page) and its state is stored
in the SQLite checkpoint database (`data/checkpoints.db` by
default). If the app restarts while a draft is waiting for review,
the checkpointed state is still in the database and the thread can be
resumed through the service API:

```python
from research_system.service import ResearchService

service = ResearchService()
state = service.get_state("<thread-id>")
final = service.resume("<thread-id>", "approve")
```

## Troubleshooting

- **"Could not reach the Ollama server at http://localhost:11434"** —
  Ollama is not running. Open the Ollama app or run `ollama serve`,
  then run `python scripts/check_ollama.py` to confirm.
- **"Model 'llama3.2:latest' is not downloaded yet"** — run
  `ollama pull llama3.2:latest`, then check with `ollama list`.
- **Very slow generation** — expected on CPU. Try
  `MODEL_NAME=llama3.2:1b` (after `ollama pull llama3.2:1b`), close
  heavy applications, and keep the laptop plugged in.
- **"Could not collect any real sources"** — the search backends
  could not reach the internet (or were rate-limited). Check your
  connection and run again; the message lists each backend's reason.
  Sources are never invented, so the run stops instead of faking
  references.
- **"Please enter a research topic first."** — the topic box was empty.
- **Feedback required on reject** — write what should change before
  clicking the reject button; the agents use it to revise.
- **Windows PowerShell blocks venv activation** — run once:
  `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then
  `.venv\Scripts\activate` again.

## Interface sections

Use the sidebar to move between: **Home Dashboard** (overview and
session counts), **New Research** (enter topic and optional
instructions; the full flow runs here), **Research Progress**
(stage indicator, research questions, agent activity log),
**Collected Sources** (each source with authors, year, venue and
DOI where available), **Research Summary**, **Human Approval**
(approve, or reject with feedback for a revision), **Final Report**
(download as Markdown or PDF), and **Previous Research History**
(reopen an earlier session and continue or view its report).

## Optional Gemini provider

The default is Ollama and needs no key. To try Google Gemini
instead, get a free key from https://aistudio.google.com/apikey,
copy `.env.example` to `.env`, and set `LLM_PROVIDER=gemini`,
`GOOGLE_API_KEY=<your key>` and optionally `MODEL_NAME`. Never
commit `.env` to GitHub.
