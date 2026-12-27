# GitHub and Deployment Guide

This project has **two run modes**, and understanding the difference
matters for submission:

| | Local run (required path) | Public web hosting (deployed link) |
|---|---|---|
| LLM | **Ollama** on the laptop (`llama3.2:latest`, no API key, no cost) | **Google Gemini** via API key in host secrets |
| Where | Student/friend laptop, viva demonstration | Streamlit Community Cloud |
| Checkpointing | SQLite file kept on disk — paused workflows survive restarts | SQLite on ephemeral cloud disk — recreated on app restart |
| Why | Teacher requirement: manual approval interrupts + local Ollama generation | A cloud server cannot reach Ollama running on a laptop |

The same code supports both. Only configuration changes
(`LLM_PROVIDER`); agents, tools, approval interrupts and
checkpointing are identical.

## 1. Local Ollama run (viva / friend's laptop)

1. Install Ollama from <https://ollama.com> and start it.
2. Download the model once: `ollama pull llama3.2:latest`
   (slower machines may set `MODEL_NAME=llama3.2:1b` in `.env`
   after pulling that model instead).
3. In the project folder:

   ```bash
   python -m venv .venv
   .venv\Scripts\activate        # Windows; macOS/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   python scripts/check_ollama.py --prompt
   streamlit run streamlit_app.py
   ```

4. Enter a topic, **approve tool execution**, review sources and
   the draft, **approve the draft**, download the report
   (Markdown/PDF). Internet must be on for real sources; Ollama
   must stay running throughout.

No API key is needed for this path — not for Ollama and not for
the research sources (Semantic Scholar, Crossref, arXiv, Wikipedia,
DuckDuckGo, DOI lookup/verification).

## 2. Create the GitHub repository and push

Publishing requires the project owner's own GitHub account — no
repository has been created or pushed yet.

1. Sign in to GitHub and create a new **empty** repository (no
   README, no `.gitignore`, no license — this project already has
   its own files). Suggested name: `langgraph-multi-agent-research`.
2. Decide on a license before making the repository public (see
   the License section of the README) and add a `LICENSE` file if
   you choose one.
3. From the project folder:

   ```bash
   git init
   git add .
   git commit -m "Project 3: LangGraph multi-agent system with human-in-the-loop"
   git branch -M main
   git remote add origin https://github.com/<your-username>/langgraph-multi-agent-research.git
   git push -u origin main
   ```

Safety checks already in place: `.gitignore` excludes `.env`,
`.streamlit/secrets.toml`, virtual environments, caches and the
SQLite checkpoint database, so secrets and runtime data are not
committed. `.env.example` and `.streamlit/secrets.toml.example`
document variables without real keys.

`.github/workflows/tests.yml` runs on every push/pull request: it
installs the package on Python 3.11 and 3.12, runs the full pytest
suite (LLM/search mocked at the boundary — no secrets, Ollama
server, or network needed in CI), and smoke-checks that
`streamlit_app.py` compiles.

## 3. Deploy the public web app (Streamlit Community Cloud + Gemini)

This produces the **Web app link** for the teacher's submission box.

1. Push the repository to GitHub (step 2 above).
2. Create a free Gemini API key at
   <https://aistudio.google.com/apikey>.
3. At <https://share.streamlit.io>, choose **New app**, select the
   repository, the `main` branch, and `streamlit_app.py` as the
   main file. Dependencies install automatically from
   `requirements.txt`.
4. In **Advanced settings → Secrets**, paste:

   ```toml
   LLM_PROVIDER = "gemini"
   GOOGLE_API_KEY = "your-real-key-here"
   MODEL_NAME = "gemini-2.5-flash"
   ```

   (Template: `.streamlit/secrets.toml.example`. The app copies
   Streamlit secrets into its configuration automatically; real
   environment variables take precedence. Never commit a real
   `.streamlit/secrets.toml` or `.env`.)
5. Click **Deploy**, open the app URL, and run one topic end to
   end (approve tool execution, then approve the draft) to confirm
   the deployed copy works.
6. Submit that URL as the **Web app** link and the repository URL
   as the **GitHub repository** link.

### Deployment limitations (state these honestly)

- The deployed copy uses Gemini because **cloud hosting cannot
  reach a laptop's Ollama**. The teacher-required Ollama
  demonstration is the local run in section 1.
- Streamlit Community Cloud's filesystem is **ephemeral**: the
  SQLite checkpoint/history database is recreated when the app
  restarts, so in-progress reviews do not survive a cloud restart.
  Checkpoint persistence across restarts applies to local or
  self-hosted runs where the database file is kept.
- Gemini free-tier rate limits apply to the deployed copy; source
  APIs (especially unauthenticated Semantic Scholar) can also
  rate-limit. Failures are shown honestly in the UI; other source
  backends still contribute.
