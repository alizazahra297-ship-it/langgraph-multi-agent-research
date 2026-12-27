"""Streamlit web interface for the multi-agent research system.

Run locally with::

    streamlit run streamlit_app.py

By default the agents generate text with a local Ollama server
(model ``llama3.2:latest``); run ``python scripts/check_ollama.py``
first to verify Ollama is installed, running, and has the model.
Google Gemini is an optional alternative provider
(``LLM_PROVIDER=gemini`` + ``GOOGLE_API_KEY`` in ``.env``).

Sections (sidebar navigation): Home Dashboard, New Research,
Research Progress, Collected Sources, Research Summary, Human
Approval, Final Report, and Previous Research History. Every
section is connected to the real LangGraph backend; state is
checkpointed in SQLite, so a paused review and the session history
survive an app restart.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Make the src/ layout importable when running without installation.
sys.path.insert(0, str(Path(__file__).parent / "src"))

import streamlit as st  # noqa: E402

from research_system.config import Settings  # noqa: E402
from research_system.llm import LLMConfigurationError, OllamaUnavailableError  # noqa: E402
from research_system.report_pdf import markdown_to_pdf  # noqa: E402
from research_system.service import ResearchService  # noqa: E402
from research_system.tools import ToolError  # noqa: E402

SECTIONS = [
    "Home Dashboard",
    "New Research",
    "Research Progress",
    "Collected Sources",
    "Research Summary",
    "Human Approval",
    "Final Report",
    "Previous Research History",
]

# (stage key, label) in workflow order, for the progress indicator.
STAGES = [
    ("started", "Topic received"),
    ("tool_approval", "Human approval before tool execution"),
    ("research", "Research Agent collects sources"),
    ("summarize", "Summarization Agent drafts report"),
    ("human_review", "Human approval"),
    ("completed", "Final report"),
]


_SECRET_KEYS = (
    "LLM_PROVIDER", "OLLAMA_BASE_URL", "OLLAMA_MODEL", "GOOGLE_API_KEY",
    "MODEL_NAME", "LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL",
    "TAVILY_API_KEY", "SEMANTIC_SCHOLAR_API_KEY", "DATABASE_PATH",
)


def _load_streamlit_secrets(secrets=None) -> None:
    """Copy Streamlit secrets into the environment (cloud deployment).

    Local runs use Ollama and need no secrets. On Streamlit
    Community Cloud the optional Gemini key is provided through
    secrets; environment variables already set take precedence.
    ``secrets`` is injectable so this logic is unit-testable.
    """
    if secrets is None:
        try:
            secrets = st.secrets
        except Exception:
            return
    for key in _SECRET_KEYS:
        if key not in os.environ:
            try:
                value = secrets.get(key)  # type: ignore[attr-defined]
            except Exception:
                value = None
            if value:
                os.environ[key] = str(value)


@st.cache_resource
def get_service() -> ResearchService:
    """Create one shared service (and SQLite checkpointer) per process."""
    _load_streamlit_secrets()
    return ResearchService(Settings.from_env())


def _store(thread_id: str, state: dict) -> None:
    st.session_state["thread_id"] = thread_id
    st.session_state["state"] = state


def _current() -> tuple[str | None, dict]:
    return st.session_state.get("thread_id"), st.session_state.get("state") or {}


def _provider_banner(service: ResearchService) -> None:
    settings = service.settings
    if settings.llm_provider == "ollama":
        st.success(
            f"Ollama mode: agents generate locally with model "
            f"`{settings.ollama_model}` at {settings.ollama_base_url} "
            f"(no API key, no cost). If a run fails, check Ollama is "
            f"running and run `python scripts/check_ollama.py`."
        )
    elif settings.llm_provider == "gemini":
        st.info(
            f"Gemini mode (optional provider): model `{settings.model_name}` "
            f"via Google Gemini API. The default/required path is local Ollama."
        )
    else:
        st.info(
            f"Hosted LLM mode: model `{settings.llm_model}` via an "
            f"OpenAI-compatible API. (The required/default path is local Ollama.)"
        )
    st.caption(
        "Sources are collected live from Semantic Scholar, Crossref, arXiv, "
        "Wikipedia and "
        + ("Tavily." if settings.web_search_enabled else "DuckDuckGo.")
        + " No API key is needed for sources; internet is required. "
        "Citations link to the real collected URLs/DOIs."
    )


def _agent_cards() -> None:
    card1, card2, card3 = st.columns(3)
    card1.markdown(
        '<div class="agent-card"><b>Supervisor Agent</b>'
        "<p>Coordinates the workflow, routes each step, and retries "
        "failed steps within a bounded budget.</p></div>",
        unsafe_allow_html=True,
    )
    card2.markdown(
        '<div class="agent-card"><b>Research Agent</b>'
        "<p>Plans questions and collects academic sources with authors, "
        "dates and DOIs where available.</p></div>",
        unsafe_allow_html=True,
    )
    card3.markdown(
        '<div class="agent-card"><b>Summarization Agent</b>'
        "<p>Compares findings across sources and writes the structured "
        "report with citations and references.</p></div>",
        unsafe_allow_html=True,
    )
    st.write("")


def _progress(state: dict) -> None:
    """Workflow progress indicator derived from the real state."""
    status = str(state.get("status", ""))
    if state.get("final_report"):
        done_up_to = 5
    elif state.get("draft_report"):
        done_up_to = 4
    elif state.get("sources"):
        done_up_to = 3
    elif state.get("tool_approval_status") == "approved":
        done_up_to = 2
    elif state.get("topic"):
        done_up_to = 1
    else:
        done_up_to = 0
    st.progress(done_up_to / len(STAGES))
    for index, (_key, label) in enumerate(STAGES):
        mark = "✅" if index < done_up_to else ("⏳" if index == done_up_to else "⬜")
        st.write(f"{mark} {label}")
    st.caption(
        f"Status: `{status or 'not started'}` · "
        f"Approval: `{state.get('approval_status', 'pending')}` · "
        f"Revisions: {state.get('revision_count', 0)}"
    )
    questions = state.get("research_questions") or []
    if questions:
        with st.expander("Research questions", expanded=False):
            for question in questions:
                st.write(f"- {question}")
    log = state.get("activity_log") or []
    if log:
        with st.expander("Agent activity log", expanded=True):
            for entry in log:
                st.write(f"- {entry}")
    errors = state.get("errors") or []
    if errors:
        with st.expander("Errors / retries", expanded=False):
            for entry in errors:
                st.write(f"- {entry}")


def _sources(state: dict) -> None:
    sources = state.get("sources") or []
    if not sources:
        st.info("No sources collected yet. Start a run in New Research.")
        return
    st.subheader(f"Collected sources ({len(sources)})")
    verification_summary = state.get("verification_summary") or {}
    if verification_summary:
        st.caption(
            "DOI reference verification: "
            f"{verification_summary.get('verified', 0)} verified · "
            f"{verification_summary.get('unverified', 0)} metadata "
            f"mismatch · {verification_summary.get('unresolved', 0)} "
            f"unresolved · {verification_summary.get('not_checked', 0)} "
            "not checked"
        )
    for index, source in enumerate(sources, start=1):
        authors = source.get("authors") or []
        meta = [str(source.get("source_type", "web"))]
        if authors:
            meta.append(", ".join(authors[:3]) + (" et al." if len(authors) > 3 else ""))
        if source.get("year"):
            meta.append(str(source["year"]))
        if source.get("venue"):
            meta.append(str(source["venue"]))
        if source.get("doi"):
            meta.append(f"DOI: {source['doi']}")
        verification_status = str(source.get("verification_status") or "")
        verification_badge = {
            "verified": "✅ DOI verified",
            "unverified": "⚠️ DOI metadata mismatch",
            "unresolved": "❌ DOI unresolved",
            "not_checked": "DOI not checked",
        }.get(verification_status, "")
        if verification_badge:
            meta.append(verification_badge)
        st.markdown(
            f"**[{index}] {source.get('title', 'Untitled')}**  \n"
            f"{' · '.join(meta)}  \n"
            f"{source.get('snippet', '')}  \n"
            f"{source.get('url', '')}"
        )
        if source.get("verification_detail"):
            st.caption(
                f"Reference verification: {source['verification_detail']}"
            )
        st.divider()


def _approval(service: ResearchService, thread_id: str, state: dict) -> None:
    # First approval point (teacher requirement): BEFORE any external
    # research tool executes, show exactly what will be called.
    if (
        state.get("tool_approval_status") == "pending"
        and state.get("planned_tools")
        and not state.get("sources")
    ):
        st.subheader("Approval required before tool execution")
        st.warning(
            "No research tools have run yet. Review the planned tool "
            "execution below, then approve or reject it."
        )
        for question in state.get("research_questions") or []:
            st.write(f"- {question}")
        for planned in state.get("planned_tools") or []:
            st.markdown(
                f"- **{planned.get('tool', '')}** — query: "
                f"`{planned.get('query', '')}`  \n"
                f"{planned.get('purpose', '')}"
            )
        tool_feedback = st.text_area(
            "Feedback (optional if you reject tool execution)",
            placeholder="Why should these tools not run?",
            key="tool_approval_feedback",
        )
        approve_col, reject_col = st.columns(2)
        if approve_col.button("Approve tool execution", type="primary"):
            try:
                with st.spinner("Tools approved — agents are researching…"):
                    _store(thread_id, service.resume(thread_id, "approve"))
            except (OllamaUnavailableError, ToolError, LLMConfigurationError) as exc:
                st.error(str(exc))
            else:
                st.rerun()
        if reject_col.button("Reject tool execution"):
            _store(
                thread_id,
                service.resume(thread_id, "reject", tool_feedback),
            )
            st.rerun()
        return

    draft = state.get("draft_report") or ""
    if state.get("final_report"):
        st.success("This report is already approved and finalised.")
        return
    if not draft:
        st.info("No draft yet. Start a run in New Research.")
        return
    st.subheader("Draft report — your review is needed")
    st.markdown(draft)
    feedback = st.text_area(
        "Feedback (required only if you reject the draft)",
        placeholder="What should the agents change?",
        key="approval_feedback",
    )
    approve_col, reject_col = st.columns(2)
    if approve_col.button("Approve and finalise", type="primary"):
        with st.spinner("Finalising…"):
            _store(thread_id, service.resume(thread_id, "approve"))
        st.rerun()
    if reject_col.button("Reject and request revision"):
        if not feedback.strip():
            st.error("Please write feedback so the agents know what to change.")
        else:
            try:
                with st.spinner("Agents are revising the draft…"):
                    _store(
                        thread_id,
                        service.resume(thread_id, "reject", feedback),
                    )
            except (OllamaUnavailableError, ToolError, LLMConfigurationError) as exc:
                st.error(str(exc))
            else:
                st.rerun()


def _final_report(state: dict) -> None:
    final = state.get("final_report") or ""
    if not final:
        st.info("No final report yet. Approve a draft in Human Approval first.")
        return
    st.subheader("Final report")
    st.markdown(final)
    md_col, pdf_col = st.columns(2)
    md_col.download_button(
        "Download report (Markdown)",
        data=final,
        file_name="research-report.md",
        mime="text/markdown",
    )
    try:
        pdf_bytes = markdown_to_pdf(
            final, title=f"Research Report: {state.get('topic', '')}"
        )
    except RuntimeError as exc:
        pdf_col.error(str(exc))
    else:
        pdf_col.download_button(
            "Download report (PDF)",
            data=pdf_bytes,
            file_name="research-report.pdf",
            mime="application/pdf",
        )


def main() -> None:
    st.set_page_config(page_title="Multi-Agent Research Assistant", layout="wide")
    st.markdown(
        """
        <style>
        .stApp { background: linear-gradient(180deg, #f7f9fc 0%, #ffffff 220px); }
        h1 { color: #14304d; letter-spacing: -0.5px; }
        h2, h3 { color: #1b4f72; }
        div[data-testid="stForm"] {
            background: #ffffff; border: 1px solid #d9e4ee;
            border-radius: 14px; padding: 18px 20px;
            box-shadow: 0 4px 18px rgba(20, 48, 77, 0.07);
        }
        .agent-card {
            background: #ffffff; border: 1px solid #d9e4ee;
            border-top: 4px solid #1b7f8e; border-radius: 12px;
            padding: 14px 16px; min-height: 104px;
            box-shadow: 0 3px 12px rgba(20, 48, 77, 0.06);
        }
        .agent-card b { color: #14304d; font-size: 1.02rem; }
        .agent-card p { color: #4a6076; font-size: 0.92rem; margin: 6px 0 0 0; }
        button[kind="primary"] { background-color: #1b7f8e; border-color: #1b7f8e; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("LangGraph Multi-Agent Research Assistant")
    st.caption(
        "Supervisor, Research, and Summarization agents generate a "
        "structured report; you approve or reject the draft before it "
        "is finalised."
    )

    service = get_service()
    _provider_banner(service)

    section = st.sidebar.radio("Sections", SECTIONS)
    thread_id, state = _current()

    if section == "Home Dashboard":
        _agent_cards()
        history = service.list_history()
        completed = sum(1 for row in history if row.get("has_final"))
        col1, col2, col3 = st.columns(3)
        col1.metric("Research sessions", len(history))
        col2.metric("Completed reports", completed)
        col3.metric("Active model", service.settings.active_model)
        st.write(
            "Start in **New Research**, watch the agents in "
            "**Research Progress**, inspect **Collected Sources**, "
            "review in **Human Approval**, then download the "
            "**Final Report** as Markdown or PDF. Earlier runs are in "
            "**Previous Research History**."
        )
        if thread_id:
            st.caption(f"Current session thread ID: `{thread_id}`")
        return

    if section == "Previous Research History":
        history = service.list_history()
        if not history:
            st.info("No previous research sessions yet.")
            return
        for row in history:
            label = (
                f"{row['topic']} — {row['status']} "
                f"(updated {row['updated_at']})"
            )
            col_text, col_btn = st.columns([5, 1])
            col_text.write(label)
            if col_btn.button("Reopen", key=f"reopen-{row['thread_id']}"):
                reopened = service.reopen(row["thread_id"])
                _store(row["thread_id"], reopened)
                st.success(
                    "Session reopened. Use Research Progress / Human "
                    "Approval / Final Report sections to continue."
                )
                st.rerun()
        return

    if section == "New Research":
        _agent_cards()
        with st.form("topic_form"):
            topic = st.text_input(
                "Research topic",
                placeholder="e.g. Applications of multi-agent systems in education",
            )
            instructions = st.text_area(
                "Research instructions (optional)",
                placeholder="e.g. Focus on recent academic papers and limitations",
            )
            submitted = st.form_submit_button("Run research")
        if submitted:
            if not topic.strip():
                st.error("Please enter a research topic first.")
            else:
                try:
                    with st.spinner(
                        "Agents are researching and drafting… "
                        "(local Ollama generation can take a few minutes "
                        "on CPU — please wait)"
                    ):
                        new_thread, new_state = service.start(
                            topic, instructions=instructions
                        )
                except (
                    OllamaUnavailableError,
                    ToolError,
                    LLMConfigurationError,
                ) as exc:
                    st.error(str(exc))
                else:
                    _store(new_thread, new_state)
                    thread_id, state = new_thread, new_state
        if not state or not thread_id:
            st.write("Enter a topic above to start a research run.")
            return
        st.caption(f"Thread ID: `{thread_id}`")
        _progress(state)
        _sources(state)
        if state.get("final_report"):
            _final_report(state)
        else:
            _approval(service, thread_id, state)
        return

    # Remaining sections operate on the current session.
    if not state or not thread_id:
        st.info("No active session yet. Start one in New Research, or "
                "reopen one from Previous Research History.")
        return
    st.caption(f"Thread ID: `{thread_id}` · Topic: {state.get('topic', '')}")
    if section == "Research Progress":
        _progress(state)
    elif section == "Collected Sources":
        _sources(state)
    elif section == "Research Summary":
        findings = state.get("findings") or state.get("summary") or ""
        if findings:
            st.subheader("Research summary / findings")
            st.markdown(findings)
        else:
            st.info("No summary yet for this session.")
        _sources(state)
    elif section == "Human Approval":
        _approval(service, thread_id, state)
    elif section == "Final Report":
        _final_report(state)


if __name__ == "__main__":
    main()
