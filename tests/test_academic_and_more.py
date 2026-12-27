"""Tests for academic tools, schemas, retries, history, PDF, Gemini.

External APIs are mocked at the HTTP boundary; no test needs a real
API key or network. Live API checks are done manually and reported
in docs/testing-report.md.
"""

from __future__ import annotations

import json
import py_compile
from pathlib import Path

import pytest
from pydantic import ValidationError

from fakes import FakeLLM, FakeSearchTool
from research_system import academic_tools
from research_system.academic_tools import (
    CrossrefSearchTool,
    DOILookupTool,
    ReferenceVerificationTool,
    SemanticScholarSearchTool,
)
from research_system.agents.supervisor import decide_next_step
from research_system.config import Settings
from research_system.history import HistoryStore
from research_system.llm import (
    GeminiLLM,
    LLMConfigurationError,
    LLMResponseError,
    validate_llm_response,
)
from research_system.report_pdf import markdown_to_pdf
from research_system.schemas import DOIInput, SearchInput, validate_source
from research_system.service import ResearchService
from research_system.state import initial_state, merge_sources
from research_system.tools import ArxivSearchTool, ToolError

# ---------------------------------------------------------------------------
# Academic tool parsing
# ---------------------------------------------------------------------------

_SEMANTIC = {
    "data": [
        {
            "title": "Multi-Agent Systems in Education",
            "authors": [{"name": "Ayesha Khan"}, {"name": "Bilal Ahmed"}],
            "year": 2024,
            "publicationDate": "2024-05-01",
            "abstract": "Agents help learners.",
            "externalIds": {"DOI": "10.1000/xyz123"},
            "url": "https://www.semanticscholar.org/paper/abc",
            "venue": "Journal of AI in Education",
        },
        {"title": "", "authors": []},  # dropped: no title
    ]
}

_CROSSREF = {
    "message": {
        "items": [
            {
                "title": ["A Crossref Paper"],
                "author": [{"given": "Sara", "family": "Malik"}],
                "published": {"date-parts": [[2023, 3, 15]]},
                "DOI": "10.2000/abc.456",
                "URL": "https://doi.org/10.2000/abc.456",
                "abstract": "<jats:p>Findings here.</jats:p>",
                "container-title": ["Proceedings of Testing"],
            }
        ]
    }
}


def test_semantic_scholar_parse_captures_metadata():
    sources = SemanticScholarSearchTool.parse_results(_SEMANTIC, "agents")
    assert len(sources) == 1
    source = sources[0]
    assert source["authors"] == ["Ayesha Khan", "Bilal Ahmed"]
    assert source["year"] == 2024
    assert source["doi"] == "10.1000/xyz123"
    assert source["source_type"] == "semantic_scholar"


def test_crossref_parse_captures_metadata():
    sources = CrossrefSearchTool.parse_results(_CROSSREF, "paper")
    assert len(sources) == 1
    source = sources[0]
    assert source["authors"] == ["Sara Malik"]
    assert source["year"] == 2023
    assert source["published_date"] == "2023-03-15"
    assert source["doi"] == "10.2000/abc.456"
    assert "Findings here." in source["abstract"]


def test_academic_search_validates_input():
    with pytest.raises(ValidationError):
        SearchInput(query="   ")
    with pytest.raises(ValidationError):
        SemanticScholarSearchTool().search("")


def _mock_http(monkeypatch, payload: dict):
    def fake_http_get(url, *, timeout, retries=2, headers=None):
        return json.dumps(payload).encode("utf-8")

    monkeypatch.setattr(academic_tools, "_http_get", fake_http_get)


def test_doi_lookup_mocked(monkeypatch):
    _mock_http(monkeypatch, {"message": _CROSSREF["message"]["items"][0]})
    source = DOILookupTool().lookup("https://doi.org/10.2000/abc.456")
    assert source["title"] == "A Crossref Paper"
    assert source["doi"] == "10.2000/abc.456"


def test_doi_lookup_rejects_malformed_doi():
    with pytest.raises(ValueError):
        DOIInput(doi="not-a-doi")
    with pytest.raises(ValueError):
        DOILookupTool().lookup("hello")


def test_reference_verification_match_and_mismatch(monkeypatch):
    _mock_http(monkeypatch, {"message": _CROSSREF["message"]["items"][0]})
    tool = ReferenceVerificationTool()
    ok = tool.verify(
        "10.2000/abc.456", expected_title="Crossref", expected_author="Malik"
    )
    assert ok.verified is True
    assert ok.matched_authors == ["Sara Malik"]
    bad = tool.verify("10.2000/abc.456", expected_title="Something Else")
    assert bad.verified is False
    assert "title mismatch" in bad.detail


def test_reference_verification_unresolved_is_not_verified(monkeypatch):
    def failing_http_get(url, *, timeout, retries=2, headers=None):
        raise ToolError("Request to api.crossref.org failed: 404")

    monkeypatch.setattr(academic_tools, "_http_get", failing_http_get)
    verdict = ReferenceVerificationTool().verify("10.9999/doesnotexist")
    assert verdict.verified is False
    assert "did not resolve" in verdict.detail


def test_arxiv_parse_captures_authors_date_doi():
    feed = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>https://arxiv.org/abs/2501.00083v1</id>
    <title>AI Agent for Education</title>
    <summary>A multi-agent framework.</summary>
    <published>2025-01-15T00:00:00Z</published>
    <author><name>Jane Doe</name></author>
    <author><name>John Roe</name></author>
    <arxiv:doi>10.48550/arXiv.2501.00083</arxiv:doi>
  </entry>
</feed>"""
    sources = ArxivSearchTool.parse_results(feed, "agents")
    assert sources[0]["authors"] == ["Jane Doe", "John Roe"]
    assert sources[0]["year"] == 2025
    assert sources[0]["doi"] == "10.48550/arXiv.2501.00083"


# ---------------------------------------------------------------------------
# Schemas / state
# ---------------------------------------------------------------------------

def test_validate_source_cleans_and_rejects():
    cleaned = validate_source(
        {"title": "  T  ", "url": "https://e.com", "doi": "https://doi.org/10.1/abc"}
    )
    assert cleaned["title"] == "T"
    assert cleaned["doi"] == "10.1/abc"
    with pytest.raises(ValidationError):
        validate_source({"title": "   "})


def test_merge_sources_dedupes_by_doi():
    a = {"title": "Paper", "url": "https://e.com/1", "doi": "10.1/abc"}
    b = {"title": "Paper copy", "url": "https://other.com/2", "doi": "10.1/ABC"}
    assert len(merge_sources([a], [b])) == 1


def test_state_covers_master_prompt_fields():
    state = initial_state("Topic", instructions="Focus on papers")
    for field in (
        "topic", "instructions", "search_results", "sources", "summary",
        "agent_status", "errors", "retry_counts", "approval_status",
        "human_feedback", "final_report", "metadata",
    ):
        assert field in state


# ---------------------------------------------------------------------------
# Supervisor retry routing + graph-level bounded retry
# ---------------------------------------------------------------------------

def test_supervisor_routes_failed_step_for_retry():
    state = initial_state("Topic", max_retries=1)
    state["failed_step"] = "research"
    state["retry_counts"] = {"research": 1}
    assert decide_next_step(state) == "research"


class _FlakyTool:
    name = "flaky_tool"

    def __init__(self, failures: int) -> None:
        self.failures = failures
        self.calls = 0
        self._inner = FakeSearchTool()

    def search(self, query, max_results=5):
        self.calls += 1
        if self.calls <= self.failures:
            raise ToolError("transient network failure")
        return self._inner.search(query, max_results=max_results)


def _service(tmp_path, tool) -> ResearchService:
    settings = Settings(
        checkpoint_db=str(tmp_path / "checkpoints.db"),
        max_sources=3,
        max_retries=1,
    )
    return ResearchService(settings, llm=FakeLLM(), search_tool=tool)


def test_graph_retries_transient_research_failure(tmp_path):
    tool = _FlakyTool(failures=1)
    service = _service(tmp_path, tool)
    thread_id, paused = service.start("Ocean tides")
    assert tool.calls == 0  # tools must not run before approval
    state = service.resume(thread_id, "approve")
    assert tool.calls == 2
    assert state["draft_report"]
    assert state["retry_counts"]["research"] == 1
    assert state["errors"]


def test_graph_reraises_after_retry_budget_exhausted(tmp_path):
    tool = _FlakyTool(failures=99)
    service = _service(tmp_path, tool)
    thread_id, _paused = service.start("Ocean tides")
    with pytest.raises(ToolError, match="transient"):
        service.resume(thread_id, "approve")
    assert tool.calls == 2  # first attempt + one bounded retry


# ---------------------------------------------------------------------------
# History persistence
# ---------------------------------------------------------------------------

def test_history_store_roundtrip(tmp_path):
    store = HistoryStore(tmp_path / "history.db")
    store.record("t1", {"topic": "Agents", "status": "completed",
                        "final_report": "# Report"})
    store.record("t1", {"topic": "Agents", "status": "completed",
                        "final_report": "# Report v2"})
    sessions = store.list_sessions()
    assert len(sessions) == 1
    assert sessions[0]["topic"] == "Agents"
    assert sessions[0]["has_final"] == 1
    assert store.get_session("t1")["final_report"] == "# Report v2"
    assert store.get_session("missing") is None


def test_service_records_and_reopens_history(tmp_path):
    service = _service(tmp_path, FakeSearchTool())
    thread_id, _state = service.start("Ocean tides")
    service.resume(thread_id, "approve")  # approve tool execution
    state = service.resume(thread_id, "approve")  # approve draft
    assert state["final_report"]
    history = service.list_history()
    assert history and history[0]["thread_id"] == thread_id
    reopened = service.reopen(thread_id)
    assert reopened["final_report"]


# ---------------------------------------------------------------------------
# PDF + Gemini + LLM validation + Streamlit compile
# ---------------------------------------------------------------------------

def test_markdown_to_pdf_produces_real_pdf():
    pdf = markdown_to_pdf(
        "# Report — Test\n\n## Executive Summary\n\n- Point one [1]\n\nText.",
        title="Report",
    )
    assert pdf.startswith(b"%PDF")
    assert len(pdf) > 500


def test_gemini_is_optional_and_requires_key():
    settings = Settings(llm_provider="gemini")
    assert settings.active_model == settings.model_name
    with pytest.raises(LLMConfigurationError, match="GOOGLE_API_KEY"):
        GeminiLLM(settings)
    # Ollama remains the default provider.
    assert Settings().llm_provider == "ollama"


def test_empty_llm_response_is_an_error():
    with pytest.raises(LLMResponseError):
        validate_llm_response("   ", "Ollama")
    assert validate_llm_response("hello", "Ollama") == "hello"


def test_streamlit_app_compiles():
    app = Path(__file__).resolve().parents[1] / "streamlit_app.py"
    py_compile.compile(str(app), doraise=True)
