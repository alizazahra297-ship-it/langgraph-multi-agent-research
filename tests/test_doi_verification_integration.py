"""DOI lookup / reference verification integrated into the workflow.

Proves the teacher's HITL rule for the verification tools too: no
search backend and no DOI/verification call executes before explicit
human approval, and after approval collected DOI references are
verified, enriched in state, and marked in the report references.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from fakes import FakeLLM
from research_system.agents.research import ResearchAgent
from research_system.config import Settings
from research_system.schemas import ReferenceVerification
from research_system.service import ResearchService
from research_system.state import Source, merge_sources
from research_system.tools import format_citations


class _CountingSearchTool:
    name = "counting_search_tool"
    backend_names = ["semantic_scholar_search_tool", "crossref_search_tool"]

    def __init__(self) -> None:
        self.calls = 0

    def search(self, query, max_results=5):
        self.calls += 1
        return [
            Source(
                title="Verified Paper",
                url="https://doi.org/10.1000/verified.1",
                snippet="A real paper.",
                source_type="crossref",
                query=query,
                authors=["Ada Lovelace"],
                year=2024,
                doi="10.1000/verified.1",
            ),
            Source(
                title="Unresolved Paper",
                url="https://doi.org/10.1000/missing.2",
                snippet="A paper whose DOI does not resolve.",
                source_type="semantic_scholar",
                query=query,
                authors=["Alan Turing"],
                year=2023,
                doi="10.1000/missing.2",
            ),
            Source(
                title="Background Page",
                url="https://en.wikipedia.org/wiki/Multi-agent_system",
                snippet="Background.",
                source_type="wikipedia",
                query=query,
            ),
        ][:max_results]


class _CountingVerifier:
    name = "reference_verification_tool"

    def __init__(self) -> None:
        self.calls: list[str] = []

    def verify(self, doi, *, expected_title="", expected_author=""):
        self.calls.append(doi)
        if doi == "10.1000/verified.1":
            return ReferenceVerification(
                doi=doi, verified=True, status="verified",
                resolved_url=f"https://doi.org/{doi}",
                matched_title="Verified Paper",
                matched_authors=["Ada Lovelace"], year=2024,
                detail="DOI resolves and metadata matches.",
            )
        return ReferenceVerification(
            doi=doi, verified=False, status="unresolved",
            detail="DOI did not resolve: not found",
        )


def _service(tmp_path):
    search = _CountingSearchTool()
    verifier = _CountingVerifier()
    settings = Settings(
        checkpoint_db=str(tmp_path / "checkpoints.db"), max_sources=3
    )
    service = ResearchService(
        settings, llm=FakeLLM(), search_tool=search,
        verification_tool=verifier,
    )
    return service, search, verifier


def test_no_external_tool_runs_before_approval(tmp_path):
    service, search, verifier = _service(tmp_path)
    _thread_id, paused = service.start("AI agents in education")

    interrupt = service.pending_interrupt(paused)
    assert interrupt["type"] == "tool_approval"
    planned = [p["tool"] for p in interrupt["planned_tools"]]
    assert "doi_lookup_tool" in planned
    assert "reference_verification_tool" in planned
    assert search.calls == 0
    assert verifier.calls == []


def test_reject_executes_no_search_or_verification(tmp_path):
    service, search, verifier = _service(tmp_path)
    thread_id, _paused = service.start("AI agents in education")
    stopped = service.resume(thread_id, "reject", "Do not run tools.")
    assert search.calls == 0
    assert verifier.calls == []
    assert stopped["status"] == "stopped_by_reviewer"


def test_verification_enriches_sources_and_references(tmp_path):
    service, search, verifier = _service(tmp_path)
    thread_id, _paused = service.start("AI agents in education")
    draft_state = service.resume(thread_id, "approve")

    assert search.calls == 1
    assert sorted(verifier.calls) == [
        "10.1000/missing.2", "10.1000/verified.1",
    ]
    by_title = {s["title"]: s for s in draft_state["sources"]}
    assert by_title["Verified Paper"]["verification_status"] == "verified"
    assert by_title["Unresolved Paper"]["verification_status"] == "unresolved"
    assert by_title["Background Page"]["verification_status"] == "not_checked"
    assert draft_state["verification_summary"] == {
        "verified": 1, "unverified": 0, "unresolved": 1, "not_checked": 1,
    }
    assert any(
        "Reference verification (DOI lookup) checked 2" in entry
        for entry in draft_state["activity_log"]
    )
    references = draft_state["draft_report"].split("## References", 1)[1]
    assert "[DOI verified]" in references
    assert "[DOI unresolved]" in references

    final = service.resume(thread_id, "approve")
    assert final["status"] == "completed"
    assert "[DOI verified]" in final["final_report"]


def test_verify_sources_bounded_and_failure_honest():
    class ExplodingVerifier:
        name = "reference_verification_tool"

        def verify(self, doi, *, expected_title="", expected_author=""):
            raise RuntimeError("network down")

    agent = ResearchAgent(
        FakeLLM(), _CountingSearchTool(),
        verification_tool=ExplodingVerifier(), max_doi_verifications=1,
    )
    sources = [
        Source(title="A", doi="10.1000/a.1", url="https://doi.org/10.1000/a.1"),
        Source(title="B", doi="10.1000/b.2", url="https://doi.org/10.1000/b.2"),
        Source(title="C", url="https://example.com/c"),
    ]
    enriched, summary, _log = agent.verify_sources(sources)
    # Bounded to 1 check; the exploding call is recorded as unresolved,
    # never as verified, and does not crash the run.
    assert enriched[0]["verification_status"] == "unresolved"
    assert "network down" in enriched[0]["verification_detail"]
    assert enriched[1]["verification_status"] == "not_checked"
    assert enriched[2]["verification_status"] == "not_checked"
    assert summary == {
        "verified": 0, "unverified": 0, "unresolved": 1, "not_checked": 2,
    }


def test_merge_sources_enriches_duplicate_verification():
    existing = [Source(title="Paper", doi="10.1000/x.1",
                       url="https://doi.org/10.1000/x.1")]
    update = [Source(title="Paper (other copy)", doi="10.1000/x.1",
                     verification_status="verified",
                     verification_detail="DOI resolves and metadata matches.")]
    merged = merge_sources(existing, update)
    assert len(merged) == 1
    assert merged[0]["title"] == "Paper"  # first record stays canonical
    assert merged[0]["verification_status"] == "verified"


def test_format_citations_marks_verification():
    text = format_citations([
        Source(title="Good", doi="10.1000/g.1",
               url="https://doi.org/10.1000/g.1",
               verification_status="verified"),
        Source(title="Bad", doi="10.1000/b.2",
               url="https://doi.org/10.1000/b.2",
               verification_status="unverified"),
    ])
    assert "[DOI verified]" in text
    assert "[DOI metadata mismatch]" in text


def test_streamlit_secrets_loader(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    import streamlit_app

    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("MODEL_NAME", "already-set-model")
    streamlit_app._load_streamlit_secrets(
        {"LLM_PROVIDER": "gemini", "GOOGLE_API_KEY": "test-key",
         "MODEL_NAME": "secret-model", "UNRELATED": "ignored"}
    )
    assert os.environ["LLM_PROVIDER"] == "gemini"
    assert os.environ["GOOGLE_API_KEY"] == "test-key"
    # Existing environment wins over secrets.
    assert os.environ["MODEL_NAME"] == "already-set-model"
    assert "UNRELATED" not in os.environ


_RESTART_SCRIPT = '''
import sys
sys.path.insert(0, "src")
sys.path.insert(0, "tests")
from fakes import FakeLLM, FakeSearchTool
from research_system.config import Settings
from research_system.service import ResearchService

mode, db_path, thread_id = sys.argv[1], sys.argv[2], sys.argv[3]
settings = Settings(checkpoint_db=db_path, max_sources=3)
service = ResearchService(settings, llm=FakeLLM(), search_tool=FakeSearchTool())
if mode == "start":
    tid, paused = service.start("Checkpoint restart topic", thread_id=thread_id)
    print("PAUSED", service.pending_interrupt(paused)["type"], paused["status"])
elif mode == "approve_tools":
    state = service.resume(thread_id, "approve")
    print("PAUSED", service.pending_interrupt(state)["type"], bool(state.get("draft_report")))
elif mode == "approve_draft":
    state = service.resume(thread_id, "approve")
    print("FINAL", state["status"], bool(state.get("final_report")))
'''


def test_checkpoint_pause_survives_process_restart(tmp_path):
    """Pause in one OS process, resume in later separate processes."""
    root = Path(__file__).resolve().parents[1]
    script = tmp_path / "restart_check.py"
    script.write_text(_RESTART_SCRIPT)
    db_path = str(tmp_path / "restart.db")
    thread_id = "restart-thread-1"

    def run(mode: str) -> str:
        proc = subprocess.run(
            [sys.executable, str(script), mode, db_path, thread_id],
            cwd=root, capture_output=True, text=True, timeout=120,
        )
        assert proc.returncode == 0, proc.stderr
        return proc.stdout.strip()

    # Process 1: start, pauses BEFORE tool execution, then exits.
    assert run("start") == "PAUSED tool_approval supervisor_routed_to_tool_approval"
    # Process 2 (fresh interpreter): resumes from SQLite, approves
    # tools, pauses again with the draft, then exits.
    assert run("approve_tools") == "PAUSED human_review True"
    # Process 3: approves the draft and finalises from the checkpoint.
    assert run("approve_draft") == "FINAL completed True"


def test_pdf_export_long_report_with_doi_references():
    """Regression: real Ollama E2E report crashed PDF export with
    FPDFException 'Not enough horizontal space' because multi_cell
    left the cursor drifting right after each line."""
    from research_system.report_pdf import markdown_to_pdf

    lines = ["# Report", "", "## Executive Summary", ""]
    for i in range(30):
        lines.append(f"- **Field {i}:** value {i} with some descriptive text")
    lines += ["", "## References", ""]
    for i in range(10):
        lines.append(
            f"{i + 1}. Author {i}. (2011). A long reference title about "
            "multi-agent systems in education. DOI: "
            "10.4018/978-1-60960-080-8.ch002. [DOI verified] "
            "https://doi.org/10.4018/978-1-60960-080-8.ch002"
        )
    pdf = markdown_to_pdf("\n".join(lines), title="Report")
    assert pdf.startswith(b"%PDF")
    assert len(pdf) > 1000
