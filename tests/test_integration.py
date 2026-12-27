"""Integration tests: full graph runs, HITL paths, checkpoint resume.

LLM and search are test doubles injected at the boundary; state is
checkpointed in a temporary SQLite database. No Ollama, no network.
"""

import pytest

from fakes import FakeLLM, FakeSearchTool
from research_system.config import Settings
from conftest import start_and_approve_tools
from research_system.service import ResearchService


def test_full_run_pauses_for_human_review(service):
    thread_id, state = start_and_approve_tools(
        service, "Applications of AI in healthcare"
    )

    interrupt = service.pending_interrupt(state)
    assert interrupt is not None
    assert interrupt["type"] == "human_review"
    assert state["draft_report"]
    assert state["sources"]
    assert state["research_questions"]
    assert not state.get("final_report")
    assert service.is_waiting_for_review(thread_id) is True


def test_approve_path_finalises_report(service):
    thread_id, _ = start_and_approve_tools(service, "Renewable energy storage")
    final = service.resume(thread_id, "approve")

    assert final["status"] == "completed"
    assert final["final_report"]
    assert "## References" in final["final_report"]
    assert service.pending_interrupt(final) is None
    assert service.is_waiting_for_review(thread_id) is False
    # Activity log shows all three agents plus the human decision.
    log = "\n".join(final["activity_log"])
    assert "Supervisor Agent" in log
    assert "Research Agent" in log
    assert "Summarization Agent" in log
    assert "Human reviewer decision: approve" in log


def test_reject_then_revise_then_approve(service):
    thread_id, _ = start_and_approve_tools(service, "Smart traffic management")

    revised = service.resume(
        thread_id, "reject", "Add more detail about limitations."
    )
    # The revised draft pauses for review again.
    assert service.pending_interrupt(revised) is not None
    assert revised["revision_count"] == 1
    assert "Add more detail about limitations." in revised["draft_report"]

    final = service.resume(thread_id, "approve")
    assert final["status"] == "completed"
    assert final["revision_count"] == 1
    assert final["final_report"]


def test_revision_limit_finalises_with_note(tmp_path):
    settings = Settings(
        checkpoint_db=str(tmp_path / "limit.db"),
        max_revisions=1,
        max_sources=2,
    )
    service = ResearchService(settings, llm=FakeLLM(), search_tool=FakeSearchTool())
    thread_id, _ = start_and_approve_tools(service, "Urban green spaces")

    revised = service.resume(thread_id, "reject", "Needs more depth.")
    assert service.pending_interrupt(revised) is not None

    # Second rejection hits the limit: finalised with an explanatory note.
    final = service.resume(thread_id, "reject", "Still not deep enough.")
    assert final["status"] == "completed"
    assert "revision limit was reached" in final["final_report"]
    assert "Still not deep enough." in final["final_report"]


def test_checkpoint_resume_after_restart(tmp_path):
    """A brand-new service/graph on the same DB resumes a paused thread."""
    db_path = str(tmp_path / "restart.db")
    settings = Settings(checkpoint_db=db_path, max_sources=2)

    first_service = ResearchService(settings, llm=FakeLLM(), search_tool=FakeSearchTool())
    thread_id, paused = start_and_approve_tools(
        first_service, "Quantum computing basics"
    )
    assert first_service.pending_interrupt(paused) is not None
    draft_before = paused["draft_report"]

    # Simulate a process restart: new service, new graph, same SQLite file.
    second_service = ResearchService(settings, llm=FakeLLM(), search_tool=FakeSearchTool())
    restored = second_service.get_state(thread_id)
    assert restored["topic"] == "Quantum computing basics"
    assert restored["draft_report"] == draft_before
    assert second_service.is_waiting_for_review(thread_id) is True

    final = second_service.resume(thread_id, "approve")
    assert final["status"] == "completed"
    assert final["final_report"]


def test_threads_are_isolated(service):
    thread_a, _ = service.start("Topic alpha")
    thread_b, _ = service.start("Topic beta")
    assert thread_a != thread_b
    assert service.get_state(thread_a)["topic"] == "Topic alpha"
    assert service.get_state(thread_b)["topic"] == "Topic beta"


def test_resume_rejects_invalid_decision(service):
    thread_id, _ = service.start("Any topic")
    with pytest.raises(ValueError):
        service.resume(thread_id, "maybe")
