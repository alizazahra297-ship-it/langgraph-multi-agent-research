"""Teacher requirement: approval interrupt BEFORE tool execution."""

from __future__ import annotations

from conftest import start_and_approve_tools
from fakes import FakeLLM, FakeSearchTool
from research_system.config import Settings
from research_system.service import ResearchService


class _CountingTool(FakeSearchTool):
    def __init__(self) -> None:
        self.calls = 0

    def search(self, query, max_results=5):
        self.calls += 1
        return super().search(query, max_results=max_results)


def _service(tmp_path, tool=None):
    settings = Settings(
        checkpoint_db=str(tmp_path / "checkpoints.db"), max_sources=3
    )
    return ResearchService(
        settings, llm=FakeLLM(), search_tool=tool or _CountingTool()
    )


def test_pauses_before_any_tool_executes(tmp_path):
    tool = _CountingTool()
    service = _service(tmp_path, tool)
    thread_id, paused = service.start("AI in education")

    interrupt = service.pending_interrupt(paused)
    assert interrupt["type"] == "tool_approval"
    assert interrupt["planned_tools"]
    assert interrupt["research_questions"]
    assert tool.calls == 0  # critical tools have NOT executed
    assert not paused.get("sources")
    assert paused["tool_approval_status"] == "pending"
    assert service.is_waiting_for_review(thread_id) is True


def test_approve_tools_then_draft_approval(tmp_path):
    tool = _CountingTool()
    service = _service(tmp_path, tool)
    thread_id, draft_state = start_and_approve_tools(service, "AI in education")
    assert tool.calls == 1
    assert draft_state["tool_approval_status"] == "approved"
    assert draft_state["draft_report"]
    assert service.pending_interrupt(draft_state)["type"] == "human_review"

    final = service.resume(thread_id, "approve")
    assert final["status"] == "completed"
    assert final["final_report"]


def test_reject_tools_executes_nothing(tmp_path):
    tool = _CountingTool()
    service = _service(tmp_path, tool)
    thread_id, _paused = service.start("AI in education")

    stopped = service.resume(thread_id, "reject", "Do not run these tools.")
    assert tool.calls == 0
    assert stopped["tool_approval_status"] == "rejected"
    assert stopped["tool_approval_feedback"] == "Do not run these tools."
    assert stopped["status"] == "stopped_by_reviewer"
    assert "no external research tools were run" in stopped["final_report"]
    assert service.pending_interrupt(stopped) is None


def test_tool_approval_pause_survives_restart(tmp_path):
    db_path = str(tmp_path / "restart.db")
    settings = Settings(checkpoint_db=db_path, max_sources=3)
    tool = _CountingTool()
    first = ResearchService(settings, llm=FakeLLM(), search_tool=tool)
    thread_id, paused = first.start("Quantum computing")
    assert first.pending_interrupt(paused)["type"] == "tool_approval"
    assert tool.calls == 0

    # New service/graph on the same SQLite file = app restart.
    second = ResearchService(settings, llm=FakeLLM(), search_tool=tool)
    restored = second.get_state(thread_id)
    assert restored["tool_approval_status"] == "pending"
    assert restored["planned_tools"]
    assert second.is_waiting_for_review(thread_id) is True

    draft_state = second.resume(thread_id, "approve")
    assert tool.calls == 1
    assert draft_state["draft_report"]
