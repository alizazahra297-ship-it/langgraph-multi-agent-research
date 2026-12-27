"""Unit tests for the three agents and supervisor routing."""

import pytest

from research_system.agents import ResearchAgent, SummarizationAgent
from research_system.agents.research import parse_questions
from research_system.agents.supervisor import decide_next_step
from fakes import FakeLLM, FakeSearchTool
from research_system.state import initial_state
from research_system.tools import ToolError


def _state_with(**overrides):
    state = initial_state("Test topic", max_revisions=2)
    state.update(overrides)
    return state


def test_supervisor_routing_table():
    assert decide_next_step(_state_with()) == "plan_research"
    assert (
        decide_next_step(_state_with(sources=[{"title": "t", "url": "u"}]))
        == "summarize"
    )
    assert (
        decide_next_step(
            _state_with(sources=[{"title": "t", "url": "u"}], draft_report="d")
        )
        == "human_review"
    )
    assert (
        decide_next_step(
            _state_with(draft_report="d", human_decision="approve")
        )
        == "finalize"
    )
    assert (
        decide_next_step(
            _state_with(draft_report="d", human_decision="reject", revision_count=0)
        )
        == "revise"
    )
    assert (
        decide_next_step(
            _state_with(draft_report="d", human_decision="reject", revision_count=2)
        )
        == "finalize"
    )


def test_parse_questions_strips_bullets_and_numbers():
    text = "- First?\n2. Second?\n* Third?\n\n"
    assert parse_questions(text, "topic") == ["First?", "Second?", "Third?"]
    assert parse_questions("", "topic") == ["What are the key aspects of topic?"]


def test_research_agent_run_with_test_doubles():
    agent = ResearchAgent(FakeLLM(), FakeSearchTool(), max_sources=3)
    update = agent.run(initial_state("Ocean tides"))
    assert len(update["research_questions"]) == 4
    assert len(update["sources"]) == 3
    assert "Ocean tides" in update["findings"]
    assert update["status"] == "research_complete"


class _FailingTool:
    name = "failing_tool"

    def search(self, query, max_results=5):
        raise ToolError("network unavailable")


def test_research_agent_propagates_search_failure():
    """No placeholder sources: a total search failure is an error."""
    agent = ResearchAgent(FakeLLM(), _FailingTool(), max_sources=2)
    with pytest.raises(ToolError, match="network unavailable"):
        agent.run(initial_state("Ocean tides"))


def test_summarization_agent_draft_and_revise():
    agent = SummarizationAgent(FakeLLM())
    state = _state_with(
        sources=FakeSearchTool().search("Test topic", max_results=2),
        findings="Some findings.",
    )
    draft_update = agent.run_draft(state)
    assert "## Executive Summary" in draft_update["draft_report"]
    # References are canonical: real collected URLs, always present.
    assert "## References" in draft_update["draft_report"]
    assert "https://en.wikipedia.org/wiki/Multi-agent_system" in draft_update["draft_report"]
    assert "https://arxiv.org/abs/2501.00083" in draft_update["draft_report"]

    state.update(draft_update)
    state["human_decision"] = "reject"
    state["human_feedback"] = "Explain the limitations more clearly."
    revise_update = agent.run_revise(state)
    assert revise_update["revision_count"] == 1
    assert revise_update["human_decision"] is None
    assert "Explain the limitations" in revise_update["draft_report"]
