"""Shared fixtures.

Tests mock at the boundary: a FakeLLM and FakeSearchTool (see
tests/fakes.py) are injected, so the suite needs no Ollama server and
no network. The shipped application itself has no fake/demo mode.
"""

from __future__ import annotations

import pytest

from fakes import FakeLLM, FakeSearchTool
from research_system.config import Settings
from research_system.service import ResearchService


@pytest.fixture()
def settings(tmp_path) -> Settings:
    return Settings(
        checkpoint_db=str(tmp_path / "checkpoints.db"),
        max_revisions=2,
        max_sources=4,
    )


@pytest.fixture()
def service(settings) -> ResearchService:
    return ResearchService(settings, llm=FakeLLM(), search_tool=FakeSearchTool())


def start_and_approve_tools(service, topic):
    """Start a run and approve tool execution; returns draft-paused state.

    The workflow pauses twice: first before critical tool execution
    (teacher requirement), then with the draft report.
    """
    thread_id, paused = service.start(topic)
    assert service.pending_interrupt(paused)["type"] == "tool_approval"
    state = service.resume(thread_id, "approve")
    return thread_id, state
