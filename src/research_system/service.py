"""Thin service layer used by the Streamlit UI and the tests.

It hides LangGraph invocation details (thread config, interrupt
payloads, ``Command`` resumes) behind three plain methods:
:meth:`ResearchService.start`, :meth:`ResearchService.resume`, and
:meth:`ResearchService.get_state`.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any

from langgraph.types import Command

from .config import Settings
from .graph import build_graph
from .history import HistoryStore
from .llm import TextGenerator, ensure_ollama_available
from .state import initial_state
from .agents.research import ReferenceVerifier
from .tools import SearchTool

logger = logging.getLogger(__name__)


class ResearchService:
    """Start, resume, and inspect research runs by thread id."""

    def __init__(
        self,
        settings: Settings | None = None,
        graph: Any = None,
        *,
        llm: TextGenerator | None = None,
        search_tool: SearchTool | None = None,
        verification_tool: ReferenceVerifier | None = None,
    ) -> None:
        """Create the service.

        ``llm``/``search_tool`` can be injected (the test suite does
        this with test doubles); otherwise they are built from
        ``settings`` — Ollama by default, real search tools always.
        """
        self.settings = settings or Settings.from_env()
        self.history = HistoryStore(self.settings.checkpoint_db)
        self._llm_injected = llm is not None or graph is not None
        self.graph = (
            graph
            if graph is not None
            else build_graph(
                self.settings,
                llm=llm,
                search_tool=search_tool,
                verification_tool=verification_tool,
            )
        )

    @staticmethod
    def new_thread_id() -> str:
        return uuid.uuid4().hex

    @staticmethod
    def _config(thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}}

    def _preflight(self) -> None:
        """Fail fast, with instructions, if Ollama is not ready.

        Only applies to the default Ollama provider, and is skipped
        when a generator was injected (tests). Fake output is never
        substituted for an unavailable Ollama.
        """
        if self.settings.llm_provider == "ollama" and not self._llm_injected:
            ensure_ollama_available(self.settings)

    def start(
        self,
        topic: str,
        thread_id: str | None = None,
        *,
        instructions: str = "",
    ) -> tuple[str, dict]:
        """Begin a run; returns (thread_id, state) paused at tool approval.

        The first pause is BEFORE any external research tool runs:
        resume with "approve" to execute tools (the run then pauses
        again with the draft report), or "reject" to stop without
        executing tools.
        """
        self._preflight()
        thread_id = thread_id or self.new_thread_id()
        logger.info("Starting research run %s on topic %r", thread_id, topic)
        state = self.graph.invoke(
            initial_state(
                topic,
                max_revisions=self.settings.max_revisions,
                instructions=instructions,
                max_retries=self.settings.max_retries,
                metadata={
                    "llm_provider": self.settings.llm_provider,
                    "model": self.settings.active_model,
                    "thread_id": thread_id,
                },
            ),
            config=self._config(thread_id),
        )
        result = dict(state)
        self.history.record(thread_id, result)
        return thread_id, result

    def resume(self, thread_id: str, decision: str, feedback: str = "") -> dict:
        """Resume a paused run with the reviewer's decision."""
        decision = decision.strip().lower()
        if decision not in ("approve", "reject"):
            raise ValueError("Decision must be 'approve' or 'reject'.")
        current = self.get_state(thread_id)
        awaiting_tools = current.get("tool_approval_status") != "approved"
        if decision == "reject" or awaiting_tools:
            # Tool execution and revisions need generation; approving
            # a finished draft does not.
            self._preflight()
        state = self.graph.invoke(
            Command(resume={"decision": decision, "feedback": feedback.strip()}),
            config=self._config(thread_id),
        )
        result = dict(state)
        self.history.record(thread_id, result)
        return result

    def list_history(self, limit: int = 50) -> list[dict]:
        """Previous research sessions, most recent first."""
        return self.history.list_sessions(limit=limit)

    def reopen(self, thread_id: str) -> dict:
        """Reopen a previous session's checkpointed state.

        Falls back to the history record (topic + reports) when the
        checkpoint itself is unavailable, so the UI can still show
        the final report instead of an empty screen.
        """
        state = self.get_state(thread_id)
        if state:
            return state
        record = self.history.get_session(thread_id)
        if not record:
            return {}
        return {
            "topic": record["topic"],
            "status": record["status"],
            "draft_report": record["draft_report"],
            "final_report": record["final_report"],
            "sources": [],
            "activity_log": ["Reopened from research history."],
        }

    def get_state(self, thread_id: str) -> dict:
        """Return the latest checkpointed state for a thread."""
        snapshot = self.graph.get_state(self._config(thread_id))
        return dict(snapshot.values) if snapshot and snapshot.values else {}

    def is_waiting_for_review(self, thread_id: str) -> bool:
        """True when the thread is paused at the human-review interrupt."""
        snapshot = self.graph.get_state(self._config(thread_id))
        return bool(snapshot and snapshot.next)

    @staticmethod
    def pending_interrupt(state: dict) -> dict | None:
        """Extract the human-review payload from an invoke() result."""
        interrupts = state.get("__interrupt__") or []
        if interrupts:
            first = interrupts[0]
            value = getattr(first, "value", first)
            return value if isinstance(value, dict) else {"value": value}
        return None
