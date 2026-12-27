"""LangGraph workflow wiring: nodes, conditional edges, checkpointing.

Flow (the Supervisor Agent is visited between every step and decides
where the workflow goes next)::

    START -> supervisor --+--> research ------+
                          +--> summarize -----+
                          +--> human_review --+--> supervisor -> ...
                          +--> revise --------+
                          +--> finalize -> END

Human-in-the-loop uses LangGraph's ``interrupt()`` at TWO points:
(1) ``tool_approval`` pauses BEFORE the Research Agent executes any
external research tool, showing the planned tools/queries for manual
approval (the teacher's core requirement); (2) ``human_review``
pauses with the draft report for approve/reject-with-feedback. The caller later resumes the same thread with
``Command(resume={"decision": "approve"|"reject", "feedback": ...})``.
Because state is checkpointed in SQLite under a ``thread_id``, the
pause survives a full process restart — a new graph instance pointed
at the same database file can resume exactly where the old one stopped.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from .agents import ResearchAgent, SummarizationAgent, SupervisorAgent
from .agents.research import ReferenceVerifier
from .agents.supervisor import route_from_supervisor
from .config import Settings
from .llm import OllamaUnavailableError, TextGenerator, create_llm
from .state import ResearchState
from .tools import SearchTool, create_search_tool


def tool_approval_node(state: ResearchState) -> dict:
    """Pause for manual approval BEFORE critical tool execution.

    No external research tool has run yet at this point: the
    Research Agent has only planned questions and listed the tools
    it wants to call. Approving resumes into tool execution;
    rejecting stops the workflow (via the supervisor/finalize path)
    without executing any tool. The pause is checkpointed in
    SQLite, so it survives an application restart.
    """
    decision_payload = interrupt(
        {
            "type": "tool_approval",
            "topic": state.get("topic", ""),
            "research_questions": state.get("research_questions", []),
            "planned_tools": state.get("planned_tools", []),
            "instruction": (
                "Approve to execute the planned research tools, or "
                "reject (with optional feedback) to stop without "
                "executing them. Resume with "
                "{'decision': 'approve'|'reject', 'feedback': '...'}."
            ),
        }
    )
    if not isinstance(decision_payload, dict):
        decision_payload = {"decision": str(decision_payload)}
    decision = str(decision_payload.get("decision", "approve")).lower()
    if decision not in ("approve", "reject"):
        decision = "approve"
    feedback = str(decision_payload.get("feedback", "") or "").strip()
    approved = decision == "approve"
    return {
        "tool_approval_status": "approved" if approved else "rejected",
        "tool_approval_feedback": feedback,
        "status": "tools_approved" if approved else "tools_rejected",
        "activity_log": [
            "Human reviewer "
            + ("approved tool execution." if approved
               else "rejected tool execution; no research tools were run.")
            + (f" Feedback: {feedback}" if feedback else "")
        ],
    }


def human_review_node(state: ResearchState) -> dict:
    """Pause for human approval of the draft report.

    On first entry ``interrupt()`` suspends the graph and returns the
    payload below to the caller. When the caller resumes with a
    decision dict, this node re-runs and ``interrupt()`` returns that
    dict instead of pausing again.
    """
    decision_payload = interrupt(
        {
            "type": "human_review",
            "topic": state.get("topic", ""),
            "draft_report": state.get("draft_report", ""),
            "revision_count": state.get("revision_count", 0),
            "instruction": (
                "Resume with {'decision': 'approve'} or "
                "{'decision': 'reject', 'feedback': '<what to change>'}."
            ),
        }
    )
    if not isinstance(decision_payload, dict):
        decision_payload = {"decision": str(decision_payload)}
    decision = str(decision_payload.get("decision", "approve")).lower()
    if decision not in ("approve", "reject"):
        decision = "approve"
    feedback = str(decision_payload.get("feedback", "") or "").strip()
    return {
        "human_decision": decision,  # type: ignore[typeddict-item]
        "human_feedback": feedback,
        "approval_status": "approved" if decision == "approve" else "rejected",
        "status": f"human_{decision}ed" if decision == "approve" else "human_rejected",
        "activity_log": [
            f"Human reviewer decision: {decision}."
            + (f" Feedback: {feedback}" if feedback else "")
        ],
    }


def finalize_node(state: ResearchState) -> dict:
    """Promote the draft to the final report (or record a stop)."""
    if state.get("tool_approval_status") == "rejected" and not state.get(
        "draft_report"
    ):
        feedback = state.get("tool_approval_feedback", "")
        report = (
            f"# Research Stopped: {state.get('topic', '')}\n\n"
            "The human reviewer rejected the planned tool execution, "
            "so no external research tools were run and no report was "
            "generated."
            + (f"\n\nReviewer feedback: \"{feedback}\"" if feedback else "")
            + "\n"
        )
        return {
            "final_report": report,
            "summary": report,
            "status": "stopped_by_reviewer",
            "approval_status": "rejected",
            "activity_log": ["Workflow stopped before tool execution."],
        }
    draft = state.get("draft_report", "")
    note = ""
    if state.get("human_decision") == "reject":
        note = (
            "\n\n> Note: the revision limit was reached, so this "
            "report was finalised after the last completed revision. "
            f"Outstanding reviewer feedback: "
            f"\"{state.get('human_feedback', '')}\"\n"
        )
    return {
        "final_report": draft + note,
        "summary": draft + note,
        "status": "completed",
        "approval_status": "finalised",
        "activity_log": ["Workflow finalised the report."],
    }


def _with_bounded_retry(step: str, node):
    """Wrap a working node with supervisor-visible bounded retries.

    On failure the error is recorded in state (``failed_step``,
    ``retry_counts``, ``errors``) and the supervisor routes the same
    step again while the retry budget remains. Once the budget is
    exhausted the original error is re-raised — a failed step is
    never silently presented as success. Ollama availability errors
    are configuration problems, not transient failures, so they are
    raised immediately with their setup instructions.
    """

    def wrapped(state: ResearchState) -> dict:
        try:
            return node(state)
        except OllamaUnavailableError:
            raise
        except Exception as exc:
            counts = dict(state.get("retry_counts") or {})
            used = counts.get(step, 0) + 1
            counts[step] = used
            if used > state.get("max_retries", 1):
                raise
            return {
                "failed_step": step,
                "retry_counts": counts,
                "status": f"{step}_failed_retrying",
                "errors": [f"{step} attempt {used} failed: {exc}"],
                "activity_log": [
                    f"Supervisor will retry {step} "
                    f"(attempt {used + 1}) after error: {exc}"
                ],
            }

    return wrapped


def build_graph(
    settings: Settings | None = None,
    *,
    llm: TextGenerator | None = None,
    search_tool: SearchTool | None = None,
    verification_tool: ReferenceVerifier | None = None,
    checkpointer: SqliteSaver | None = None,
):
    """Build and compile the multi-agent graph.

    Dependencies can be injected (the tests do this); otherwise they
    are created from ``settings`` / environment variables.
    """
    settings = settings or Settings.from_env()
    llm = llm or create_llm(settings)
    search_tool = search_tool or create_search_tool(settings)

    supervisor = SupervisorAgent(llm)
    researcher = ResearchAgent(
        llm,
        search_tool,
        max_sources=settings.max_sources,
        verification_tool=verification_tool,
        max_doi_verifications=settings.max_doi_verifications,
    )
    summarizer = SummarizationAgent(llm)

    builder = StateGraph(ResearchState)
    builder.add_node("supervisor", supervisor.run)
    builder.add_node(
        "plan_research", _with_bounded_retry("plan_research", researcher.run_plan)
    )
    builder.add_node("tool_approval", tool_approval_node)
    builder.add_node("research", _with_bounded_retry("research", researcher.run))
    builder.add_node(
        "summarize", _with_bounded_retry("summarize", summarizer.run_draft)
    )
    builder.add_node("human_review", human_review_node)
    builder.add_node("revise", _with_bounded_retry("revise", summarizer.run_revise))
    builder.add_node("finalize", finalize_node)

    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {
            "plan_research": "plan_research",
            "tool_approval": "tool_approval",
            "research": "research",
            "summarize": "summarize",
            "human_review": "human_review",
            "revise": "revise",
            "finalize": "finalize",
        },
    )
    # Every working node returns to the supervisor, which decides the
    # next step from the updated state.
    for node in ("plan_research", "tool_approval", "research",
                 "summarize", "human_review", "revise"):
        builder.add_edge(node, "supervisor")
    builder.add_edge("finalize", END)

    if checkpointer is None:
        checkpointer = create_sqlite_checkpointer(settings.checkpoint_db)
    return builder.compile(checkpointer=checkpointer)


def create_sqlite_checkpointer(db_path: str | Path) -> SqliteSaver:
    """Create a SQLite checkpointer, making parent directories as needed."""
    path = Path(db_path)
    if str(path) != ":memory:" and path.parent and str(path.parent) not in ("", "."):
        path.parent.mkdir(parents=True, exist_ok=True)
    # check_same_thread=False: Streamlit may touch the graph from a
    # different thread than the one that created it.
    conn = sqlite3.connect(str(path), check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver
