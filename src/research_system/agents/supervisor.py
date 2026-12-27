"""Supervisor Agent: coordinates the workflow and decides each next step.

Routing is rule-based and fully deterministic, which makes the
workflow predictable, cheap (no LLM call per routing decision — an
important saving on an 8 GB RAM laptop), and easy to unit-test. The
supervisor is wired to the same shared LLM instance (the configured
Ollama model) as the Research and Summarization agents, so the whole
system is configured with one model; it simply does not spend a
generation call on routing decisions that rules make reliably. The supervisor inspects the shared state after
every other node and records its decision in ``next_step``; a
conditional edge in the graph then follows that decision.

Decision order:
0. A step failed and retries remain   -> retry that step
1. No research plan yet               -> plan_research
2. Plan ready, tools not approved     -> tool_approval (interrupt)
3. Tools approved, no sources yet     -> research
2. Research done, no draft yet        -> summarize
3. Draft ready, no human decision     -> human_review
4. Human approved                     -> finalize
5. Human rejected, revisions left     -> revise
6. Human rejected, revision limit hit -> finalize (with a note)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..state import NextStep, ResearchState

if TYPE_CHECKING:
    from ..llm import TextGenerator


def decide_next_step(state: ResearchState) -> NextStep:
    """Pure routing function: state in, next step out."""
    # Bounded retry: a failed research/summarize/revise step is
    # re-routed while its retry budget remains (the graph wrapper
    # re-raises the original error once the budget is exhausted, so
    # failures are never silently swallowed).
    failed = state.get("failed_step") or ""
    if failed in ("plan_research", "research", "summarize", "revise"):
        used = (state.get("retry_counts") or {}).get(failed, 0)
        if used <= state.get("max_retries", 1):
            return failed  # type: ignore[return-value]
    # Teacher requirement: manual approval BEFORE critical tool
    # execution. A rejected tool plan stops the workflow without
    # executing any external research tool.
    if state.get("tool_approval_status") == "rejected":
        return "finalize"
    # A recorded human decision on an existing draft takes priority.
    decision = state.get("human_decision")
    if state.get("draft_report") and decision == "approve":
        return "finalize"
    if state.get("draft_report") and decision == "reject":
        # Revise while the bounded revision budget allows it.
        if state.get("revision_count", 0) < state.get("max_revisions", 2):
            return "revise"
        return "finalize"

    if not state.get("sources") and not state.get("findings"):
        if not state.get("research_questions"):
            return "plan_research"
        if state.get("tool_approval_status") != "approved":
            return "tool_approval"
        return "research"
    if not state.get("draft_report"):
        return "summarize"
    return "human_review"


class SupervisorAgent:
    """LangGraph node that records the routing decision in state.

    ``llm`` is the shared configured model instance also used by the
    Research and Summarization agents; routing itself is rule-based
    (see module docstring), so no generation call is made here.
    """

    def __init__(self, llm: "TextGenerator | None" = None) -> None:
        self._llm = llm

    def run(self, state: ResearchState) -> dict:
        next_step = decide_next_step(state)
        agent_status = dict(state.get("agent_status") or {})
        agent_status["supervisor"] = "active"
        return {
            "next_step": next_step,
            "status": f"supervisor_routed_to_{next_step}",
            "agent_status": agent_status,
            "activity_log": [f"Supervisor Agent routed workflow to: {next_step}."],
        }


def route_from_supervisor(state: ResearchState) -> NextStep:
    """Conditional-edge function reading the supervisor's decision."""
    return state.get("next_step") or decide_next_step(state)
