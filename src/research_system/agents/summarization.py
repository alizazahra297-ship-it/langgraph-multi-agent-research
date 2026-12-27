"""Summarization Agent: turns findings into a structured report.

The agent produces a Markdown draft with a fixed professional
structure (executive summary, key findings, analysis, conclusion,
references) and bracketed citations that refer only to sources the
Research Agent actually collected. It also handles the revision step:
when the human reviewer rejects a draft with feedback, this agent
rewrites the report addressing that feedback.
"""

from __future__ import annotations

import re

from ..llm import TextGenerator, build_prompt
from ..state import ResearchState, Source
from ..tools import compact_sources_for_prompt, format_citations

_SYSTEM = (
    "You are a professional report writer. Write clear, structured "
    "Markdown. Cite only the numbered sources provided in the payload, "
    "using bracketed numbers such as [1]. Never invent references."
)

_STRUCTURE = (
    "Write a structured Markdown research report with these sections: "
    "a level-1 title, '## Executive Summary', '## Key Findings' "
    "(bulleted, each point cited with bracketed numbers), "
    "'## Analysis' (compare findings across sources: where they "
    "agree, where they differ, and why), '## Limitations and "
    "Research Gaps' (what the collected sources do not cover), "
    "'## Conclusion', and '## References' listing every provided "
    "source. Use only the provided sources; never invent references, "
    "authors, DOIs, or statistics."
)


def ensure_references(report: str, sources: list[Source]) -> str:
    """Guarantee the References section lists the real collected URLs.

    Whatever reference list the LLM produced is replaced with the
    canonical numbered list built from the actual sources, so every
    citation in the final report points to a real collected URL.
    """
    body = re.split(r"(?m)^##\s+References\s*$", report, maxsplit=1)[0].rstrip()
    return f"{body}\n\n## References\n\n{format_citations(sources)}\n"


class SummarizationAgent:
    """Drafts and revises the research report."""

    def __init__(self, llm: TextGenerator) -> None:
        self._llm = llm

    def draft(self, state: ResearchState) -> str:
        prompt = build_prompt(
            "draft_report",
            _STRUCTURE,
            {
                "topic": state["topic"],
                # Bounded so the prompt fits the local model's
                # 4096-token context on an 8 GB RAM laptop.
                "findings": state.get("findings", "")[:3000],
                "sources": compact_sources_for_prompt(
                    state.get("sources", [])
                ),
            },
        )
        report = self._llm.complete(_SYSTEM, prompt).strip()
        return ensure_references(report, state.get("sources", []))

    def revise(self, state: ResearchState) -> str:
        prompt = build_prompt(
            "revise_report",
            _STRUCTURE
            + " Revise the previous draft so that it directly addresses "
            "the reviewer feedback in the payload, and include a short "
            "'## Revision Note' section (before '## References') "
            "explaining what changed.",
            {
                "topic": state["topic"],
                "findings": state.get("findings", "")[:2000],
                "sources": compact_sources_for_prompt(
                    state.get("sources", [])
                ),
                "previous_draft": state.get("draft_report", "")[:4000],
                "human_feedback": state.get("human_feedback", ""),
            },
        )
        report = self._llm.complete(_SYSTEM, prompt).strip()
        return ensure_references(report, state.get("sources", []))

    # -- LangGraph nodes -------------------------------------------------
    def run_draft(self, state: ResearchState) -> dict:
        report = self.draft(state)
        if not report.strip():
            raise RuntimeError("Summarization Agent produced an empty draft.")
        agent_status = dict(state.get("agent_status") or {})
        agent_status["summarization"] = "complete"
        return {
            "draft_report": report,
            "summary": report,
            "status": "draft_ready",
            "agent_status": agent_status,
            "approval_status": "pending",
            "failed_step": "",
            "activity_log": ["Summarization Agent produced a draft report."],
        }

    def run_revise(self, state: ResearchState) -> dict:
        report = self.revise(state)
        revision = state.get("revision_count", 0) + 1
        if not report.strip():
            raise RuntimeError("Summarization Agent produced an empty revision.")
        return {
            "draft_report": report,
            "summary": report,
            # Clear the decision so the supervisor routes the revised
            # draft back to the human reviewer.
            "human_decision": None,
            "approval_status": "pending",
            "failed_step": "",
            "revision_count": revision,
            "status": "draft_revised",
            "activity_log": [
                f"Summarization Agent revised the draft "
                f"(revision {revision}) using reviewer feedback."
            ],
        }
