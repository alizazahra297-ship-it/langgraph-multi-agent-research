"""Research Agent: plans, collects, verifies references, writes findings.

The agent asks the LLM to plan research questions, collects real
sources through the injected search tool (by default Semantic
Scholar + Crossref + arXiv + Wikipedia + DuckDuckGo, no API key
needed), verifies collected DOI references through the DOI lookup /
reference-verification tools, then asks the LLM to turn the
collected material into research notes. If no real sources can be
collected, the tool raises ``ToolError`` and the run stops with a
clear message — placeholder sources are never substituted.

External-tool discipline (teacher requirement): planning uses only
the LLM. Every external research tool — search backends AND the
DOI lookup / reference verification calls — runs inside
:meth:`ResearchAgent.run`, which the graph reaches only after the
human approves tool execution at the interrupt. Nothing in this
module calls an external API before that approval.
"""

from __future__ import annotations

import concurrent.futures
import logging
import re
from typing import Protocol

from ..llm import TextGenerator, build_prompt
from ..state import ResearchState, Source
from pydantic import ValidationError

from ..schemas import ReferenceVerification, is_valid_doi, validate_source
from ..tools import (
    SearchTool,
    ToolError,
    compact_sources_for_prompt,
    dedupe_sources,
)

logger = logging.getLogger(__name__)


class ReferenceVerifier(Protocol):
    """Interface of the DOI reference-verification tool."""

    name: str

    def verify(
        self,
        doi: str,
        *,
        expected_title: str = "",
        expected_author: str = "",
    ) -> ReferenceVerification:
        ...

_SYSTEM = (
    "You are a careful research assistant. Work only from the material "
    "provided to you and never invent sources, statistics, or quotations."
)


def parse_questions(text: str, topic: str) -> list[str]:
    """Extract a clean list of research questions from generated text."""
    questions: list[str] = []
    for line in text.splitlines():
        cleaned = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
        if cleaned:
            questions.append(cleaned)
    if not questions:
        questions = [f"What are the key aspects of {topic}?"]
    return questions[:6]


class ResearchAgent:
    """Collects source material for a topic through a search tool."""

    def __init__(
        self,
        llm: TextGenerator,
        search_tool: SearchTool,
        max_sources: int = 6,
        verification_tool: ReferenceVerifier | None = None,
        max_doi_verifications: int = 5,
    ) -> None:
        self._llm = llm
        self._search_tool = search_tool
        self._max_sources = max(1, max_sources)
        self._max_doi_verifications = max(0, max_doi_verifications)
        if verification_tool is None:
            # Real DOI lookup + reference verification (Crossref /
            # doi.org). Imported here to keep module import light and
            # avoid any import cycle.
            from ..academic_tools import DOILookupTool, ReferenceVerificationTool

            verification_tool = ReferenceVerificationTool(
                DOILookupTool(timeout=10.0)
            )
        self._verification_tool = verification_tool

    def plan_questions(self, topic: str) -> list[str]:
        prompt = build_prompt(
            "plan_questions",
            "List 4 focused research questions for the topic in the "
            "payload, one per line, each starting with '- '.",
            {"topic": topic},
        )
        return parse_questions(self._llm.complete(_SYSTEM, prompt), topic)

    def collect_sources(self, topic: str) -> list[Source]:
        """Collect real sources; ``ToolError`` propagates on failure.

        Every record is validated through Pydantic before it can
        enter the state; malformed records are dropped, and if none
        survive the run fails honestly instead of citing junk.
        """
        raw_sources = self._search_tool.search(topic, max_results=self._max_sources)
        validated: list[Source] = []
        for raw in raw_sources:
            try:
                validated.append(validate_source(dict(raw)))  # type: ignore[arg-type]
            except ValidationError:
                continue
        sources = dedupe_sources(validated)[: self._max_sources]
        if not sources:
            raise ToolError(
                "Source collection returned no usable, valid sources "
                "for this topic. Check your internet connection and "
                "try a more specific topic."
            )
        return sources

    def verify_sources(
        self, sources: list[Source]
    ) -> tuple[list[Source], dict[str, int], list[str]]:
        """Verify DOI references of collected sources (post-approval).

        Runs the reference-verification tool (which performs the DOI
        lookup) for up to ``max_doi_verifications`` sources that carry
        a syntactically valid DOI, concurrently with bounded workers.
        Each checked source is enriched in place with
        ``verification_status`` (verified / unverified / unresolved)
        and ``verification_detail``; sources without a DOI or beyond
        the bound are marked ``not_checked``. Verification failures
        are recorded honestly per source and are never fatal to the
        run, and a source is never marked verified unless the DOI
        actually resolved and matched.
        """
        enriched: list[Source] = [dict(s) for s in sources]  # type: ignore[misc]
        summary = {"verified": 0, "unverified": 0, "unresolved": 0,
                   "not_checked": 0}
        to_check: list[int] = []
        for index, source in enumerate(enriched):
            doi = str(source.get("doi") or "")
            if doi and is_valid_doi(doi) and len(to_check) < self._max_doi_verifications:
                to_check.append(index)
            else:
                source["verification_status"] = "not_checked"
                source["verification_detail"] = (
                    "No DOI to verify." if not doi
                    else "Beyond the per-run DOI verification limit."
                    if is_valid_doi(doi) else "Malformed DOI; not checked."
                )
                summary["not_checked"] += 1
        if not to_check:
            return enriched, summary, [
                "Reference verification: no DOI sources to verify "
                f"({summary['not_checked']} not checked)."
            ]

        def _verify(index: int) -> tuple[int, ReferenceVerification | Exception]:
            source = enriched[index]
            authors = source.get("authors") or []
            try:
                verdict = self._verification_tool.verify(
                    str(source.get("doi") or ""),
                    expected_title=str(source.get("title") or ""),
                    expected_author=str(authors[0]) if authors else "",
                )
                return index, verdict
            except Exception as exc:  # recorded, never hidden
                return index, exc

        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(3, len(to_check))
        ) as pool:
            for index, result in pool.map(_verify, to_check):
                source = enriched[index]
                if isinstance(result, Exception):
                    source["verification_status"] = "unresolved"
                    source["verification_detail"] = (
                        f"Verification call failed: {result}"
                    )
                    summary["unresolved"] += 1
                    logger.warning(
                        "DOI verification failed for %s: %s",
                        source.get("doi"), result,
                    )
                    continue
                status = result.status or (
                    "verified" if result.verified else "unresolved"
                )
                source["verification_status"] = status
                source["verification_detail"] = result.detail
                summary[status] = summary.get(status, 0) + 1
                # Enrich missing metadata from the registered record.
                if result.verified:
                    if not source.get("authors") and result.matched_authors:
                        source["authors"] = result.matched_authors
                    if not source.get("year") and result.year:
                        source["year"] = result.year
                    if not source.get("url") and result.resolved_url:
                        source["url"] = result.resolved_url
        log = [
            "Reference verification (DOI lookup) checked "
            f"{len(to_check)} DOI source(s): {summary['verified']} "
            f"verified, {summary['unverified']} unverified "
            f"(metadata mismatch), {summary['unresolved']} unresolved, "
            f"{summary['not_checked']} not checked."
        ]
        return enriched, summary, log

    def write_findings(self, topic: str, sources: list[Source]) -> str:
        prompt = build_prompt(
            "research_notes",
            "Write concise research notes from the sources in the "
            "payload. Refer to sources by their bracketed number, "
            "for example [1]. Do not add facts that are not in the "
            "source snippets.",
            {"topic": topic, "sources": compact_sources_for_prompt(sources)},
        )
        return self._llm.complete(_SYSTEM, prompt).strip()

    def planned_tools(self, topic: str, questions: list[str]) -> list[dict]:
        """Describe the external tool execution awaiting approval."""
        backends = getattr(self._search_tool, "backend_names", None) or [
            self._search_tool.name
        ]
        planned = [
            {
                "tool": name,
                "query": topic,
                "purpose": (
                    "Collect real research sources for the topic and "
                    f"{len(questions)} planned research question(s)."
                ),
            }
            for name in backends
        ]
        planned.append(
            {
                "tool": "doi_lookup_tool",
                "query": "DOIs of collected academic sources",
                "purpose": (
                    "Resolve collected DOIs to their registered "
                    "metadata (Crossref / doi.org) after source "
                    "collection."
                ),
            }
        )
        planned.append(
            {
                "tool": "reference_verification_tool",
                "query": (
                    f"up to {self._max_doi_verifications} collected DOI(s)"
                ),
                "purpose": (
                    "Verify that collected DOI references resolve and "
                    "that registered title/authors match the collected "
                    "records; results are shown per source and in the "
                    "report references."
                ),
            }
        )
        return planned

    def run_plan(self, state: ResearchState) -> dict:
        """Plan questions/tools WITHOUT executing external tools.

        The workflow then pauses at the tool-approval interrupt;
        tools run only after a human approves this plan.
        """
        topic = state["topic"]
        questions = self.plan_questions(topic)
        planned = self.planned_tools(topic, questions)
        agent_status = dict(state.get("agent_status") or {})
        agent_status["research"] = "awaiting_tool_approval"
        return {
            "research_questions": questions,
            "planned_tools": planned,
            "tool_approval_status": "pending",
            "status": "awaiting_tool_approval",
            "agent_status": agent_status,
            "failed_step": "",
            "activity_log": [
                f"Research Agent planned {len(questions)} question(s) and "
                f"{len(planned)} tool call(s); waiting for human approval "
                "before executing external research tools."
            ],
        }

    def run(self, state: ResearchState) -> dict:
        """LangGraph node: collect sources and summarise findings.

        In the graph this node is only reached after the human
        approves tool execution at the tool-approval interrupt.
        """
        topic = state["topic"]
        questions = state.get("research_questions") or self.plan_questions(topic)
        sources = self.collect_sources(topic)
        sources, verification_summary, verification_log = self.verify_sources(
            sources
        )
        findings = self.write_findings(topic, sources)
        log = [
            f"Research Agent planned {len(questions)} question(s).",
            f"Research Agent collected {len(sources)} source(s) "
            f"via {self._search_tool.name}.",
            *verification_log,
        ]
        if not findings.strip():
            raise ToolError("Research Agent produced empty findings.")
        agent_status = dict(state.get("agent_status") or {})
        agent_status["research"] = "complete"
        return {
            "research_questions": questions,
            "search_results": sources,
            "sources": sources,
            "findings": findings,
            "verification_summary": verification_summary,
            "summary": findings,
            "status": "research_complete",
            "agent_status": agent_status,
            "failed_step": "",
            "activity_log": log,
        }
