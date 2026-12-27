"""Custom shared state schema for the multi-agent workflow.

The state is a ``TypedDict`` that every agent reads from and writes
partial updates to. Two fields use reducers so that updates from
different nodes merge instead of overwriting each other:

* ``sources`` — merged with de-duplication (by DOI, then URL/title,
  plus near-duplicates with identical normalized title, first-author
  surname and year), so a revision round that re-runs research
  cannot create duplicate references.
* ``activity_log`` — append-only, giving the UI and the tests a
  readable trace of which agent did what, in order.
"""

from __future__ import annotations

import operator
import re
import unicodedata
from typing import Annotated, Literal, TypedDict

# The supervisor stores its routing decision in ``next_step``; the
# conditional edge after the supervisor node reads exactly this value.
NextStep = Literal[
    "plan_research",
    "tool_approval",
    "research",
    "summarize",
    "human_review",
    "revise",
    "finalize",
]

HumanDecision = Literal["approve", "reject"]


class Source(TypedDict, total=False):
    """One collected source that a report can cite.

    Academic tools also fill ``authors``, ``year``,
    ``published_date``, ``doi``, ``abstract`` and ``venue`` when the
    API provides them. Records are validated through
    ``schemas.SourceModel`` before entering the state.
    """

    title: str
    url: str
    snippet: str
    source_type: str  # web/wikipedia/arxiv/semantic_scholar/crossref
    query: str
    authors: list[str]
    year: int
    published_date: str
    doi: str
    abstract: str
    venue: str
    verification_status: str  # verified/unverified/unresolved/not_checked
    verification_detail: str


def _source_key(source: Source) -> str:
    """Identity of a source for de-duplication: DOI first, then URL/title."""
    doi = (source.get("doi") or "").strip().lower()
    if doi:
        return f"doi:{doi}"
    return (source.get("url") or source.get("title") or "").strip().lower()


def _normalize_text(text: str) -> str:
    """Lowercase, strip accents/punctuation, collapse whitespace."""
    decomposed = unicodedata.normalize("NFKD", text or "")
    ascii_text = "".join(c for c in decomposed if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", ascii_text.lower())).strip()


def _first_author_surname(source: Source) -> str:
    authors = source.get("authors") or []
    if not authors:
        return ""
    name = str(authors[0])
    if "," in name:  # "Surname, Given" form
        return _normalize_text(name.partition(",")[0])
    tokens = _normalize_text(name).split()
    return tokens[-1] if tokens else ""


def _near_duplicate_key(source: Source) -> tuple[str, str, int] | None:
    """Key for near-duplicates: exact normalized title + surname + year.

    All three must be present, and the title must match exactly
    after normalization, so distinct papers with merely similar
    titles are never merged. This catches the same work registered
    under slightly different DOIs (e.g. ``.../nist.ir.8605d`` and
    ``.../nist.ir.8605d.ipd``).
    """
    title = _normalize_text(str(source.get("title") or ""))
    surname = _first_author_surname(source)
    year = source.get("year")
    if not title or not surname or not isinstance(year, int):
        return None
    return (title, surname, year)


def _preference_score(source: Source) -> tuple[int, int, int, int]:
    """Rank near-duplicate records; higher is the one to keep.

    Prefers a DOI-verified record, then one carrying a DOI, then
    the shorter (canonical) DOI, then richer metadata.
    """
    doi = (source.get("doi") or "").strip()
    richness = sum(
        1 for value in source.values() if value not in ("", [], None)
    ) + min(len(str(source.get("abstract") or "")), 1200) // 300
    return (
        1 if source.get("verification_status") == "verified" else 0,
        1 if doi else 0,
        -len(doi),
        richness,
    )


def _merge_records(kept: Source, other: Source) -> Source:
    """Merge ``other`` into ``kept``: kept wins, gaps are filled.

    Verification results always refresh unless the kept record is
    already verified and the other is not.
    """
    merged_record: Source = dict(other)  # type: ignore[assignment]
    for field, value in kept.items():
        if value not in ("", [], None):
            merged_record[field] = value  # type: ignore[literal-required]
    if (
        other.get("verification_status")
        and kept.get("verification_status") != "verified"
    ):
        merged_record["verification_status"] = other["verification_status"]
        if other.get("verification_detail"):
            merged_record["verification_detail"] = other["verification_detail"]
    return merged_record


def merge_sources(existing: list[Source] | None, new: list[Source] | None) -> list[Source]:
    """Reducer: append new sources, enriching duplicates in place.

    A later update for an already-known source (same DOI/URL) merges
    its fields into the stored record instead of creating a duplicate
    reference — this is how DOI-verification results enrich sources
    that are already in the state. Near-duplicates (identical
    normalized title, first-author surname and year, but slightly
    different DOIs) also merge into one record, keeping the
    preferred record's metadata (verified DOI, then shorter DOI,
    then richer metadata) at the first occurrence's position.
    """
    merged: list[Source] = [dict(s) for s in (existing or [])]  # type: ignore[misc]
    index_by_key: dict[str, int] = {}
    index_by_near_key: dict[tuple[str, str, int], int] = {}

    def _register(index: int, source: Source) -> None:
        key = _source_key(source)
        if key:
            index_by_key.setdefault(key, index)
        near_key = _near_duplicate_key(source)
        if near_key:
            index_by_near_key.setdefault(near_key, index)

    for i, source in enumerate(merged):
        _register(i, source)

    for source in new or []:
        key = _source_key(source)
        near_key = _near_duplicate_key(source)
        if key and key in index_by_key:
            # Exact duplicate (same DOI/URL): first record stays
            # canonical; verification results refresh, gaps fill.
            index = index_by_key[key]
            merged[index] = _merge_records(merged[index], source)
            _register(index, source)
            continue
        if near_key and near_key in index_by_near_key:
            # Near-duplicate under a different DOI/URL: keep the
            # preferred record's metadata in the original slot.
            index = index_by_near_key[near_key]
            current = merged[index]
            if _preference_score(source) > _preference_score(current):
                merged[index] = _merge_records(source, current)
            else:
                merged[index] = _merge_records(current, source)
            _register(index, source)
            _register(index, merged[index])
            continue
        _register(len(merged), source)
        merged.append(dict(source))  # type: ignore[arg-type]
    return merged


class ResearchState(TypedDict, total=False):
    """Shared state passed between Supervisor, Research and Summarization agents."""

    # Input
    topic: str
    instructions: str
    max_revisions: int
    max_retries: int

    # Research agent output
    research_questions: list[str]
    search_results: list[Source]
    sources: Annotated[list[Source], merge_sources]
    findings: str
    verification_summary: dict[str, int]

    # Summarization agent output
    summary: str
    draft_report: str
    final_report: str

    # Supervisor / workflow control
    status: str
    next_step: NextStep
    revision_count: int
    agent_status: dict[str, str]
    failed_step: str
    retry_counts: dict[str, int]

    # Human-in-the-loop: approval BEFORE critical tool execution
    planned_tools: list[dict]
    tool_approval_status: str  # pending / approved / rejected
    tool_approval_feedback: str

    # Human-in-the-loop: draft report approval
    human_decision: HumanDecision | None
    human_feedback: str
    approval_status: str  # pending / approved / rejected / finalised

    # Workflow metadata (provider, model, timestamps, ...)
    metadata: dict[str, str]

    # Observability
    activity_log: Annotated[list[str], operator.add]
    errors: Annotated[list[str], operator.add]


def initial_state(
    topic: str,
    max_revisions: int = 2,
    *,
    instructions: str = "",
    max_retries: int = 1,
    metadata: dict[str, str] | None = None,
) -> ResearchState:
    """Build the starting state for a new research run."""
    cleaned = topic.strip()
    if not cleaned:
        raise ValueError("Research topic must not be empty.")
    return ResearchState(
        topic=cleaned,
        instructions=instructions.strip(),
        max_revisions=max_revisions,
        max_retries=max(0, max_retries),
        research_questions=[],
        search_results=[],
        sources=[],
        findings="",
        verification_summary={},
        summary="",
        draft_report="",
        final_report="",
        planned_tools=[],
        tool_approval_status="pending",
        tool_approval_feedback="",
        status="started",
        next_step="plan_research",
        revision_count=0,
        agent_status={"supervisor": "active"},
        failed_step="",
        retry_counts={},
        human_decision=None,
        human_feedback="",
        approval_status="pending",
        metadata=dict(metadata or {}),
        activity_log=[f"Run started for topic: {cleaned}"],
        errors=[],
    )
