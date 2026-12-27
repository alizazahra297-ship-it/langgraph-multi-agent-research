"""Test doubles: fake LLM and fake search tool.

These exist ONLY for the test suite (mocking at the boundary is
standard professional practice). The shipped application contains no
fake/demo generation and no placeholder sources: at runtime the LLM
is Ollama (or an optional hosted API) and sources come from real
search tools.
"""

from __future__ import annotations

import json
import re
from typing import Any

from research_system.llm import _PAYLOAD_MARKER
from research_system.state import Source


class FakeSearchTool:
    """Returns fixed, realistic source records for tests."""

    name = "fake_search_tool"

    def search(self, query: str, max_results: int = 5) -> list[Source]:
        records = [
            Source(
                title=f"{query} — Wikipedia",
                url="https://en.wikipedia.org/wiki/Multi-agent_system",
                snippet=f"Background material about {query}.",
                source_type="wikipedia",
                query=query,
            ),
            Source(
                title=f"Research paper on {query}",
                url="https://arxiv.org/abs/2501.00083",
                snippet=f"Academic findings related to {query}.",
                source_type="arxiv",
                query=query,
            ),
            Source(
                title=f"Overview article: {query}",
                url="https://example.com/overview",
                snippet=f"An overview of {query} and its applications.",
                source_type="web",
                query=query,
            ),
            Source(
                title=f"Methods article: {query}",
                url="https://example.com/methods",
                snippet=f"Methods and limitations in {query}.",
                source_type="web",
                query=query,
            ),
        ]
        return records[: max(1, max_results)]


class FakeLLM:
    """Deterministic test double for the TextGenerator protocol.

    The output is composed from the structured payload in the prompt,
    which keeps fake reports specific to the entered topic and to the
    sources that were actually collected, instead of returning canned
    text unrelated to the input.
    """

    def complete(self, system: str, user: str) -> str:
        task, payload = self._parse(user)
        handler = {
            "plan_questions": self._plan_questions,
            "research_notes": self._research_notes,
            "draft_report": self._draft_report,
            "revise_report": self._revise_report,
        }.get(task, self._generic)
        return handler(payload)

    # -- prompt parsing -------------------------------------------------
    @staticmethod
    def _parse(user: str) -> tuple[str, dict[str, Any]]:
        task_match = re.search(r"TASK:([a-z_]+)", user)
        task = task_match.group(1) if task_match else ""
        payload: dict[str, Any] = {}
        if _PAYLOAD_MARKER in user:
            raw = user.split(_PAYLOAD_MARKER, 1)[1].strip()
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    payload = parsed
            except json.JSONDecodeError:
                payload = {}
        return task, payload

    # -- task handlers --------------------------------------------------
    @staticmethod
    def _plan_questions(payload: dict[str, Any]) -> str:
        topic = str(payload.get("topic", "the topic")).strip()
        questions = [
            f"What is {topic}, and why does it matter?",
            f"What are the main approaches, methods, or components involved in {topic}?",
            f"What benefits, limitations, and open challenges are reported for {topic}?",
            f"What recent developments or future directions are emerging in {topic}?",
        ]
        return "\n".join(f"- {q}" for q in questions)

    @staticmethod
    def _research_notes(payload: dict[str, Any]) -> str:
        topic = str(payload.get("topic", "the topic")).strip()
        sources = payload.get("sources") or []
        lines = [f"Research notes on {topic}:", ""]
        if not sources:
            lines.append("No sources were collected for this topic.")
        for index, source in enumerate(sources, start=1):
            title = source.get("title", "Untitled source")
            snippet = str(source.get("text") or source.get("snippet", "")).strip()
            lines.append(f"- [{index}] {title}: {snippet}")
        return "\n".join(lines)

    @classmethod
    def _draft_report(cls, payload: dict[str, Any]) -> str:
        topic = str(payload.get("topic", "the topic")).strip()
        sources = payload.get("sources") or []
        findings = str(payload.get("findings", "")).strip()
        return cls._compose_report(topic, sources, findings, feedback="")

    @classmethod
    def _revise_report(cls, payload: dict[str, Any]) -> str:
        topic = str(payload.get("topic", "the topic")).strip()
        sources = payload.get("sources") or []
        findings = str(payload.get("findings", "")).strip()
        feedback = str(payload.get("human_feedback", "")).strip()
        return cls._compose_report(topic, sources, findings, feedback=feedback)

    @staticmethod
    def _compose_report(
        topic: str,
        sources: list[dict[str, Any]],
        findings: str,
        feedback: str,
    ) -> str:
        citations = " ".join(f"[{i}]" for i in range(1, len(sources) + 1))
        key_points = []
        for index, source in enumerate(sources, start=1):
            snippet = str(source.get("text") or source.get("snippet", "")).strip()
            if snippet:
                key_points.append(f"- {snippet} [{index}]")
        if not key_points:
            key_points.append("- No source material was available for this draft.")

        parts = [
            f"# Research Report: {topic}",
            "",
            "",
            "## Executive Summary",
            "",
            f"This report introduces {topic}, summarises the material "
            f"collected during the research stage {citations}, and "
            "highlights the main points a reader should take away. "
            "It was produced by a multi-agent workflow in which a "
            "supervisor coordinated a research agent and a "
            "summarization agent, with a human reviewer approving the "
            "draft before finalisation.",
            "",
            "## Key Findings",
            "",
            *key_points,
            "",
            "## Analysis",
            "",
            findings
            or f"The collected material gives an initial picture of {topic}. "
            "A live research run would expand this section with "
            "evidence drawn directly from the cited sources.",
            "",
        ]
        if feedback:
            parts += [
                "## Revision Note",
                "",
                "This draft was revised in response to reviewer "
                f"feedback: \"{feedback}\" The structure and emphasis "
                "of the report were adjusted accordingly, and the "
                "reviewer is asked to confirm that the concern has "
                "been addressed.",
                "",
            ]
        parts += [
            "## Conclusion",
            "",
            f"{topic} is an active area with clear practical value and "
            "open questions that merit further study. The sources "
            "below provide the starting point for deeper reading.",
            "",
            "## References",
            "",
        ]
        if sources:
            for index, source in enumerate(sources, start=1):
                title = source.get("title", "Untitled source")
                url = source.get("url", "")
                parts.append(f"{index}. {title} — {url}" if url else f"{index}. {title}")
        else:
            parts.append("No references were collected.")
        return "\n".join(parts).strip() + "\n"

    @staticmethod
    def _generic(payload: dict[str, Any]) -> str:
        topic = str(payload.get("topic", "the topic")).strip()
        return f"Fake response about {topic}."
