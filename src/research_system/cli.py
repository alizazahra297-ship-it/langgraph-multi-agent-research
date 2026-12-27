"""Command-line interface: run the full workflow in a terminal.

Usage::

    python -m research_system.cli "Your research topic"

By default this uses a local Ollama server (model ``llama3.2:latest``;
run ``python scripts/check_ollama.py`` first to verify your setup)
and collects real sources from DuckDuckGo, Wikipedia, and arXiv
(internet connection required for sources; no API key needed). The
draft is shown, then you are asked to approve it or reject it with
feedback, exactly like the Streamlit interface.
"""

from __future__ import annotations

import sys

from .config import Settings
from .llm import OllamaUnavailableError
from .tools import ToolError
from .service import ResearchService


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    topic = " ".join(args).strip() or "Multi-agent systems in education"

    settings = Settings.from_env()
    if settings.llm_provider == "ollama":
        print(
            f"[ollama] Using local model {settings.ollama_model} "
            f"at {settings.ollama_base_url} (no API key needed).\n"
        )
    if settings.web_search_enabled:
        print("[sources] Real sources via Semantic Scholar + Crossref + arXiv + Wikipedia + Tavily.\n")
    else:
        print(
            "[sources] Real sources via Semantic Scholar + Crossref + "
            "arXiv + Wikipedia + DuckDuckGo (no API key needed; "
            "internet required).\n"
        )

    service = ResearchService(settings)
    try:
        thread_id, state = service.start(topic)
    except (OllamaUnavailableError, ToolError) as exc:
        print(f"\n{exc}", file=sys.stderr)
        return 2
    print(f"Thread ID: {thread_id}\n")

    while service.pending_interrupt(state):
        interrupt = service.pending_interrupt(state) or {}
        if interrupt.get("type") == "tool_approval":
            print("\n--- Approval required BEFORE tool execution ---")
            print("No research tools have run yet. Planned tool calls:")
            for planned in interrupt.get("planned_tools", []):
                print(f"  - {planned.get('tool')}: query={planned.get('query')!r}")
            prompt = "\nApprove tool execution? [y = approve / n = reject] "
        else:
            print(state.get("draft_report", "(no draft produced)"))
            prompt = "\nApprove this draft? [y = approve / n = reject] "
        answer = input(prompt).strip().lower()
        try:
            if answer.startswith("y"):
                state = service.resume(thread_id, "approve")
            else:
                feedback = input("Feedback for the agents: ").strip()
                state = service.resume(thread_id, "reject", feedback)
        except (OllamaUnavailableError, ToolError) as exc:
            print(f"\n{exc}", file=sys.stderr)
            print(
                "Your draft is safely checkpointed; fix Ollama and "
                "resume the same thread later.",
                file=sys.stderr,
            )
            return 2
        if service.pending_interrupt(state) and state.get("draft_report"):
            print("\n--- Draft for review ---\n")
            print(state.get("draft_report", ""))

    print("\n--- Final report ---\n")
    print(state.get("final_report", "(no final report)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
