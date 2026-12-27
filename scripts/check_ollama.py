#!/usr/bin/env python3
"""Check that Ollama is ready for this project — run this first.

Usage (from the project folder)::

    python scripts/check_ollama.py            # checks only
    python scripts/check_ollama.py --prompt   # + tiny test generation

On Windows, use ``py scripts\\check_ollama.py`` if ``python`` is not
on your PATH.

It verifies, step by step:
  1. the Ollama server answers at OLLAMA_BASE_URL
     (default http://localhost:11434),
  2. which models are installed,
  3. that the configured model (MODEL_NAME, default llama3.2:latest)
     is present — printing the exact `ollama pull ...` command if not,
  4. optionally (--prompt) that the model can actually generate text.

Exit code 0 means everything passed; 1 means something needs fixing
(the output says exactly what).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make the src/ layout importable without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from research_system.config import Settings  # noqa: E402
from research_system.llm import (  # noqa: E402
    OllamaLLM,
    OllamaUnavailableError,
    list_ollama_models,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--prompt",
        action="store_true",
        help="also send a tiny test prompt to the model",
    )
    args = parser.parse_args(argv)

    settings = Settings.from_env()
    print("Ollama setup check")
    print("------------------")
    print(f"Provider (LLM_PROVIDER): {settings.llm_provider}")
    if settings.llm_provider != "ollama":
        print(
            "NOTE: LLM_PROVIDER is not 'ollama', so the project will not "
            "use Ollama. Remove that setting from `.env` (Ollama is the "
            "default) if your teacher requires Ollama."
        )
    print(f"Server   (OLLAMA_BASE_URL): {settings.ollama_base_url}")
    print(f"Model    (MODEL_NAME):    {settings.ollama_model}")
    print()

    # 1-2. Server reachable? Which models are installed?
    try:
        installed = list_ollama_models(settings)
    except OllamaUnavailableError as exc:
        print(f"[FAIL] Ollama server is not reachable.\n\n{exc}")
        return 1
    print(f"[PASS] Ollama server is running at {settings.ollama_base_url}")
    if installed:
        print("       Installed models:")
        for name in installed:
            marker = "  <- configured model" if name == settings.ollama_model else ""
            print(f"         - {name}{marker}")
    else:
        print("       Installed models: (none yet)")

    # 3. Configured model present?
    wanted = settings.ollama_model
    present = wanted in installed or (
        ":" not in wanted and any(n.startswith(wanted + ":") for n in installed)
    )
    if not present:
        print(
            f"\n[FAIL] Model '{wanted}' is not downloaded yet.\n"
            f"Download it once (needs internet, about 2 GB for llama3.2:latest):\n"
            f"  ollama pull {wanted}\n"
            f"Then run this check again."
        )
        return 1
    print(f"[PASS] Model '{wanted}' is installed")

    # 4. Optional real generation.
    if args.prompt:
        print("\nSending a tiny test prompt (first run can take a minute)…")
        try:
            reply = OllamaLLM(settings).complete(
                "You are a helpful assistant. Answer in one short sentence.",
                "Say hello and name one use of multi-agent systems.",
            )
        except OllamaUnavailableError as exc:
            print(f"[FAIL] Test generation failed.\n\n{exc}")
            return 1
        print(f"[PASS] Model replied: {reply.strip()[:300]}")

    print(
        "\nAll checks passed. You can now run the project:\n"
        "  streamlit run streamlit_app.py\n"
        "or:\n"
        '  PYTHONPATH=src python -m research_system.cli "Your research topic"'
        "\n  (Windows PowerShell: $env:PYTHONPATH=\"src\"; "
        'python -m research_system.cli "Your research topic")'
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
