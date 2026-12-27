"""Provider-agnostic text generation layer.

Agents depend only on the small :class:`TextGenerator` protocol, never
on a specific vendor SDK. Two implementations are provided, selected
by ``LLM_PROVIDER``:

* :class:`OllamaLLM` — **the default**. Talks to a local Ollama server
  (``OLLAMA_BASE_URL``, default ``http://localhost:11434``) via
  LangChain's ``ChatOllama``, using ``OLLAMA_MODEL`` (default
  ``llama3.2:latest``, set via ``MODEL_NAME`` or ``OLLAMA_MODEL``).
  No API key and no cost. If the server or model is
  unavailable it raises :class:`OllamaUnavailableError` with exact
  fix-it steps — it never silently substitutes fake output.
* :class:`GeminiLLM` — optional Google Gemini provider
  (``LLM_PROVIDER=gemini``), configured with ``GOOGLE_API_KEY`` and
  ``MODEL_NAME``. The project runs fully on Ollama without it.
* :class:`OpenAICompatibleLLM` — talks to any OpenAI-compatible chat
  API (configured purely through ``LLM_API_KEY`` / ``LLM_BASE_URL`` /
  ``LLM_MODEL``) via LangChain's ``ChatOpenAI``.
There is deliberately no fake/demo generator in the shipped
application: if the configured LLM is unavailable, the system fails
with clear setup instructions instead of presenting template text as
real generation. (Tests use a test double at this boundary.)

Prompt convention: agents embed ``TASK:<name>`` and a
``PAYLOAD_JSON:`` block in the user prompt. A real LLM simply reads the
whole prompt as instructions plus data.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any, Protocol

from .config import Settings

_PAYLOAD_MARKER = "PAYLOAD_JSON:"


def build_prompt(task: str, instruction: str, payload: dict[str, Any]) -> str:
    """Assemble an agent prompt following the shared convention."""
    return (
        f"TASK:{task}\n\n{instruction}\n\n"
        f"{_PAYLOAD_MARKER}\n{json.dumps(payload, indent=2, ensure_ascii=False)}"
    )


class TextGenerator(Protocol):
    """Minimal interface every agent uses to generate text."""

    def complete(self, system: str, user: str) -> str:
        """Return generated text for the given system/user prompts."""
        ...


class LLMConfigurationError(ValueError):
    """Selected provider is missing required configuration (e.g. a key)."""


class LLMResponseError(RuntimeError):
    """The LLM returned an empty/unusable response."""


def validate_llm_response(content: object, provider: str) -> str:
    """Return generated text, or raise if it is empty/unusable.

    An empty completion is a failure, not a report: callers (and the
    supervisor's retry logic) must see it as an error.
    """
    text = content if isinstance(content, str) else str(content or "")
    if not text.strip():
        raise LLMResponseError(
            f"The {provider} model returned an empty response. "
            "Please try again; if it keeps happening, check the model "
            "name/configuration."
        )
    return text


class OllamaUnavailableError(RuntimeError):
    """Ollama server/model is unavailable; message explains the fix."""


def _ollama_fix_steps(settings: Settings) -> str:
    return (
        "To fix this:\n"
        "  1. Install Ollama from https://ollama.com (skip if installed).\n"
        "  2. Make sure Ollama is running (open the Ollama app, or run "
        "`ollama serve` in a terminal).\n"
        f"  3. Download the model once:  ollama pull {settings.ollama_model}\n"
        "  4. Verify with:  ollama list\n"
        "  5. Then run this project again. "
        "You can also run `python scripts/check_ollama.py` first to "
        "check your setup."
    )


def _server_unreachable_message(settings: Settings, detail: str = "") -> str:
    message = (
        f"Could not reach the Ollama server at {settings.ollama_base_url}. "
        "The research agents need Ollama running locally to generate text "
        "(no API key is needed).\n"
    )
    if detail:
        message += f"Details: {detail}\n"
    return message + _ollama_fix_steps(settings)


def _model_missing_message(settings: Settings, installed: list[str]) -> str:
    installed_text = ", ".join(installed) if installed else "(none)"
    return (
        f"Ollama is running, but the model '{settings.ollama_model}' is "
        f"not downloaded yet. Installed models: {installed_text}.\n"
        f"Download it once with:\n"
        f"  ollama pull {settings.ollama_model}\n"
        "Or set MODEL_NAME (or OLLAMA_MODEL) in your `.env` file to a "
        "model you already have (see `ollama list`), then run the "
        "project again."
    )


def _model_matches(installed: list[str], wanted: str) -> bool:
    """True if ``wanted`` is among Ollama's installed model names.

    Ollama reports names with tags (``llama3.2:latest``); a wanted name
    without a tag (``llama3.2``) matches any installed tag of it.
    """
    if wanted in installed:
        return True
    if ":" not in wanted:
        return any(name.startswith(wanted + ":") for name in installed)
    return False


def list_ollama_models(settings: Settings, *, timeout: float = 5.0) -> list[str]:
    """Return installed model names from the Ollama server.

    Raises :class:`OllamaUnavailableError` with fix-it steps when the
    server cannot be reached.
    """
    url = f"{settings.ollama_base_url}/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise OllamaUnavailableError(
            _server_unreachable_message(settings, str(exc))
        ) from exc
    models = data.get("models") or []
    return [str(m.get("name", "")) for m in models if isinstance(m, dict) and m.get("name")]


def ensure_ollama_available(settings: Settings) -> list[str]:
    """Fail fast with friendly instructions if Ollama is not ready.

    Returns the list of installed models when the server is reachable
    and the configured model is present.
    """
    installed = list_ollama_models(settings)
    if not _model_matches(installed, settings.ollama_model):
        raise OllamaUnavailableError(_model_missing_message(settings, installed))
    return installed


def _ensure_localhost_bypasses_proxy() -> None:
    """Keep local Ollama traffic out of any HTTP proxy.

    Some environments set ``NO_PROXY`` entries (for example bracketed
    IPv6 addresses) that the HTTP client used by the Ollama library
    cannot parse, which makes merely importing it fail. Drop such
    entries and make sure ``localhost``/``127.0.0.1`` bypass proxies,
    since the Ollama server is local by design.
    """
    for key in ("NO_PROXY", "no_proxy"):
        raw = os.environ.get(key, "")
        entries = [
            entry.strip()
            for entry in raw.split(",")
            if entry.strip() and "[" not in entry and "::" not in entry
        ]
        for host in ("localhost", "127.0.0.1"):
            if host not in entries:
                entries.append(host)
        os.environ[key] = ",".join(entries)


class OllamaLLM:
    """Text generator backed by a local Ollama server (the default)."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        _ensure_localhost_bypasses_proxy()
        try:
            from langchain_ollama import ChatOllama
        except ImportError as exc:
            raise OllamaUnavailableError(
                "The `langchain-ollama` package is not installed. "
                "Install the project dependencies first:\n"
                "  pip install -r requirements.txt\n"
                + _ollama_fix_steps(settings)
            ) from exc
        self._chat = ChatOllama(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
            temperature=0.3,
            # Research prompts carry collected sources; 4096 tokens
            # (default) fits them while keeping memory use modest
            # on an 8 GB RAM laptop.
            num_ctx=settings.ollama_num_ctx,
            # Bound output length so a run cannot generate forever
            # on a laptop CPU.
            num_predict=settings.ollama_num_predict,
            # CPU generation of a full report can take minutes on a
            # student laptop; do not cut it off early.
            client_kwargs={"timeout": 600},
        )

    def complete(self, system: str, user: str) -> str:
        from langchain_core.messages import HumanMessage, SystemMessage

        try:
            response = self._chat.invoke(
                [SystemMessage(content=system), HumanMessage(content=user)]
            )
        except Exception as exc:  # connection / model errors from the client
            raise self._translate_error(exc) from exc
        return validate_llm_response(response.content, "Ollama")

    def _translate_error(self, exc: Exception) -> Exception:
        """Turn client connection/model errors into friendly guidance.

        Anything that is not recognisably an Ollama availability
        problem is re-raised unchanged, and fake output is never
        substituted.
        """
        text = str(exc).lower()
        name = type(exc).__name__.lower()
        if "not found" in text and "model" in text:
            return OllamaUnavailableError(
                _model_missing_message(self._settings, [])
            )
        if (
            "connect" in name
            or "connection" in text
            or "timed out" in text
            or "timeout" in name
            or "refused" in text
        ):
            return OllamaUnavailableError(
                _server_unreachable_message(self._settings, str(exc))
            )
        return exc


class OpenAICompatibleLLM:
    """Text generator backed by an OpenAI-compatible chat endpoint."""

    def __init__(self, settings: Settings) -> None:
        if not settings.llm_api_key:
            raise ValueError("LLM_API_KEY is required for OpenAICompatibleLLM.")
        # Imported lazily so the provider package is only needed
        # when this provider is actually selected.
        from langchain_openai import ChatOpenAI

        kwargs: dict[str, Any] = {
            "api_key": settings.llm_api_key,
            "model": settings.llm_model,
            "temperature": 0.3,
        }
        if settings.llm_base_url:
            kwargs["base_url"] = settings.llm_base_url
        self._chat = ChatOpenAI(**kwargs)

    def complete(self, system: str, user: str) -> str:
        from langchain_core.messages import HumanMessage, SystemMessage

        response = self._chat.invoke(
            [SystemMessage(content=system), HumanMessage(content=user)]
        )
        return validate_llm_response(response.content, "hosted LLM")


class GeminiLLM:
    """Optional Google Gemini provider (teacher path stays Ollama).

    Selected only with ``LLM_PROVIDER=gemini``. Needs a free API key
    from Google AI Studio (https://aistudio.google.com/apikey),
    entered as ``GOOGLE_API_KEY`` in ``.env``; ``MODEL_NAME`` picks
    the model. Without a key this raises a clear configuration
    error instead of pretending to generate.
    """

    def __init__(self, settings: Settings) -> None:
        if not settings.google_api_key:
            raise LLMConfigurationError(
                "LLM_PROVIDER=gemini requires GOOGLE_API_KEY in your "
                "`.env` file. Get a free key from Google AI Studio "
                "(https://aistudio.google.com/apikey), add "
                "GOOGLE_API_KEY=<your key> and optionally "
                "MODEL_NAME=<model> to `.env`, then run again. "
                "Or switch back to the default LLM_PROVIDER=ollama, "
                "which needs no key."
            )
        self._settings = settings
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as exc:
            raise LLMConfigurationError(
                "The `langchain-google-genai` package is not installed. "
                "Run `pip install -r requirements.txt`."
            ) from exc
        self._chat = ChatGoogleGenerativeAI(
            model=settings.model_name,
            google_api_key=settings.google_api_key,
            temperature=0.3,
        )

    def complete(self, system: str, user: str) -> str:
        from langchain_core.messages import HumanMessage, SystemMessage

        response = self._chat.invoke(
            [SystemMessage(content=system), HumanMessage(content=user)]
        )
        return validate_llm_response(response.content, "Gemini")


def create_llm(settings: Settings) -> TextGenerator:
    """Create the generator for the configured provider (Ollama default)."""
    if settings.llm_provider == "ollama":
        return OllamaLLM(settings)
    if settings.llm_provider == "gemini":
        return GeminiLLM(settings)
    if not settings.llm_api_key:
        raise LLMConfigurationError(
            "LLM_PROVIDER=openai-compatible requires LLM_API_KEY in "
            "your `.env` file (or switch back to the default "
            "LLM_PROVIDER=ollama, which needs no key)."
        )
    return OpenAICompatibleLLM(settings)
