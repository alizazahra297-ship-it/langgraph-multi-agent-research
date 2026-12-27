"""Environment-based configuration for the research system.

The default LLM provider is a **local Ollama server** (no API key and
no cost): install Ollama, pull the configured model, and the agents
generate text on your own machine. Two other providers exist:

* ``gemini`` — Google Gemini via ``GOOGLE_API_KEY`` (optional,
  cloud deployment only; get a key from Google AI Studio).
* ``openai-compatible`` — any hosted OpenAI-compatible chat API,
  configured with ``LLM_API_KEY`` / ``LLM_BASE_URL`` / ``LLM_MODEL``.
There is no demo/fake mode: if Ollama is unavailable the system
fails with clear setup instructions rather than presenting template
text as real generation.

All settings are read from environment variables (optionally loaded
from a local ``.env`` file). Nothing secret is hard-coded.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

#: Providers accepted for ``LLM_PROVIDER`` (after alias normalisation).
LLM_PROVIDERS = ("ollama", "gemini", "openai-compatible")

_PROVIDER_ALIASES = {
    "ollama": "ollama",
    "gemini": "gemini",
    "google": "gemini",
    "google-gemini": "gemini",
    "openai": "openai-compatible",
    "openai-compatible": "openai-compatible",
    "openai_compatible": "openai-compatible",
}

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
#: Default local model (about 2 GB download). ``llama3.2:latest``
#: is the 3B Llama 3.2 model and runs on an 8 GB RAM laptop CPU.
#: Alternatives: ``qwen2.5:3b``, ``phi3``, or ``llama3.2:1b`` for
#: slower machines (see README).
DEFAULT_OLLAMA_MODEL = "llama3.2:latest"
#: Context window sized for an 8 GB RAM laptop: large enough for the
#: collected sources, small enough to keep the KV cache modest.
DEFAULT_OLLAMA_NUM_CTX = 4096
#: Output-token cap per generation, bounding worst-case wait time.
DEFAULT_OLLAMA_NUM_PREDICT = 1024
#: Default Gemini model when LLM_PROVIDER=gemini and MODEL_NAME is unset.
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"


def normalise_provider(raw: str | None) -> str:
    """Return the canonical provider name or raise ``ValueError``."""
    key = (raw or "ollama").strip().lower()
    try:
        return _PROVIDER_ALIASES[key]
    except KeyError:
        raise ValueError(
            f"Unknown LLM_PROVIDER {raw!r}. "
            f"Use one of: {', '.join(LLM_PROVIDERS)}."
        ) from None


@dataclass(frozen=True)
class Settings:
    """Runtime settings resolved from the environment."""

    #: "ollama" (default, required path) or "openai-compatible".
    llm_provider: str = "ollama"
    ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL
    ollama_model: str = DEFAULT_OLLAMA_MODEL
    ollama_num_ctx: int = DEFAULT_OLLAMA_NUM_CTX
    ollama_num_predict: int = DEFAULT_OLLAMA_NUM_PREDICT
    llm_api_key: str | None = None
    llm_base_url: str | None = None
    llm_model: str = "gpt-4o-mini"
    google_api_key: str | None = None
    #: Generic model name: defaults to the Ollama model; with
    #: LLM_PROVIDER=gemini it holds the Gemini model instead.
    model_name: str = DEFAULT_OLLAMA_MODEL
    semantic_scholar_api_key: str | None = None
    tavily_api_key: str | None = None
    checkpoint_db: str = "data/checkpoints.db"
    max_revisions: int = 2
    max_sources: int = 6
    max_retries: int = 1
    max_doi_verifications: int = 5

    def __post_init__(self) -> None:
        object.__setattr__(self, "llm_provider", normalise_provider(self.llm_provider))
        object.__setattr__(
            self, "ollama_base_url", (self.ollama_base_url or DEFAULT_OLLAMA_BASE_URL).rstrip("/")
        )
        object.__setattr__(
            self, "ollama_model", (self.ollama_model or DEFAULT_OLLAMA_MODEL).strip()
        )
        model_name = (self.model_name or "").strip()
        if self.llm_provider == "ollama":
            # MODEL_NAME and OLLAMA_MODEL name the same local model;
            # keep them in sync so either one configures the agents.
            if model_name and model_name != DEFAULT_OLLAMA_MODEL \
                    and self.ollama_model == DEFAULT_OLLAMA_MODEL:
                object.__setattr__(self, "ollama_model", model_name)
            else:
                object.__setattr__(self, "model_name", self.ollama_model)
        elif self.llm_provider == "gemini" and (
            not model_name or model_name == DEFAULT_OLLAMA_MODEL
        ):
            object.__setattr__(self, "model_name", DEFAULT_GEMINI_MODEL)
        elif model_name:
            object.__setattr__(self, "model_name", model_name)

    @property
    def active_model(self) -> str:
        """Model name of the selected provider (for display/logging)."""
        if self.llm_provider == "ollama":
            return self.ollama_model
        if self.llm_provider == "gemini":
            return self.model_name
        return self.llm_model

    @property
    def web_search_enabled(self) -> bool:
        """True when a Tavily key is configured for live web search."""
        return bool(self.tavily_api_key)

    @classmethod
    def from_env(cls, *, load_dotenv_file: bool = True) -> "Settings":
        if load_dotenv_file:
            try:
                from dotenv import load_dotenv

                load_dotenv()
            except ImportError:  # python-dotenv is optional at runtime
                pass

        def _int(name: str, default: int) -> int:
            raw = os.getenv(name)
            if raw is None or raw.strip() == "":
                return default
            try:
                return max(0, int(raw))
            except ValueError:
                return default

        api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or None
        provider = os.getenv("LLM_PROVIDER")
        if not provider:
            # Default is Ollama. The one exception: an existing setup
            # that only ever set an API key keeps using that hosted API
            # instead of silently switching providers.
            provider = "openai-compatible" if api_key else "ollama"

        # MODEL_NAME is the documented model setting. For the Ollama
        # provider it names the local model (OLLAMA_MODEL, when set,
        # takes precedence for backward compatibility); for Gemini
        # it names the Gemini model.
        raw_model_name = (os.getenv("MODEL_NAME") or "").strip() or None
        provider_key = normalise_provider(provider)
        ollama_model = (
            os.getenv("OLLAMA_MODEL")
            or (raw_model_name if provider_key == "ollama" else None)
            or DEFAULT_OLLAMA_MODEL
        )
        if raw_model_name:
            model_name = raw_model_name
        elif provider_key == "gemini":
            model_name = DEFAULT_GEMINI_MODEL
        else:
            model_name = ollama_model

        return cls(
            llm_provider=provider,
            ollama_base_url=os.getenv("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_BASE_URL,
            ollama_model=ollama_model,
            ollama_num_ctx=max(512, _int("OLLAMA_NUM_CTX", DEFAULT_OLLAMA_NUM_CTX)),
            ollama_num_predict=max(
                64, _int("OLLAMA_NUM_PREDICT", DEFAULT_OLLAMA_NUM_PREDICT)
            ),
            llm_api_key=api_key,
            llm_base_url=os.getenv("LLM_BASE_URL") or None,
            llm_model=os.getenv("LLM_MODEL") or "gpt-4o-mini",
            google_api_key=os.getenv("GOOGLE_API_KEY") or None,
            model_name=model_name,
            semantic_scholar_api_key=os.getenv("SEMANTIC_SCHOLAR_API_KEY") or None,
            tavily_api_key=os.getenv("TAVILY_API_KEY") or None,
            checkpoint_db=(os.getenv("DATABASE_PATH") or os.getenv("CHECKPOINT_DB")
                           or "data/checkpoints.db"),
            max_revisions=_int("MAX_REVISIONS", 2),
            max_sources=max(1, _int("MAX_SOURCES", 6)),
            max_retries=_int("MAX_RETRIES", 1),
            max_doi_verifications=max(0, _int("MAX_DOI_VERIFICATIONS", 5)),
        )

    def ensure_checkpoint_dir(self) -> Path:
        """Create the parent directory of the checkpoint database."""
        path = Path(self.checkpoint_db)
        if path.parent and str(path.parent) not in ("", "."):
            path.parent.mkdir(parents=True, exist_ok=True)
        return path
