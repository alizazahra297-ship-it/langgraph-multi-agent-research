"""Unit tests for the state schema, reducers, and configuration."""

import pytest

from research_system.config import Settings
from research_system.state import initial_state, merge_sources


def test_initial_state_defaults():
    state = initial_state("  Solar energy  ", max_revisions=3)
    assert state["topic"] == "Solar energy"
    assert state["max_revisions"] == 3
    assert state["sources"] == []
    assert state["revision_count"] == 0
    assert state["human_decision"] is None


def test_initial_state_rejects_empty_topic():
    with pytest.raises(ValueError):
        initial_state("   ")


def test_merge_sources_dedupes_by_url():
    existing = [{"title": "A", "url": "https://example.org/a"}]
    new = [
        {"title": "A again", "url": "https://example.org/a"},
        {"title": "B", "url": "https://example.org/b"},
    ]
    merged = merge_sources(existing, new)
    assert [s["title"] for s in merged] == ["A", "B"]


def test_merge_sources_handles_none():
    assert merge_sources(None, None) == []
    assert merge_sources(None, [{"title": "X", "url": "u"}]) == [
        {"title": "X", "url": "u"}
    ]


def test_settings_default_provider_is_ollama():
    settings = Settings()
    assert settings.llm_provider == "ollama"
    assert settings.ollama_base_url == "http://localhost:11434"
    assert settings.ollama_model == "llama3.2:latest"
    assert settings.active_model == "llama3.2:latest"
    # There is no demo/fake provider.
    with pytest.raises(ValueError, match="Unknown LLM_PROVIDER"):
        Settings(llm_provider="demo")


def test_settings_provider_aliases_and_validation():
    assert Settings(llm_provider=" Ollama ").llm_provider == "ollama"
    assert Settings(llm_provider="openai").llm_provider == "openai-compatible"
    with pytest.raises(ValueError, match="Unknown LLM_PROVIDER"):
        Settings(llm_provider="something-else")


def test_settings_from_env(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setenv("LLM_API_KEY", "sk-from-env")
    monkeypatch.setenv("LLM_MODEL", "some-model")
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
    monkeypatch.setenv("MAX_REVISIONS", "5")
    settings = Settings.from_env(load_dotenv_file=False)
    assert settings.llm_api_key == "sk-from-env"
    assert settings.llm_model == "some-model"
    assert settings.web_search_enabled is True
    assert settings.max_revisions == 5
    # A pre-existing key-only setup keeps using the hosted API.
    assert settings.llm_provider == "openai-compatible"


def test_settings_from_env_ollama(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434/")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:3b")
    settings = Settings.from_env(load_dotenv_file=False)
    assert settings.llm_provider == "ollama"
    assert settings.ollama_base_url == "http://localhost:11434"
    assert settings.ollama_model == "qwen2.5:3b"


def test_settings_from_env_ignores_bad_int(monkeypatch):
    for name in ("LLM_PROVIDER", "LLM_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MAX_REVISIONS", "not-a-number")
    settings = Settings.from_env(load_dotenv_file=False)
    assert settings.max_revisions == 2
    # Nothing configured at all -> Ollama default, not demo.
    assert settings.llm_provider == "ollama"


def test_default_model_is_llama32_latest_with_8gb_defaults():
    settings = Settings()
    assert settings.ollama_model == "llama3.2:latest"
    assert settings.model_name == "llama3.2:latest"
    assert settings.active_model == "llama3.2:latest"
    assert settings.ollama_base_url == "http://localhost:11434"
    # Sized for an 8 GB RAM laptop.
    assert settings.ollama_num_ctx == 4096
    assert settings.ollama_num_predict == 1024
    assert settings.max_sources == 6


def test_model_name_env_configures_ollama_model(monkeypatch):
    for name in ("LLM_PROVIDER", "LLM_API_KEY", "OPENAI_API_KEY",
                 "OLLAMA_MODEL", "GOOGLE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MODEL_NAME", "llama3.2:latest")
    settings = Settings.from_env(load_dotenv_file=False)
    assert settings.llm_provider == "ollama"
    assert settings.ollama_model == "llama3.2:latest"
    assert settings.active_model == "llama3.2:latest"
    assert settings.google_api_key is None  # no paid API required


def test_ollama_model_env_overrides_model_name(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("MODEL_NAME", "llama3.2:latest")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:0.5b")
    settings = Settings.from_env(load_dotenv_file=False)
    assert settings.ollama_model == "qwen2.5:0.5b"
    assert settings.model_name == "qwen2.5:0.5b"


def test_gemini_provider_still_defaults_to_gemini_model(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.delenv("MODEL_NAME", raising=False)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    settings = Settings.from_env(load_dotenv_file=False)
    assert settings.model_name == "gemini-2.5-flash"
    assert Settings(llm_provider="gemini").model_name == "gemini-2.5-flash"


def test_all_agents_share_one_llm_instance():
    from fakes import FakeLLM, FakeSearchTool
    from research_system.agents.research import ResearchAgent
    from research_system.agents.summarization import SummarizationAgent
    from research_system.agents.supervisor import SupervisorAgent

    llm = FakeLLM()
    supervisor = SupervisorAgent(llm)
    researcher = ResearchAgent(llm, FakeSearchTool())
    summarizer = SummarizationAgent(llm)
    assert supervisor._llm is llm
    assert researcher._llm is llm
    assert summarizer._llm is llm


def test_compact_sources_for_prompt_bounds_text():
    from research_system.tools import compact_sources_for_prompt

    sources = [{
        "title": "Paper", "url": "https://example.com", "snippet": "s" * 900,
        "abstract": "a" * 2000, "authors": ["A", "B", "C", "D"],
        "year": 2024, "doi": "10.1000/xyz", "source_type": "crossref",
    }]
    compact = compact_sources_for_prompt(sources)
    assert len(compact[0]["text"]) <= 700
    assert compact[0]["text"].startswith("aaa")  # abstract preferred
    assert "snippet" not in compact[0] and "abstract" not in compact[0]
    assert compact[0]["authors"] == ["A", "B", "C"]
    # Original record untouched (full text stays in state/UI).
    assert len(sources[0]["abstract"]) == 2000
