"""Unit tests for the Ollama provider (default) and its error paths.

No real Ollama server is required: the HTTP layer and the
``langchain_ollama`` client are mocked. The key behaviours under test
are that Ollama is the default provider and that an unavailable
server/model produces clear instructions instead of silent demo
output.
"""

import json
import sys
import types
import urllib.error

import pytest

from research_system.config import Settings
from research_system.llm import (
    OllamaLLM,
    OllamaUnavailableError,
    create_llm,
    ensure_ollama_available,
    list_ollama_models,
)
from research_system.service import ResearchService


def _fake_tags_response(model_names):
    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(
                {"models": [{"name": name} for name in model_names]}
            ).encode()

    return FakeResponse()


def _install_fake_chat_ollama(monkeypatch, behaviour):
    """Replace langchain_ollama.ChatOllama with a recording fake."""
    captured = {}

    class FakeChatOllama:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def invoke(self, messages):
            captured["messages"] = messages
            return behaviour()

    module = types.ModuleType("langchain_ollama")
    module.ChatOllama = FakeChatOllama
    monkeypatch.setitem(sys.modules, "langchain_ollama", module)
    return captured


def test_create_llm_defaults_to_ollama(monkeypatch):
    captured = _install_fake_chat_ollama(
        monkeypatch, lambda: types.SimpleNamespace(content="ok")
    )
    llm = create_llm(Settings())
    assert isinstance(llm, OllamaLLM)
    assert captured["model"] == "llama3.2:latest"
    assert captured["base_url"] == "http://localhost:11434"
    # 8 GB RAM laptop defaults reach ChatOllama.
    assert captured["num_ctx"] == 4096
    assert captured["num_predict"] == 1024


def test_ollama_llm_uses_configured_model_and_url(monkeypatch):
    captured = _install_fake_chat_ollama(
        monkeypatch, lambda: types.SimpleNamespace(content="hello from ollama")
    )
    settings = Settings(
        ollama_base_url="http://localhost:11434",
        ollama_model="qwen2.5:3b",
    )
    assert OllamaLLM(settings).complete("system", "user") == "hello from ollama"
    assert captured["model"] == "qwen2.5:3b"


def test_no_demo_provider_exists():
    with pytest.raises(ValueError, match="Unknown LLM_PROVIDER"):
        Settings(llm_provider="demo")


def test_openai_compatible_without_key_is_an_error():
    with pytest.raises(ValueError, match="LLM_API_KEY"):
        create_llm(Settings(llm_provider="openai-compatible", llm_api_key=None))


def test_list_ollama_models_parses_tags(monkeypatch):
    def fake_urlopen(url, timeout):
        assert url == "http://localhost:11434/api/tags"
        return _fake_tags_response(["llama3.2:latest", "phi3:latest"])

    monkeypatch.setattr("research_system.llm.urllib.request.urlopen", fake_urlopen)
    assert list_ollama_models(Settings()) == ["llama3.2:latest", "phi3:latest"]
    assert ensure_ollama_available(Settings()) == ["llama3.2:latest", "phi3:latest"]


def test_unreachable_server_gives_friendly_instructions(monkeypatch):
    def fake_urlopen(url, timeout):
        raise urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))

    monkeypatch.setattr("research_system.llm.urllib.request.urlopen", fake_urlopen)
    with pytest.raises(OllamaUnavailableError) as excinfo:
        ensure_ollama_available(Settings())
    message = str(excinfo.value)
    assert "Could not reach the Ollama server" in message
    assert "ollama pull llama3.2:latest" in message
    assert "ollama.com" in message
    assert "check_ollama.py" in message


def test_missing_model_gives_pull_command(monkeypatch):
    monkeypatch.setattr(
        "research_system.llm.urllib.request.urlopen",
        lambda url, timeout: _fake_tags_response(["phi3:latest"]),
    )
    with pytest.raises(OllamaUnavailableError) as excinfo:
        ensure_ollama_available(Settings())
    message = str(excinfo.value)
    assert "not downloaded yet" in message
    assert "ollama pull llama3.2:latest" in message
    assert "phi3:latest" in message


def test_untagged_model_name_matches_installed_tag(monkeypatch):
    monkeypatch.setattr(
        "research_system.llm.urllib.request.urlopen",
        lambda url, timeout: _fake_tags_response(["llama3.2:latest"]),
    )
    assert ensure_ollama_available(Settings(ollama_model="llama3.2"))


def test_generation_connection_error_is_translated(monkeypatch):
    def boom():
        raise ConnectionError("[Errno 111] Connection refused")

    _install_fake_chat_ollama(monkeypatch, boom)
    with pytest.raises(OllamaUnavailableError, match="ollama pull llama3.2:latest"):
        OllamaLLM(Settings()).complete("system", "user")


def test_generation_model_not_found_is_translated(monkeypatch):
    def boom():
        raise RuntimeError("model 'llama3.2:latest' not found, try pulling it first")

    _install_fake_chat_ollama(monkeypatch, boom)
    with pytest.raises(OllamaUnavailableError, match="ollama pull llama3.2:latest"):
        OllamaLLM(Settings()).complete("system", "user")


def test_service_fails_fast_instead_of_fake_output(monkeypatch, tmp_path):
    """With Ollama down, start() must error — never fake-generate."""

    def fake_urlopen(url, timeout):
        raise urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))

    monkeypatch.setattr("research_system.llm.urllib.request.urlopen", fake_urlopen)
    _install_fake_chat_ollama(
        monkeypatch, lambda: types.SimpleNamespace(content="should not be used")
    )
    settings = Settings(checkpoint_db=str(tmp_path / "checkpoints.db"))
    service = ResearchService(settings)
    with pytest.raises(OllamaUnavailableError, match="ollama pull"):
        service.start("Any topic")
