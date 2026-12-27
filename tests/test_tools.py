"""Unit tests for the real search tools (network mocked at boundary)."""

import json
import sys
import types
import urllib.error

import pytest

from research_system.config import Settings
from research_system.llm import OpenAICompatibleLLM
from research_system.tools import (
    ArxivSearchTool,
    CompositeSearchTool,
    DuckDuckGoSearchTool,
    TavilySearchTool,
    ToolError,
    WikipediaSearchTool,
    clean_text,
    create_search_tool,
    dedupe_sources,
    format_citations,
)


def test_clean_text_strips_html_and_truncates():
    assert clean_text("  a <b>b</b>\n c &amp; d ") == "a b c & d"
    assert clean_text("x" * 50, limit=10).endswith("…")
    assert len(clean_text("x" * 50, limit=10)) == 10


def test_dedupe_and_format_citations():
    sources = [
        {"title": "One", "url": "https://example.com/1"},
        {"title": "One copy", "url": "https://example.com/1"},
        {"title": "Two", "url": "https://example.com/2"},
    ]
    unique = dedupe_sources(sources)
    assert len(unique) == 2
    text = format_citations(unique)
    # Citations now include authors/year/DOI when present.
    assert "1. One. https://example.com/1" in text
    assert "2. Two. https://example.com/2" in text
    assert format_citations([]) == "No references were collected."


def test_duckduckgo_parse_keeps_only_real_urls():
    results = [
        {"title": "Real", "href": "https://example.com/page", "body": "Snippet."},
        {"title": "Redirect", "href": "/go/v1/abc123", "body": "Not citable."},
        {"title": "", "href": "https://example.com/no-title", "body": "x"},
    ]
    sources = DuckDuckGoSearchTool.parse_results(results, "query")
    assert len(sources) == 1
    assert sources[0]["url"] == "https://example.com/page"
    assert sources[0]["source_type"] == "web"


def test_duckduckgo_search_uses_ddgs(monkeypatch):
    class FakeDDGS:
        def __init__(self, timeout=None):
            self.timeout = timeout

        def text(self, query, max_results=5):
            return [
                {
                    "title": f"Result for {query}",
                    "href": "https://example.com/result",
                    "body": "Body text.",
                }
            ]

    module = types.ModuleType("ddgs")
    module.DDGS = FakeDDGS
    monkeypatch.setitem(sys.modules, "ddgs", module)
    sources = DuckDuckGoSearchTool().search("agents", max_results=2)
    assert sources[0]["title"] == "Result for agents"


def test_duckduckgo_failure_raises_tool_error(monkeypatch):
    class FailingDDGS:
        def __init__(self, timeout=None):
            pass

        def text(self, query, max_results=5):
            raise RuntimeError("rate limited")

    module = types.ModuleType("ddgs")
    module.DDGS = FailingDDGS
    monkeypatch.setitem(sys.modules, "ddgs", module)
    with pytest.raises(ToolError, match="DuckDuckGo search failed"):
        DuckDuckGoSearchTool(retries=0).search("agents")


def test_wikipedia_parse_results():
    data = {
        "query": {
            "search": [
                {
                    "title": "Multi-agent system",
                    "snippet": "A <span class=\"searchmatch\">multi-agent</span> system…",
                },
                {"title": "", "snippet": "ignored"},
            ]
        }
    }
    sources = WikipediaSearchTool.parse_results(data, "agents")
    assert len(sources) == 1
    assert sources[0]["url"] == "https://en.wikipedia.org/wiki/Multi-agent_system"
    assert sources[0]["source_type"] == "wikipedia"
    assert "<span" not in sources[0]["snippet"]


def test_wikipedia_search_http(monkeypatch):
    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(
                {"query": {"search": [{"title": "AI agent", "snippet": "s"}]}}
            ).encode()

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["ua"] = request.headers.get("User-agent")
        return FakeResponse()

    monkeypatch.setattr("research_system.tools.urllib.request.urlopen", fake_urlopen)
    sources = WikipediaSearchTool().search("AI agents", max_results=2)
    assert "en.wikipedia.org/w/api.php" in captured["url"]
    assert captured["ua"]  # polite User-Agent is sent
    assert sources[0]["url"] == "https://en.wikipedia.org/wiki/AI_agent"


_ARXIV_FEED = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>https://arxiv.org/abs/2501.00083v1</id>
    <title>AI Agent for Education</title>
    <summary>A multi-agent framework for education.</summary>
  </entry>
  <entry>
    <id>not-a-url</id>
    <title>Broken entry</title>
    <summary>Ignored.</summary>
  </entry>
</feed>"""


def test_arxiv_parse_results():
    sources = ArxivSearchTool.parse_results(_ARXIV_FEED, "agents")
    assert len(sources) == 1
    assert sources[0]["url"] == "https://arxiv.org/abs/2501.00083v1"
    assert sources[0]["source_type"] == "arxiv"
    assert "multi-agent framework" in sources[0]["snippet"]


def test_arxiv_parse_rejects_garbage():
    with pytest.raises(ToolError, match="unreadable"):
        ArxivSearchTool.parse_results(b"not xml", "agents")


def test_tavily_parse_and_http(monkeypatch):
    data = {
        "results": [
            {"title": " Real Title ", "url": "https://example.com/p", "content": "c"},
            {"title": "Bad", "url": "/relative", "content": "ignored"},
        ]
    }
    sources = TavilySearchTool.parse_results(data, "query")
    assert len(sources) == 1
    assert sources[0]["title"] == "Real Title"

    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(data).encode()

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["body"] = json.loads(request.data.decode())
        return FakeResponse()

    monkeypatch.setattr("research_system.tools.urllib.request.urlopen", fake_urlopen)
    sources = TavilySearchTool("tvly-test").search("agents", max_results=2)
    assert captured["url"] == "https://api.tavily.com/search"
    assert captured["body"]["query"] == "agents"
    assert sources[0]["url"] == "https://example.com/p"


class _StubTool:
    def __init__(self, name, sources=None, error=None):
        self.name = name
        self._sources = sources or []
        self._error = error

    def search(self, query, max_results=5):
        if self._error:
            raise ToolError(self._error)
        return self._sources[:max_results]


def _source(title, url):
    return {"title": title, "url": url, "snippet": "s", "source_type": "web", "query": "q"}


def test_composite_merges_and_dedupes_across_backends():
    composite = CompositeSearchTool(
        [
            (_StubTool("a", [_source("A", "https://e.com/1")]), 4),
            (
                _StubTool(
                    "b",
                    [_source("A copy", "https://e.com/1"), _source("B", "https://e.com/2")],
                ),
                2,
            ),
        ]
    )
    sources = composite.search("topic", max_results=6)
    assert [s["url"] for s in sources] == ["https://e.com/1", "https://e.com/2"]


def test_composite_survives_one_backend_failure():
    composite = CompositeSearchTool(
        [
            (_StubTool("broken", error="timeout"), 4),
            (_StubTool("ok", [_source("B", "https://e.com/2")]), 2),
        ]
    )
    assert len(composite.search("topic")) == 1


def test_composite_all_backends_fail_raises_with_reasons():
    composite = CompositeSearchTool(
        [
            (_StubTool("broken", error="timeout"), 4),
            (_StubTool("empty", []), 2),
        ]
    )
    with pytest.raises(ToolError, match="Could not collect any real sources"):
        composite.search("topic")


def test_create_search_tool_default_is_real_composite():
    tool = create_search_tool(Settings())
    assert isinstance(tool, CompositeSearchTool)
    assert tool.backend_names == [
        "semantic_scholar_search_tool",
        "crossref_search_tool",
        "arxiv_search_tool",
        "wikipedia_search_tool",
        "duckduckgo_search_tool",
    ]
    upgraded = create_search_tool(Settings(tavily_api_key="tvly-test"))
    assert "tavily_search_tool" in upgraded.backend_names


def test_http_get_retries_then_raises(monkeypatch):
    from research_system.tools import _http_get

    calls = {"n": 0}

    def fake_urlopen(request, timeout):
        calls["n"] += 1
        raise urllib.error.URLError("connection reset")

    monkeypatch.setattr("research_system.tools.urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr("research_system.tools.time.sleep", lambda *_: None)
    with pytest.raises(ToolError, match="failed"):
        _http_get("https://en.wikipedia.org/w/api.php", timeout=1, retries=2)
    assert calls["n"] == 3


def test_openai_llm_requires_key():
    with pytest.raises(ValueError):
        OpenAICompatibleLLM(Settings(llm_provider="openai-compatible", llm_api_key=None))
