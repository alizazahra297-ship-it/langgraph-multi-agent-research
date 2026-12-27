"""Real source-collection tools used by the Research Agent.

Default source collection needs **no API key** and combines three
real, free sources:

* :class:`DuckDuckGoSearchTool` — general web search via the ``ddgs``
  package.
* :class:`WikipediaSearchTool` — encyclopaedic background via the
  official Wikipedia API.
* :class:`ArxivSearchTool` — academic papers via the official arXiv
  API.

:class:`CompositeSearchTool` runs them together, de-duplicates by URL,
and returns real sources with real URLs for citation. If a
``TAVILY_API_KEY`` is configured, :class:`TavilySearchTool` replaces
DuckDuckGo as the general web backend (optional upgrade); Wikipedia
and arXiv are still included.

There are no placeholder/demo sources anywhere in this module: if
every backend fails or returns nothing usable, a :class:`ToolError`
with the underlying reasons is raised so the failure is visible
instead of being papered over with invented references.
"""

from __future__ import annotations

import html
import json
import concurrent.futures
import logging
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any, Protocol

from .config import Settings
from .state import Source, merge_sources

logger = logging.getLogger(__name__)

_USER_AGENT = (
    "LangGraphMultiAgentResearch/1.0 "
    "(student research project; contact via project repository)"
)
_RETRYABLE_HTTP = {429, 500, 502, 503, 504}


class ToolError(RuntimeError):
    """Raised when source collection fails or finds nothing usable."""


class SearchTool(Protocol):
    """Interface implemented by every source-collection tool."""

    name: str

    def search(self, query: str, max_results: int = 5) -> list[Source]:
        """Return real source records relevant to ``query``."""
        ...


# ---------------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------------

def clean_text(text: str, limit: int = 600) -> str:
    """Strip HTML tags, collapse whitespace, truncate long snippets."""
    without_tags = re.sub(r"<[^>]+>", " ", text or "")
    cleaned = re.sub(r"\s+", " ", html.unescape(without_tags)).strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 1].rstrip() + "…"


def compact_sources_for_prompt(
    sources: list[Source], *, abstract_limit: int = 700
) -> list[dict[str, Any]]:
    """Trim source records before they enter an LLM prompt.

    Collected records carry both a snippet and (for academic
    sources) a long abstract; sending both in full wastes context
    on a small local model. The prompt copy keeps the identifying
    metadata plus one bounded text field (abstract preferred).
    The full records stay untouched in the workflow state, UI,
    and references.
    """
    compact: list[dict[str, Any]] = []
    for source in sources:
        text = str(source.get("abstract") or source.get("snippet") or "")
        compact.append(
            {
                "title": source.get("title", ""),
                "authors": (source.get("authors") or [])[:3],
                "year": source.get("year"),
                "doi": source.get("doi", ""),
                "url": source.get("url", ""),
                "source_type": source.get("source_type", ""),
                "text": clean_text(text, limit=abstract_limit),
            }
        )
    return compact


def dedupe_sources(sources: list[Source]) -> list[Source]:
    """Remove duplicate sources, keeping the first occurrence."""
    return merge_sources([], sources)


def format_citations(sources: list[Source]) -> str:
    """Render sources as a numbered Markdown reference list.

    Includes authors, year and DOI when the collecting tool found
    them, so academic references look like academic references.
    """
    if not sources:
        return "No references were collected."
    lines = []
    for index, source in enumerate(sources, start=1):
        title = source.get("title") or "Untitled source"
        url = source.get("url") or ""
        authors = source.get("authors") or []
        author_text = ""
        if authors:
            author_text = ", ".join(authors[:3])
            if len(authors) > 3:
                author_text += " et al."
            author_text += ". "
        year_text = f"({source['year']}). " if source.get("year") else ""
        doi_text = f" DOI: {source['doi']}." if source.get("doi") else ""
        verification = {
            "verified": " [DOI verified]",
            "unverified": " [DOI metadata mismatch]",
            "unresolved": " [DOI unresolved]",
        }.get(str(source.get("verification_status") or ""), "")
        line = f"{index}. {author_text}{year_text}{title}.{doi_text}{verification}"
        if url:
            line += f" {url}"
        lines.append(line)
    return "\n".join(lines)


def _is_real_url(url: str) -> bool:
    """True for absolute http(s) URLs usable as citations.

    Filters out relative redirect paths and other non-citable values
    some search backends occasionally return.
    """
    parsed = urllib.parse.urlparse(url or "")
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def _http_get(url: str, *, timeout: float, retries: int = 2,
              headers: dict[str, str] | None = None) -> bytes:
    """GET ``url`` with a proper User-Agent and bounded retries.

    Retries transient failures (timeouts, HTTP 429/5xx) with a short
    backoff; raises :class:`ToolError` with the reason otherwise.
    """
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        request = urllib.request.Request(
            url, headers={"User-Agent": _USER_AGENT, **(headers or {})}
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code not in _RETRYABLE_HTTP:
                break
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
        if attempt < retries:
            time.sleep(0.5 * (attempt + 1))
    host = urllib.parse.urlparse(url).netloc
    raise ToolError(f"Request to {host} failed: {last_error}")


# ---------------------------------------------------------------------------
# DuckDuckGo (general web search, no key)
# ---------------------------------------------------------------------------

class DuckDuckGoSearchTool:
    """General web search via DuckDuckGo (``ddgs`` package, no key)."""

    name = "duckduckgo_search_tool"

    def __init__(self, timeout: float = 15.0, retries: int = 0) -> None:
        self._timeout = timeout
        self._retries = retries

    def search(self, query: str, max_results: int = 5) -> list[Source]:
        try:
            from ddgs import DDGS
        except ImportError as exc:
            raise ToolError(
                "The `ddgs` package is not installed. Run "
                "`pip install -r requirements.txt`."
            ) from exc

        last_error: Exception | None = None
        for attempt in range(self._retries + 1):
            try:
                results = DDGS(timeout=self._timeout).text(
                    query, max_results=max(1, max_results)
                )
                return self.parse_results(results or [], query)
            except Exception as exc:  # ddgs raises its own exception types
                last_error = exc
                logger.warning(
                    "DuckDuckGo search attempt %d failed: %s", attempt + 1, exc
                )
                if attempt < self._retries:
                    time.sleep(1.0)
        raise ToolError(f"DuckDuckGo search failed: {last_error}")

    @staticmethod
    def parse_results(results: list[dict[str, Any]], query: str) -> list[Source]:
        """Convert ``ddgs`` result dicts into source records.

        Only results with real, citable URLs are kept.
        """
        sources: list[Source] = []
        for item in results:
            url = str(item.get("href") or item.get("url") or "").strip()
            title = clean_text(str(item.get("title", "")), limit=200)
            if not _is_real_url(url) or not title:
                continue
            sources.append(
                Source(
                    title=title,
                    url=url,
                    snippet=clean_text(str(item.get("body", ""))),
                    source_type="web",
                    query=query,
                )
            )
        return sources


# ---------------------------------------------------------------------------
# Wikipedia (official API, no key)
# ---------------------------------------------------------------------------

class WikipediaSearchTool:
    """Encyclopaedic background sources via the Wikipedia API."""

    name = "wikipedia_search_tool"
    endpoint = "https://en.wikipedia.org/w/api.php"

    def __init__(self, timeout: float = 15.0) -> None:
        self._timeout = timeout

    def search(self, query: str, max_results: int = 5) -> list[Source]:
        params = urllib.parse.urlencode(
            {
                "action": "query",
                "list": "search",
                "srsearch": query,
                "format": "json",
                "srlimit": max(1, max_results),
            }
        )
        raw = _http_get(f"{self.endpoint}?{params}", timeout=self._timeout)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            raise ToolError(
                f"Wikipedia returned an unreadable response: {exc}"
            ) from exc
        return self.parse_results(data, query)

    @staticmethod
    def parse_results(data: dict[str, Any], query: str) -> list[Source]:
        """Convert a Wikipedia search response into source records."""
        sources: list[Source] = []
        for item in (data.get("query") or {}).get("search") or []:
            title = clean_text(str(item.get("title", "")), limit=200)
            if not title:
                continue
            slug = urllib.parse.quote(title.replace(" ", "_"))
            sources.append(
                Source(
                    title=f"{title} — Wikipedia",
                    url=f"https://en.wikipedia.org/wiki/{slug}",
                    snippet=clean_text(str(item.get("snippet", ""))),
                    source_type="wikipedia",
                    query=query,
                )
            )
        return sources


# ---------------------------------------------------------------------------
# arXiv (official API, no key)
# ---------------------------------------------------------------------------

class ArxivSearchTool:
    """Academic paper sources via the arXiv API."""

    name = "arxiv_search_tool"
    endpoint = "https://export.arxiv.org/api/query"
    _ATOM = "{http://www.w3.org/2005/Atom}"

    def __init__(self, timeout: float = 30.0) -> None:
        self._timeout = timeout

    def search(self, query: str, max_results: int = 5) -> list[Source]:
        params = urllib.parse.urlencode(
            {
                "search_query": f"all:{query}",
                "start": 0,
                "max_results": max(1, max_results),
                "sortBy": "relevance",
            }
        )
        raw = _http_get(f"{self.endpoint}?{params}", timeout=self._timeout)
        return self.parse_results(raw, query)

    @classmethod
    def parse_results(cls, raw: bytes, query: str) -> list[Source]:
        """Convert an arXiv Atom feed into source records."""
        try:
            feed = ET.fromstring(raw)
        except ET.ParseError as exc:
            raise ToolError(
                f"arXiv returned an unreadable response: {exc}"
            ) from exc
        sources: list[Source] = []
        arxiv_ns = "{http://arxiv.org/schemas/atom}"
        for entry in feed.findall(f"{cls._ATOM}entry"):
            title = clean_text(entry.findtext(f"{cls._ATOM}title") or "", limit=300)
            url = (entry.findtext(f"{cls._ATOM}id") or "").strip()
            summary = clean_text(
                entry.findtext(f"{cls._ATOM}summary") or "", limit=1200
            )
            if not title or not _is_real_url(url):
                continue
            authors = [
                clean_text(name.text or "", limit=120)
                for author in entry.findall(f"{cls._ATOM}author")
                if (name := author.find(f"{cls._ATOM}name")) is not None
                and (name.text or "").strip()
            ]
            published = (entry.findtext(f"{cls._ATOM}published") or "").strip()
            year = int(published[:4]) if published[:4].isdigit() else None
            doi = (entry.findtext(f"{arxiv_ns}doi") or "").strip()
            record: dict[str, Any] = {
                "title": f"{title} (arXiv)",
                "url": url,
                "snippet": summary[:600],
                "abstract": summary,
                "source_type": "arxiv",
                "query": query,
                "authors": authors,
                "published_date": published[:10],
                "doi": doi,
                "venue": "arXiv",
            }
            if year is not None:
                record["year"] = year
            sources.append(record)  # type: ignore[arg-type]
        return sources


# ---------------------------------------------------------------------------
# Tavily (optional upgrade, needs a free API key)
# ---------------------------------------------------------------------------

class TavilySearchTool:
    """Live web search through Tavily's public search API."""

    name = "tavily_search_tool"
    endpoint = "https://api.tavily.com/search"

    def __init__(self, api_key: str, timeout: float = 20.0) -> None:
        if not api_key:
            raise ValueError("A Tavily API key is required.")
        self._api_key = api_key
        self._timeout = timeout

    def search(self, query: str, max_results: int = 5) -> list[Source]:
        payload = json.dumps(
            {
                "api_key": self._api_key,
                "query": query,
                "max_results": max(1, max_results),
                "search_depth": "basic",
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            self.endpoint,
            data=payload,
            headers={"Content-Type": "application/json", "User-Agent": _USER_AGENT},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise ToolError(f"Tavily search failed: {exc}") from exc
        return self.parse_results(data, query)

    @staticmethod
    def parse_results(data: dict[str, Any], query: str) -> list[Source]:
        """Convert a Tavily API response into source records."""
        sources: list[Source] = []
        for item in data.get("results", []) or []:
            title = clean_text(str(item.get("title", "")), limit=200)
            url = str(item.get("url", "")).strip()
            if not title or not _is_real_url(url):
                continue
            sources.append(
                Source(
                    title=title,
                    url=url,
                    snippet=clean_text(str(item.get("content", ""))),
                    source_type="web",
                    query=query,
                )
            )
        return sources


# ---------------------------------------------------------------------------
# Composite: real sources from several backends, honest failure
# ---------------------------------------------------------------------------

class CompositeSearchTool:
    """Collect real sources from multiple backends.

    Each backend is asked for a share of the results. A backend that
    fails (timeout, rate limit, empty response) is logged and noted,
    and the remaining backends still contribute. Only when *no*
    backend returns a usable source is :class:`ToolError` raised,
    with every backend's reason included — sources are never invented.
    """

    name = "composite_search_tool"

    def __init__(
        self, backends: list[tuple[SearchTool, int]], max_wait: float = 45.0
    ) -> None:
        """``backends``: (tool, max results to request from it) pairs.

        ``max_wait`` bounds the total collection time in seconds.
        """
        if not backends:
            raise ValueError("CompositeSearchTool needs at least one backend.")
        self._backends = backends
        self._max_wait = max_wait

    @property
    def backend_names(self) -> list[str]:
        return [tool.name for tool, _ in self._backends]

    def search(self, query: str, max_results: int = 5) -> list[Source]:
        # Backends run concurrently with a bounded overall wait, so a
        # single slow/rate-limited backend can never hang the run.
        results: dict[int, list[Source]] = {}
        problems: list[str] = []
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=len(self._backends)
        ) as pool:
            futures = {
                pool.submit(tool.search, query, share): (index, tool)
                for index, (tool, share) in enumerate(self._backends)
            }
            try:
                completed = concurrent.futures.as_completed(
                    futures, timeout=self._max_wait
                )
                for future in completed:
                    index, tool = futures[future]
                    try:
                        found = future.result()
                    except ToolError as exc:
                        problems.append(f"{tool.name}: {exc}")
                        logger.warning("Search backend %s failed: %s", tool.name, exc)
                        continue
                    if not found:
                        problems.append(f"{tool.name}: no usable results")
                        continue
                    logger.info("%s returned %d source(s)", tool.name, len(found))
                    results[index] = found
            except concurrent.futures.TimeoutError:
                for future, (index, tool) in futures.items():
                    if not future.done():
                        problems.append(f"{tool.name}: timed out")
                        logger.warning("Search backend %s timed out", tool.name)

        collected = [
            source
            for index in sorted(results)
            for source in results[index]
        ]
        sources = dedupe_sources(collected)[: max(1, max_results)]
        if not sources:
            raise ToolError(
                "Could not collect any real sources for this topic. "
                "Check your internet connection and try again. "
                "Backend details: " + "; ".join(problems)
            )
        if problems:
            logger.warning(
                "Some search backends had problems: %s", "; ".join(problems)
            )
        return sources


def create_search_tool(settings: Settings) -> SearchTool:
    """Build the default real-source collector.

    Academic backends (Semantic Scholar, Crossref, arXiv) come first
    so reports cite real papers with authors/DOI where available,
    then Wikipedia background and general web search. None of these
    need a key; a configured Tavily key upgrades the general-web
    backend from DuckDuckGo to Tavily.
    """
    # Imported here to avoid a circular import (academic_tools uses
    # the shared HTTP helper from this module).
    from .academic_tools import CrossrefSearchTool, SemanticScholarSearchTool

    web_tool: SearchTool
    if settings.web_search_enabled and settings.tavily_api_key:
        web_tool = TavilySearchTool(settings.tavily_api_key)
    else:
        web_tool = DuckDuckGoSearchTool()
    return CompositeSearchTool(
        [
            (SemanticScholarSearchTool(api_key=settings.semantic_scholar_api_key), 3),
            (CrossrefSearchTool(), 3),
            (ArxivSearchTool(), 2),
            (WikipediaSearchTool(), 2),
            (web_tool, 3),
        ],
        max_wait=60.0,
    )
