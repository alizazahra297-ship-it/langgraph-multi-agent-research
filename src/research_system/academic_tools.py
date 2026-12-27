"""Academic research tools backed by official, free APIs.

Four tools, none of which need an API key:

* :class:`SemanticScholarSearchTool` — Semantic Scholar Graph API
  (``api.semanticscholar.org``). Unauthenticated use is rate-limited
  (roughly 100 requests / 5 minutes shared); an optional
  ``SEMANTIC_SCHOLAR_API_KEY`` raises the limit.
* :class:`CrossrefSearchTool` — Crossref REST API
  (``api.crossref.org``). No key; the "polite pool" asks for a
  contact User-Agent, which this project already sends.
* :class:`DOILookupTool` — resolves one DOI through Crossref
  metadata (title, authors, date, venue).
* :class:`ReferenceVerificationTool` — checks that a DOI resolves
  and that its registered title/authors match what a reference
  claims. Returns a structured verdict; never guesses.

Every tool validates input with Pydantic, returns validated source
dicts (title, authors, year/date, abstract, DOI, URL), applies
timeouts and bounded retries on transient HTTP errors (via the
shared ``_http_get`` helper), and raises :class:`ToolError` with the
real reason on failure. Sources are never invented: a record with
no usable title is dropped, and a failed lookup is reported as a
failure, not dressed up as a result.
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
import urllib.parse
from typing import Any

from pydantic import ValidationError

from .schemas import DOIInput, ReferenceVerification, SearchInput, validate_source
from .state import Source
from .tools import ToolError, _http_get, clean_text

logger = logging.getLogger(__name__)


def _get_json(url: str, *, timeout: float, service: str) -> dict[str, Any]:
    """GET JSON with retries; raise ToolError with the reason on failure."""
    raw = _http_get(url, timeout=timeout)
    try:
        data = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise ToolError(f"{service} returned an unreadable response: {exc}") from exc
    if not isinstance(data, dict):
        raise ToolError(f"{service} returned an unexpected response shape.")
    return data


def _validated(raw_sources: list[dict[str, Any]]) -> list[Source]:
    """Validate raw records through Pydantic, dropping unusable ones."""
    sources: list[Source] = []
    for raw in raw_sources:
        try:
            sources.append(validate_source(raw))  # type: ignore[arg-type]
        except ValidationError as exc:
            logger.warning("Dropping malformed source record %r: %s", raw, exc)
    return sources


def _year_from_date_parts(item: dict[str, Any]) -> tuple[int | None, str]:
    """Extract (year, ISO-ish date) from a Crossref date field."""
    for key in ("published", "published-print", "published-online", "issued", "created"):
        parts = ((item.get(key) or {}).get("date-parts") or [[]])[0]
        if parts and isinstance(parts[0], int):
            year = parts[0]
            date = "-".join(f"{int(p):02d}" if i else str(p) for i, p in enumerate(parts))
            return year, date
    return None, ""


def _crossref_record(item: dict[str, Any], query: str) -> dict[str, Any] | None:
    """Convert one Crossref work item into a raw source dict."""
    titles = item.get("title") or []
    title = clean_text(str(titles[0]) if titles else "", limit=300)
    if not title:
        return None
    authors = []
    for author in item.get("author") or []:
        name = " ".join(
            part for part in (author.get("given", ""), author.get("family", "")) if part
        ).strip() or str(author.get("name", "")).strip()
        if name:
            authors.append(name)
    year, date = _year_from_date_parts(item)
    doi = str(item.get("DOI") or "").strip()
    abstract = clean_text(str(item.get("abstract") or ""), limit=1200)
    venue = ""
    containers = item.get("container-title") or []
    if containers:
        venue = clean_text(str(containers[0]), limit=200)
    return {
        "title": title,
        "url": str(item.get("URL") or (f"https://doi.org/{doi}" if doi else "")),
        "snippet": abstract[:600],
        "abstract": abstract,
        "source_type": "crossref",
        "query": query,
        "authors": authors,
        "year": year,
        "published_date": date,
        "doi": doi,
        "venue": venue,
    }


class SemanticScholarSearchTool:
    """Academic paper search via the Semantic Scholar Graph API."""

    name = "semantic_scholar_search_tool"
    endpoint = "https://api.semanticscholar.org/graph/v1/paper/search"
    _fields = "title,authors,year,publicationDate,abstract,externalIds,url,venue"

    def __init__(self, timeout: float = 20.0, api_key: str | None = None) -> None:
        self._timeout = timeout
        self._api_key = api_key

    def search(self, query: str, max_results: int = 5) -> list[Source]:
        validated = SearchInput(query=query, max_results=max_results)
        params = urllib.parse.urlencode(
            {"query": validated.query, "limit": validated.max_results,
             "fields": self._fields}
        )
        # The shared helper sends our User-Agent; an API key (when the
        # user provides one) only raises the rate limit.
        data = _get_json(
            f"{self.endpoint}?{params}", timeout=self._timeout,
            service="Semantic Scholar",
        )
        return self.parse_results(data, validated.query)

    @staticmethod
    def parse_results(data: dict[str, Any], query: str) -> list[Source]:
        raw_sources: list[dict[str, Any]] = []
        for item in data.get("data") or []:
            title = clean_text(str(item.get("title") or ""), limit=300)
            if not title:
                continue
            authors = [
                str(a.get("name", "")).strip()
                for a in item.get("authors") or []
                if isinstance(a, dict) and str(a.get("name", "")).strip()
            ]
            external = item.get("externalIds") or {}
            doi = str(external.get("DOI") or "").strip()
            abstract = clean_text(str(item.get("abstract") or ""), limit=1200)
            url = str(item.get("url") or "").strip()
            if not url and doi:
                url = f"https://doi.org/{doi}"
            raw_sources.append(
                {
                    "title": title,
                    "url": url,
                    "snippet": abstract[:600],
                    "abstract": abstract,
                    "source_type": "semantic_scholar",
                    "query": query,
                    "authors": authors,
                    "year": item.get("year") if isinstance(item.get("year"), int) else None,
                    "published_date": str(item.get("publicationDate") or ""),
                    "doi": doi,
                    "venue": clean_text(str(item.get("venue") or ""), limit=200),
                }
            )
        return _validated(raw_sources)


class CrossrefSearchTool:
    """Scholarly works search via the Crossref REST API."""

    name = "crossref_search_tool"
    endpoint = "https://api.crossref.org/works"

    def __init__(self, timeout: float = 20.0) -> None:
        self._timeout = timeout

    def search(self, query: str, max_results: int = 5) -> list[Source]:
        validated = SearchInput(query=query, max_results=max_results)
        params = urllib.parse.urlencode(
            {
                "query.bibliographic": validated.query,
                "rows": validated.max_results,
                "select": "DOI,title,author,published,issued,abstract,URL,container-title",
            }
        )
        data = _get_json(
            f"{self.endpoint}?{params}", timeout=self._timeout, service="Crossref"
        )
        return self.parse_results(data, validated.query)

    @staticmethod
    def parse_results(data: dict[str, Any], query: str) -> list[Source]:
        items = ((data.get("message") or {}).get("items")) or []
        raw = [r for item in items if (r := _crossref_record(item, query))]
        return _validated(raw)


class DOILookupTool:
    """Resolve a single DOI to its registered metadata via Crossref."""

    name = "doi_lookup_tool"
    endpoint = "https://api.crossref.org/works"

    def __init__(self, timeout: float = 20.0) -> None:
        self._timeout = timeout

    def lookup(self, doi: str) -> Source:
        """Return the source record for ``doi`` or raise ToolError.

        Crossref is tried first; DOIs registered elsewhere (for
        example arXiv/DataCite DOIs) fall back to doi.org content
        negotiation, which returns CSL-JSON metadata for any DOI.
        """
        validated = DOIInput(doi=doi)  # ValueError on a malformed DOI
        url = f"{self.endpoint}/{urllib.parse.quote(validated.doi, safe='')}"
        try:
            data = _get_json(
                url, timeout=self._timeout, service="Crossref DOI lookup"
            )
            record = _crossref_record(data.get("message") or {}, query=validated.doi)
        except ToolError as crossref_error:
            try:
                record = self._lookup_via_doi_org(validated.doi)
            except ToolError as doi_error:
                raise ToolError(
                    f"DOI {validated.doi} could not be resolved. "
                    f"Crossref: {crossref_error} doi.org: {doi_error}"
                ) from doi_error
        if record is None:
            raise ToolError(f"DOI {validated.doi} resolved but has no usable metadata.")
        sources = _validated([record])
        if not sources:
            raise ToolError(f"DOI {validated.doi} metadata failed validation.")
        return sources[0]

    def _lookup_via_doi_org(self, doi: str) -> dict[str, Any] | None:
        """CSL-JSON metadata from doi.org (works for any registrar)."""
        raw = _http_get(
            f"https://doi.org/{urllib.parse.quote(doi, safe='/')}",
            timeout=self._timeout,
            headers={"Accept": "application/vnd.citationstyles.csl+json"},
        )
        try:
            item = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            raise ToolError(f"doi.org returned an unreadable response: {exc}") from exc
        if not isinstance(item, dict):
            return None
        # CSL-JSON uses the same field names Crossref uses, except the
        # title is a plain string instead of a one-item list.
        if isinstance(item.get("title"), str):
            item = {**item, "title": [item["title"]]}
        record = _crossref_record(item, query=doi)
        if record is not None:
            record["source_type"] = "doi"
            record["url"] = f"https://doi.org/{doi}"
        return record

    # SearchTool-shaped adapter so it can join a composite if wanted.
    def search(self, query: str, max_results: int = 5) -> list[Source]:
        return [self.lookup(query)]


def _normalize_name_text(text: str) -> str:
    """Lowercase, strip accents/punctuation, collapse whitespace."""
    decomposed = unicodedata.normalize("NFKD", text or "")
    ascii_text = "".join(c for c in decomposed if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", ascii_text.lower())).strip()


def _split_author_name(name: str) -> tuple[list[str], list[str]]:
    """Split a name into (given-name tokens, surname tokens), normalized.

    Handles both "Given Surname" and "Surname, Given" forms. A
    single-token name is treated as a surname with no given name.
    """
    raw = name or ""
    if "," in raw:
        surname_part, _, given_part = raw.partition(",")
        return (
            _normalize_name_text(given_part).split(),
            _normalize_name_text(surname_part).split(),
        )
    tokens = _normalize_name_text(raw).split()
    if len(tokens) <= 1:
        return [], tokens
    return tokens[:-1], tokens[-1:]


def _given_tokens_compatible(expected: list[str], registered: list[str]) -> bool:
    """True when given-name tokens agree, allowing initials/subsets.

    Every token of the shorter list must match a distinct token of
    the longer list, where a match is exact equality or a
    single-letter initial matching the other token's first letter.
    So "M." matches "Muhtahir", and "Muhtahir" matches "M. O.",
    but "John" does not match "Jane".
    """
    if not expected or not registered:
        return True  # surname-only comparison
    shorter, longer = sorted((expected, registered), key=len)
    remaining = list(longer)
    for token in shorter:
        for candidate in list(remaining):
            if (
                token == candidate
                or (len(token) == 1 and candidate.startswith(token))
                or (len(candidate) == 1 and token.startswith(candidate))
            ):
                remaining.remove(candidate)
                break
        else:
            return False
    return True


def author_names_match(expected: str, registered: str) -> bool:
    """True when two author name spellings plausibly denote one person.

    Surnames must match exactly (after normalization); given names
    must be compatible, treating initials as matching the full
    first name they abbreviate. Different surnames, or conflicting
    full given names, are genuine mismatches.
    """
    expected_given, expected_surname = _split_author_name(expected)
    registered_given, registered_surname = _split_author_name(registered)
    if not expected_surname or not registered_surname:
        return False
    # Multi-token surnames match when one is a subset of the other;
    # otherwise the final surname token must agree.
    surname_ok = (
        set(expected_surname) <= set(registered_surname)
        or set(registered_surname) <= set(expected_surname)
    )
    if not surname_ok:
        return False
    return _given_tokens_compatible(expected_given, registered_given)


class ReferenceVerificationTool:
    """Verify that a DOI reference is real and matches its claims."""

    name = "reference_verification_tool"

    def __init__(self, lookup_tool: DOILookupTool | None = None) -> None:
        self._lookup = lookup_tool or DOILookupTool()

    def verify(
        self,
        doi: str,
        *,
        expected_title: str = "",
        expected_author: str = "",
    ) -> ReferenceVerification:
        """Check ``doi`` against optional expected title/author.

        ``verified`` is True only when the DOI resolves through
        Crossref AND any supplied expectation matches the registered
        metadata. Title comparison ignores case/punctuation; author
        comparison requires the same surname with compatible given
        names, so initials ("M. Oloyede") match full names
        ("Muhtahir O. Oloyede") while different people still flag as
        a mismatch. A DOI that does not resolve is reported as not
        verified with the reason — never as a pass.
        """
        try:
            validated = DOIInput(doi=doi)
        except ValueError as exc:
            return ReferenceVerification(
                doi=str(doi), verified=False, status="unresolved",
                detail=str(exc),
            )
        try:
            source = self._lookup.lookup(validated.doi)
        except ToolError as exc:
            return ReferenceVerification(
                doi=validated.doi,
                verified=False,
                status="unresolved",
                detail=f"DOI did not resolve: {exc}",
            )

        problems: list[str] = []
        title = str(source.get("title", ""))
        authors = list(source.get("authors") or [])  # type: ignore[arg-type]
        if expected_title and (
            _normalize_name_text(expected_title)
            not in _normalize_name_text(title)
        ):
            problems.append(
                f"title mismatch: registered title is {title!r}"
            )
        if expected_author and not any(
            author_names_match(expected_author, a) for a in authors
        ):
            problems.append(
                f"author mismatch: registered authors are {authors}"
            )
        return ReferenceVerification(
            doi=validated.doi,
            verified=not problems,
            status="verified" if not problems else "unverified",
            resolved_url=str(source.get("url", "")),
            matched_title=title,
            matched_authors=authors,
            year=source.get("year"),  # type: ignore[arg-type]
            detail="; ".join(problems) if problems else "DOI resolves and metadata matches.",
        )
