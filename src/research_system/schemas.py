"""Pydantic validation schemas for sources and tool inputs/outputs.

LangGraph state itself stays a ``TypedDict`` (that is what LangGraph
expects), but every source record that enters the state is validated
through :class:`SourceModel` first, and every research tool validates
its input through :class:`SearchInput` / :class:`DOIInput`. This
catches malformed API responses at the boundary instead of letting
them leak into the report as broken citations.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field, field_validator

_DOI_PATTERN = re.compile(r"^10\.\d{4,9}/\S+$")


def normalise_doi(raw: str | None) -> str:
    """Return a bare DOI (no ``https://doi.org/`` prefix), or ``""``."""
    doi = (raw or "").strip()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        if doi.lower().startswith(prefix):
            doi = doi[len(prefix):]
            break
    return doi.strip().rstrip(".")


def is_valid_doi(raw: str | None) -> bool:
    """True when ``raw`` looks like a syntactically valid DOI."""
    return bool(_DOI_PATTERN.match(normalise_doi(raw)))


class SourceModel(BaseModel):
    """One collected, citable source (validated form of state.Source)."""

    title: str = Field(min_length=1)
    url: str = ""
    snippet: str = ""
    source_type: str = "web"
    query: str = ""
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    published_date: str = ""
    doi: str = ""
    abstract: str = ""
    venue: str = ""
    # Filled by the reference-verification step after collection:
    # "verified" / "unverified" (metadata mismatch) / "unresolved"
    # (DOI did not resolve) / "not_checked" (no DOI, or beyond the
    # bounded verification count).
    verification_status: str = ""
    verification_detail: str = ""

    @field_validator("title", "url", "source_type", mode="before")
    @classmethod
    def _strip(cls, value: Any) -> Any:
        return value.strip() if isinstance(value, str) else value

    @field_validator("doi", mode="before")
    @classmethod
    def _clean_doi(cls, value: Any) -> str:
        return normalise_doi(value if isinstance(value, str) else "")

    @field_validator("authors", mode="before")
    @classmethod
    def _clean_authors(cls, value: Any) -> list[str]:
        if not value:
            return []
        if isinstance(value, str):
            return [value]
        return [str(a).strip() for a in value if str(a).strip()]

    def to_state_dict(self) -> dict[str, Any]:
        """Plain dict for LangGraph state (empty fields omitted)."""
        data = self.model_dump()
        return {
            key: value
            for key, value in data.items()
            if value not in ("", [], None)
        }


def validate_source(raw: dict[str, Any]) -> dict[str, Any]:
    """Validate one raw source dict; return the cleaned state dict.

    Raises ``pydantic.ValidationError`` when the record has no usable
    title — callers decide whether to skip or fail.
    """
    return SourceModel.model_validate(raw).to_state_dict()


class SearchInput(BaseModel):
    """Validated input shared by every search tool."""

    query: str = Field(min_length=1)
    max_results: int = Field(default=5, ge=1, le=25)

    @field_validator("query", mode="before")
    @classmethod
    def _strip_query(cls, value: Any) -> Any:
        return value.strip() if isinstance(value, str) else value


class DOIInput(BaseModel):
    """Validated DOI lookup input."""

    doi: str

    @field_validator("doi", mode="before")
    @classmethod
    def _clean(cls, value: Any) -> str:
        doi = normalise_doi(value if isinstance(value, str) else "")
        if not _DOI_PATTERN.match(doi):
            raise ValueError(f"Not a valid DOI: {value!r}")
        return doi


class ReferenceVerification(BaseModel):
    """Structured verdict returned by the reference verification tool."""

    doi: str
    verified: bool
    # "verified" | "unverified" (resolved but metadata mismatch) |
    # "unresolved" (DOI did not resolve / malformed).
    status: str = ""
    resolved_url: str = ""
    matched_title: str = ""
    matched_authors: list[str] = Field(default_factory=list)
    year: int | None = None
    detail: str = ""
