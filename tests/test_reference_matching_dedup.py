"""Regression tests from the 27 Dec 2026 real laptop run.

The friend's run showed DOI "metadata mismatch" false positives
caused by initials vs full first names, and two near-duplicate
references for the same work under slightly different DOIs.
"""

import json

from research_system import academic_tools
from research_system.academic_tools import (
    ReferenceVerificationTool,
    author_names_match,
)
from research_system.state import merge_sources
from research_system.tools import dedupe_sources


def _mock_crossref(monkeypatch, *, title, authors):
    payload = {
        "message": {
            "title": [title],
            "author": [
                {"given": name.rsplit(" ", 1)[0], "family": name.rsplit(" ", 1)[-1]}
                for name in authors
            ],
            "DOI": "10.1109/SAMYRAD69721.2026.11801994",
            "URL": "https://doi.org/10.1109/SAMYRAD69721.2026.11801994",
            "published": {"date-parts": [[2026]]},
        }
    }

    def fake_http_get(url, *, timeout, retries=2, headers=None):
        return json.dumps(payload).encode("utf-8")

    monkeypatch.setattr(academic_tools, "_http_get", fake_http_get)


# ---------------------------------------------------------------------------
# Author-name matching
# ---------------------------------------------------------------------------

def test_initials_match_full_first_names():
    # Exact case from the screenshots.
    assert author_names_match("M. Oloyede", "Muhtahir O. Oloyede")
    assert author_names_match("K. Okoye", "Kingsley Okoye")
    assert author_names_match(
        "Kikelomo S. Omotosho", "Kikelomo S. Omotosho"
    )
    # And the reverse direction (full vs initials).
    assert author_names_match("Muhtahir Oloyede", "M. O. Oloyede")
    # Surname-only and "Surname, Given" forms.
    assert author_names_match("Oloyede", "Muhtahir O. Oloyede")
    assert author_names_match("Oloyede, M.", "Muhtahir O. Oloyede")


def test_different_authors_still_mismatch():
    assert not author_names_match("M. Oloyede", "Kingsley Okoye")
    assert not author_names_match("John Smith", "Jane Smith")
    assert not author_names_match("Sara Malik", "Sara Ahmed")
    assert not author_names_match("", "Sara Malik")


def test_verification_initials_vs_full_names_is_verified(monkeypatch):
    _mock_crossref(
        monkeypatch,
        title=(
            "A Review of Agentic AI Systems in Higher Education: "
            "Applications, Architecture, and Challenges"
        ),
        authors=["Muhtahir O. Oloyede", "Kikelomo S. Omotosho",
                 "Kingsley Okoye"],
    )
    verdict = ReferenceVerificationTool().verify(
        "10.1109/SAMYRAD69721.2026.11801994",
        expected_title=(
            "A Review of Agentic AI Systems in Higher Education: "
            "Applications, Architecture, and Challenges"
        ),
        expected_author="M. Oloyede",
    )
    assert verdict.verified is True
    assert verdict.status == "verified"


def test_verification_different_author_still_flagged(monkeypatch):
    _mock_crossref(
        monkeypatch,
        title="A Review of Agentic AI Systems in Higher Education",
        authors=["Muhtahir O. Oloyede"],
    )
    verdict = ReferenceVerificationTool().verify(
        "10.1109/SAMYRAD69721.2026.11801994",
        expected_title="A Review of Agentic AI Systems in Higher Education",
        expected_author="John Smith",
    )
    assert verdict.verified is False
    assert "author mismatch" in verdict.detail


def test_verification_title_mismatch_still_flagged(monkeypatch):
    _mock_crossref(
        monkeypatch,
        title="A Review of Agentic AI Systems in Higher Education",
        authors=["Muhtahir O. Oloyede"],
    )
    verdict = ReferenceVerificationTool().verify(
        "10.1109/SAMYRAD69721.2026.11801994",
        expected_title="Something Completely Different",
        expected_author="M. Oloyede",
    )
    assert verdict.verified is False
    assert "title mismatch" in verdict.detail
    assert "author mismatch" not in verdict.detail


# ---------------------------------------------------------------------------
# Near-duplicate de-duplication
# ---------------------------------------------------------------------------

_NIST_TITLE = (
    "Control Overlays for Securing AI Systems: "
    "Using Agentic AI—Single Agent and Multi-Agent"
)


def _nist(doi, **extra):
    return {
        "title": _NIST_TITLE,
        "authors": ["Vicky Pillitteri"],
        "year": 2026,
        "doi": doi,
        "url": f"https://doi.org/{doi}",
        **extra,
    }


def test_near_duplicates_merge_keeping_shorter_doi():
    sources = [
        _nist("10.6028/nist.ir.8605d", verification_status="verified"),
        _nist("10.6028/nist.ir.8605d.ipd", verification_status="verified"),
    ]
    unique = dedupe_sources(sources)
    assert len(unique) == 1
    assert unique[0]["doi"] == "10.6028/nist.ir.8605d"


def test_near_duplicates_merge_regardless_of_order():
    sources = [
        _nist("10.6028/nist.ir.8605d.ipd"),
        _nist("10.6028/nist.ir.8605d"),
    ]
    unique = dedupe_sources(sources)
    assert len(unique) == 1
    assert unique[0]["doi"] == "10.6028/nist.ir.8605d"


def test_near_duplicate_prefers_verified_record():
    sources = [
        _nist("10.6028/nist.ir.8605d"),
        _nist(
            "10.6028/nist.ir.8605d.ipd",
            verification_status="verified",
            verification_detail="DOI resolves and metadata matches.",
        ),
    ]
    unique = dedupe_sources(sources)
    assert len(unique) == 1
    assert unique[0]["verification_status"] == "verified"


def test_similar_titles_are_not_merged():
    sources = [
        {
            "title": "Agentic AI Systems in Higher Education",
            "authors": ["M. Oloyede"],
            "year": 2026,
            "doi": "10.1000/a.1",
            "url": "https://doi.org/10.1000/a.1",
        },
        {
            # Similar but not identical title: a distinct paper.
            "title": "Agentic AI Systems in Higher Education: A Survey",
            "authors": ["M. Oloyede"],
            "year": 2026,
            "doi": "10.1000/a.2",
            "url": "https://doi.org/10.1000/a.2",
        },
        {
            # Same title but different year: not merged either.
            "title": "Agentic AI Systems in Higher Education",
            "authors": ["M. Oloyede"],
            "year": 2024,
            "doi": "10.1000/a.3",
            "url": "https://doi.org/10.1000/a.3",
        },
        {
            # Same title/year but different first author: kept.
            "title": "Agentic AI Systems in Higher Education",
            "authors": ["J. Smith"],
            "year": 2026,
            "doi": "10.1000/a.4",
            "url": "https://doi.org/10.1000/a.4",
        },
    ]
    assert len(dedupe_sources(sources)) == 4


def test_merge_sources_near_duplicate_across_batches():
    existing = [_nist("10.6028/nist.ir.8605d.ipd")]
    merged = merge_sources(existing, [_nist("10.6028/nist.ir.8605d")])
    assert len(merged) == 1
    assert merged[0]["doi"] == "10.6028/nist.ir.8605d"
