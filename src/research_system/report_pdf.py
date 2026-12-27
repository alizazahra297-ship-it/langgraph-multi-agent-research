"""Real PDF export of the Markdown research report (fpdf2).

The report is Markdown; this module renders it into a clean,
printable PDF: headings become larger bold text, bullets keep their
marker, links keep their URL, and emphasis markers are removed.
Characters outside the core PDF font's Latin-1 range are replaced
rather than crashing the export (documented limitation).
"""

from __future__ import annotations

import re


def _clean_line(line: str) -> str:
    """Strip Markdown emphasis/link syntax, keep readable text."""
    line = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\1 (\2)", line)
    line = line.replace("**", "").replace("__", "")
    line = re.sub(r"(?<!\w)\*([^*]+)\*(?!\w)", r"\1", line)
    line = line.replace("`", "")
    return line.strip()


def _latin1(text: str) -> str:
    """Encode safely for fpdf2 core fonts (replace unsupported chars)."""
    replacements = {"—": "-", "–": "-", "…": "...", "“": '"', "”": '"',
                    "‘": "'", "’": "'", "•": "-"}
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", "replace").decode("latin-1")


def markdown_to_pdf(markdown: str, *, title: str = "Research Report") -> bytes:
    """Render Markdown report text to PDF bytes."""
    try:
        from fpdf import FPDF
    except ImportError as exc:
        raise RuntimeError(
            "The `fpdf2` package is required for PDF export. "
            "Run `pip install -r requirements.txt`."
        ) from exc

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()
    pdf.set_title(_latin1(title))

    for raw_line in (markdown or "").splitlines():
        line = raw_line.rstrip()
        if not line.strip():
            pdf.ln(3)
            continue
        heading = re.match(r"^(#{1,3})\s+(.*)$", line)
        if heading:
            level = len(heading.group(1))
            pdf.set_font("helvetica", "B", {1: 17, 2: 14, 3: 12}[level])
            pdf.multi_cell(0, 8, _latin1(_clean_line(heading.group(2))),
                           new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1)
            continue
        bullet = re.match(r"^\s*[-*]\s+(.*)$", line)
        pdf.set_font("helvetica", "", 11)
        if bullet:
            pdf.set_x(pdf.l_margin + 6)
            pdf.multi_cell(0, 6, _latin1("- " + _clean_line(bullet.group(1))),
                           new_x="LMARGIN", new_y="NEXT")
        else:
            pdf.multi_cell(0, 6, _latin1(_clean_line(line)),
                           new_x="LMARGIN", new_y="NEXT")

    output = pdf.output()
    return bytes(output)
