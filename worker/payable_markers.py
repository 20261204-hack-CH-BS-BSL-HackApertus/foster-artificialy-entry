"""Expose each currency observation from the deployed OCR scanner to native invoice review."""
from dataclasses import dataclass
from unicodedata import normalize

from currency_evidence import evidence


@dataclass(frozen=True)
class PayableMarker:
    code: str | None
    basis: str
    page: int
    line: int
    marker: str
    excerpt: str


def payable_markers(pages):
    """Preserve every source occurrence and its eligibility, including repeated observations."""
    markers = []
    for row in evidence(pages):
        if row.kind == "ambiguous" and row.can_interpret_franc:
            code, basis = "CHF", "franc_interpretation"
        elif row.kind == "supported":
            code, basis = row.code, "printed_marker"
        else:
            code, basis = row.code, row.kind
        markers.append(PayableMarker(code, basis, row.page, row.line, row.marker, row.excerpt))
    return markers


def _literal(text):
    return " ".join(normalize("NFKC", text).casefold().split())


def markers_for_quote(markers, *, page, line, quote):
    """Bind a complete printed marker to its source page and line, tolerating OCR typography."""
    value = _literal(quote) if isinstance(quote, str) else ""
    return [row for row in markers if value and row.page == page and row.line == line
            and _literal(row.marker) == value]
