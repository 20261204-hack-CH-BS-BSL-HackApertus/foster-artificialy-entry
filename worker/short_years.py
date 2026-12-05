"""Collect printed short dates and optional century alternatives for native model review."""
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
import re

from dates import DAY_FIRST, MONTH_FIRST, YEAR_LAST, _search_text, date_spans


# Reuse the long-date grammar, changing only the explicit final year. The synthetic
# expansion is passed to date_spans again for calendar, ordinal and ordering checks.
_GRAMMARS = [pattern.replace("[0-9]{4}", "['’]?[0-9]{2}") for pattern in (YEAR_LAST, DAY_FIRST, MONTH_FIRST)]
SHORT = re.compile(r"(?<![\w/#*-])(?<!\w\.)(?:" + "|".join(_GRAMMARS) + r")(?![\w/#*-]|\.\w)")
YEAR_LABEL = re.compile(
    r"(?<![\w/-])(?:fiscal year|financial year|tax year|calendar year|billing year|invoice year|year|"
    r"annee(?: fiscale| civile| comptable| de facturation)?|geschaftsjahr|steuerjahr|kalenderjahr|"
    r"rechnungsjahr|jahr|anno(?: fiscale| civile| contabile| di fatturazione)?|esercizio)"
    r"[ ]{0,5}[:=]?[ ]{0,5}(?P<year>[0-9]{4})(?![\w/.,-][\w/.,-]|[\w/-])"
)
TEMPORAL = re.compile(
    r"\b(?:date|dated|due|issued|expires|maturity|payable|payment date|billing period|fiscal year|"
    r"datum|rechnungsdatum|falligkeit|fallig|zahlbar|leistungszeitraum|echeance|emission|"
    r"periode|data|scadenza|emissione|periodo|jahr|annee|anno|year)\b"
)
NON_TEMPORAL = re.compile(
    r"\b(?:id|identifier|identifiant|identificativo|iban|uid|reference|referenz|rif(?:erimento)?|"
    r"num(?:ber|ero|mer)?|no|nr|nummer|rechnungsnummer|rechnungsnr|kundennummer|"
    r"postal|postcode|zip|plz|cap|amount|total|montant|betrag|importo|chf|eur|"
    r"sku|account|konto|compte|article|item)\b|(?:#|n[°º])"
)
MASK = re.compile(r"[*#?_]{2,}|[■█▪•●▓]{2,}|\bx{2,}\b|\b(?:redacted|masked|geschwarzt|masque|oscurato)\b")


@dataclass(frozen=True)
class ShortReading:
    value: str
    page: int
    line: int
    evidence: str
    anchor_page: int | None
    anchor_line: int | None
    year_basis: str
    source_start: int


@dataclass(frozen=True)
class PrintedSpan:
    page: int
    line: int
    raw: str
    context: str
    start: int


def _span(text, starts, page, begin, end):
    line = bisect_right(starts, begin)
    left = text[starts[line - 1]:begin].rsplit("|", 1)[-1].rsplit(";", 1)[-1][-80:]
    right = text[end:end + 28].split("\n", 1)[0].split("|", 1)[0].split(";", 1)[0]
    folded_left = _search_text(left)[0]
    # A directly preceding line can be a detached label, including "invoice number".
    if not left.strip() and line > 1:
        prior = text[starts[line - 2]:starts[line - 1]].strip()
        if len(prior) <= 70 and (prior.endswith(":") or not any(c.isdigit() for c in prior)):
            folded_left = _search_text(prior)[0]
            left = prior + "\n" + left
    positive = max((m.end() for m in TEMPORAL.finditer(folded_left)), default=-1)
    negative = max((m.end() for m in NON_TEMPORAL.finditer(folded_left)), default=-1)
    if negative > positive or MASK.search(folded_left[-32:] + " " + _search_text(right[:14])[0]):
        return None
    raw = text[begin:end]
    return PrintedSpan(page, line, raw, left[-58:] + raw + right[:24], begin)


def _observations(pages):
    anchors = defaultdict(lambda: defaultdict(list))
    short = []
    for page in pages:
        number, text = page["page"], page["text"]
        if type(number) is not int or number < 1 or page.get("method") != "ocr" or not isinstance(text, str):
            raise ValueError("Expected numbered OCR text.")
        starts, pos = [], 0
        for raw in text.splitlines(keepends=True):
            starts.append(pos)
            pos += len(raw)
        norm, offsets = _search_text(text)
        full_dates = {(begin, end, iso[:4]) for begin, end, iso in date_spans(text)}
        year_labels = {(offsets[m.start()][0], offsets[m.end() - 1][1], m["year"])
                       for m in YEAR_LABEL.finditer(norm) if int(m["year"]) > 0}
        for begin, end, year in sorted(full_dates | year_labels):
            ref = _span(text, starts, number, begin, end)
            if ref is not None:
                anchors[year[-2:]][year].append(ref)
        for m in SHORT.finditer(norm):
            literal = m.group()
            if literal.count("\n") > 1:
                continue
            begin, end = offsets[m.start()][0], offsets[m.end() - 1][1]
            ref = _span(text, starts, number, begin, end)
            if ref is not None:
                short.append((literal, ref))
    return anchors, short


def _distance(span, source):
    return (span.page != source.page, abs(span.page - source.page), abs(span.line - source.line),
            abs(span.start - source.start), span.page, span.line, span.start)


def _options(literal, year, all_orders):
    expanded = literal[:-2].rstrip("'’") + year
    if all_orders:
        match = SHORT.fullmatch(literal)
        if match["yl_year"]:
            # The slash grammar checks both roles, deduplicates equal components, and
            # rejects impossible dates. The evidence quoted to the model stays unchanged.
            expanded = f"{match['yl_first']}/{match['yl_second']}/{year}"
    return [iso for begin, end, iso in date_spans(expanded) if begin == 0 and end == len(expanded)]


def _context(ref, anchors, peers):
    """Prefer a dated full-year cue and a nearby printed short-date cue. Both are contextual."""
    nearby = []
    if anchors:
        nearby.append(min(anchors, key=lambda span: _distance(span, ref)))
    others = [span for span in peers if span.page == ref.page and span.start != ref.start
              and abs(span.line - ref.line) <= 5]
    if others:
        nearby.append(min(others, key=lambda span: _distance(span, ref)))
    return "".join(f"\nOther printed date, context only, p{s.page} l{s.line}: {s.context[:110]}"
                   for s in nearby)


def short_readings(pages, *, include_century_choices=False):
    """Return options, never a selected date.

    By default only a unique matching printed four-digit year can expand a literal.
    In model-choice mode, conflicting printed years all remain eligible. Without a
    matching anchor, 19YY and 20YY are explicitly identified as hypothetical readings.
    Each eligible numeric day/month order is calendar-validated. Group options by
    (page, source_start) before asking the model which interpretation the invoice supports.
    """
    anchors, observations = _observations(pages)
    peers = [span for _, span in observations]
    all_anchors = [span for by_year in anchors.values() for refs in by_year.values() for span in refs]
    result = []
    for literal, ref in observations:
        years = anchors.get(literal[-2:], {})
        if len(years) != 1 and not include_century_choices:
            continue
        if years:
            basis = "printed_anchor" if len(years) == 1 else "competing_anchors"
            year_options = sorted(years)
        else:
            basis = "century_interpretation"
            year_options = ["19" + literal[-2:], "20" + literal[-2:]]
        for year in year_options:
            refs = years.get(year, [])
            anchor = min(refs, key=lambda span: _distance(span, ref)) if refs else None
            evidence = f"Printed date at p{ref.page} l{ref.line}: {ref.context}"
            if anchor:
                evidence += f"\nPrinted full-year anchor at p{anchor.page} l{anchor.line}: {anchor.context}"
            else:
                evidence += f"\nHypothetical century reading {year}; the century is absent from the printed date."
            if include_century_choices:
                evidence += _context(ref, [s for s in all_anchors if s != anchor], peers)
            for iso in _options(literal, year, include_century_choices):
                result.append(ShortReading(iso, ref.page, ref.line, evidence,
                                           anchor.page if anchor else None, anchor.line if anchor else None,
                                           basis, ref.start))
    return result
