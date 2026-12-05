"""Attach exact OCR spans and nearby invoice text to the existing calendar readings."""
from bisect import bisect_right
from dataclasses import dataclass

from dates import date_spans
from short_years import _distance, _observations, short_readings


@dataclass(frozen=True)
class DateOption:
    value: str
    page: int
    line: int
    source_start: int
    literal: str
    excerpt: str
    year_basis: str
    anchor_page: int | None
    anchor_line: int | None
    anchor_excerpt: str | None = None


def _option(text, starts, number, start, end, value, basis, anchor_page=None,
            anchor_line=None, anchor_excerpt=None):
    line = bisect_right(starts, start)
    last_line = bisect_right(starts, end - 1)
    # Quote one contiguous passage, bounded by adjacent lines and distances from the literal.
    left = max(starts[max(0, line - 2)], start - 150)
    right = min(starts[min(len(starts) - 1, last_line + 1)], end + 150)
    return DateOption(value, number, line, start, text[start:end], text[left:right],
                      basis, anchor_page, anchor_line, anchor_excerpt)


def _anchor_excerpt(anchors, locations, source, row):
    if row.anchor_page is None:
        return None
    year = row.value[:4]
    # Use the same physical anchor as the short reader, including its proximity rule when
    # several appearances of this year share a line. Quote the original dated/labelled span.
    candidates = [ref for ref in anchors[year[-2:]][year]
                  if (ref.page, ref.line) == (row.anchor_page, row.anchor_line)]
    anchor = min(candidates, key=lambda ref: _distance(ref, source))
    text, starts = locations[anchor.page]
    end = anchor.start + len(anchor.raw)
    last_line = bisect_right(starts, end - 1)
    lo = max(starts[anchor.line - 1], anchor.start - 85)
    hi = min(starts[last_line], end + 65)
    return text[lo:hi].rstrip("\r\n")


def date_options(pages):
    """Return distinct (page, source offset, ISO reading) options with their printed evidence."""
    pages = list(pages)
    short_rows = short_readings(pages, include_century_choices=True)
    options, locations = {}, {}
    for page in pages:
        text, number = page["text"], page["page"]
        starts = [0]
        for line in text.splitlines(keepends=True):
            starts.append(starts[-1] + len(line))
        locations[number] = text, starts
        for start, end, value in date_spans(text):
            options.setdefault((number, start, value), _option(
                text, starts, number, start, end, value, "printed_full_date"))
    if short_rows:
        # The deployed scanner maps its normalized grammar matches to exact original OCR slices.
        anchors, observations = _observations(pages)
        sources = {(ref.page, ref.start): ref for _, ref in observations}
        for row in short_rows:
            source = sources[row.page, row.source_start]
            text, starts = locations[row.page]
            options.setdefault((row.page, row.source_start, row.value), _option(
                text, starts, row.page, source.start, source.start + len(source.raw),
                row.value, row.year_basis, row.anchor_page, row.anchor_line,
                _anchor_excerpt(anchors, locations, source, row)))
    return tuple(sorted(options.values(), key=lambda row: (row.page, row.source_start)))
