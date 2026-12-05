"""Parse explicitly printed invoice dates and preserve their offsets in the original OCR."""

from datetime import date
import re
import unicodedata


# The spelling keys correspond to the accent-folded OCR search text.
MONTH_NAMES = (
    "january jan janvier janv januar janner jaenner gennaio gen genn",
    "february feb febr februar fevrier fevr fev febbraio febbr",
    "march mar mars marz maerz mrz marzo",
    "april apr avril avr aprile",
    "may mai maggio mag",
    "june jun juin juni giugno giu",
    "july jul juillet juil juill juli luglio lug",
    "august aug aout agosto ago",
    "september sept sep septembre settembre sett set",
    "october oct octobre oktober okt ottobre ott",
    "november nov novembre",
    "december dec decembre dezember dez dicembre dic",
)
MONTH = {name: number for number, words in enumerate(MONTH_NAMES, 1) for name in words.split()}
NAMES = "|".join(sorted(MONTH, key=lambda s: (-len(s), s)))
DASHES = frozenset("‐‑‒–—―−﹘")
SLASHES = frozenset("⁄∕")
PADDING = r"[ \n]{0,5}"
GAP = r"(?:[ \n]{1,12}|[ \n]{0,4}[.,-][ \n]{0,4})"
ORDINAL = r"(?:st|nd|rd|th|er|re|ere|\.?[º°])?"
DAY_FIRST = (
    rf"(?P<df_day>[0-9]{{1,2}})(?P<df_ord>{ORDINAL}){GAP}(?:(?:de|di|of){GAP})?"
    rf"(?P<df_month>{NAMES}){GAP}(?:(?:de|del){GAP})?(?P<df_year>[0-9]{{4}})"
)
MONTH_FIRST = (
    rf"(?P<mf_month>{NAMES}){GAP}(?P<mf_day>[0-9]{{1,2}})(?P<mf_ord>{ORDINAL})"
    rf"{GAP}(?P<mf_year>[0-9]{{4}})"
)
YEAR_FIRST = (rf"(?P<yf_year>[0-9]{{4}}){PADDING}(?P<yf_sep>[./-]){PADDING}"
              rf"(?P<yf_month>[0-9]{{1,2}}){PADDING}(?P=yf_sep){PADDING}(?P<yf_day>[0-9]{{1,2}})")
YEAR_LAST = (rf"(?P<yl_first>[0-9]{{1,2}}){PADDING}(?P<yl_sep>[./-]){PADDING}"
             rf"(?P<yl_second>[0-9]{{1,2}}){PADDING}(?P=yl_sep){PADDING}(?P<yl_year>[0-9]{{4}})")
LITERAL = re.compile(
    r"(?<![\w/-])(?<!\w\.)(?:" + "|".join((YEAR_FIRST, YEAR_LAST, DAY_FIRST, MONTH_FIRST)) +
    r")(?![\w/-]|\.\w)"
)


def _search_text(text):
    """Fold width, accents and decimal digits while mapping each search character to its source span."""
    characters, offsets = [], []
    for index, char in enumerate(text):
        if char == "\n" and index and text[index - 1] == "\r":
            offsets[-1] = (offsets[-1][0], index + 1)
            continue
        if unicodedata.east_asian_width(char) in {"F", "H"}:
            char = unicodedata.normalize("NFKC", char)
        folded = []
        for c in unicodedata.normalize("NFD", char.casefold()):
            if unicodedata.category(c).startswith("M"):
                continue
            if c in DASHES:
                c = "-"
            elif c in SLASHES:
                c = "/"
            elif c in "\r\n\u0085\u2028\u2029":
                c = "\n"
            elif c == "\f":
                c = "\n\n"
            elif c.isspace():
                c = " "
            elif c.isdecimal():
                c = str(unicodedata.decimal(c))
            folded.extend(c)
        if not folded and offsets:
            offsets[-1] = (offsets[-1][0], index + 1)
        for letter in folded:
            characters.append(letter)
            offsets.append((index, index + 1))
    return "".join(characters), offsets


def _correct_ordinal(day, suffix):
    if suffix in {"er", "re", "ere"}:
        return day == 1
    if suffix in {"st", "nd", "rd", "th"}:
        expected = "th" if 11 <= day <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")
        return suffix == expected
    return True


def _readings(m):
    if m["yf_year"]:
        yield int(m["yf_year"]), int(m["yf_month"]), int(m["yf_day"])
    elif m["yl_year"]:
        y, a, b = int(m["yl_year"]), int(m["yl_first"]), int(m["yl_second"])
        yield y, b, a
        if m["yl_sep"] == "/" and a != b:
            yield y, a, b
    else:
        prefix = "df" if m["df_year"] else "mf"
        day = int(m[prefix + "_day"])
        if _correct_ordinal(day, m[prefix + "_ord"]):
            yield int(m[prefix + "_year"]), MONTH[m[prefix + "_month"]], day


def date_spans(text):
    """Yield (start, exclusive_end, ISO date) in source order.

    A four-digit year is mandatory. Dotted and dashed year-final numerals are
    day-first. Slashes allow day-first then month-first where calendar-valid.
    The same source span can therefore have two distinct candidate readings.
    A literal can cross one adjacent line boundary. Offsets index the original
    Python string, including combining marks, nonbreaking spaces and CRLF.
    """
    search, offsets = _search_text(text)
    for match in LITERAL.finditer(search):
        if match.group().count("\n") > 1:
            continue
        start, end = offsets[match.start()][0], offsets[match.end() - 1][1]
        for y, m, d in _readings(match):
            try:
                parsed = date(y, m, d)
            except ValueError:
                continue
            yield start, end, parsed.isoformat()
