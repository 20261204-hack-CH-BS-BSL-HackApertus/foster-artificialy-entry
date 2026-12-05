"""Independent, header-only printed choices for the invoice number and issue date."""
from collections import defaultdict
import re

import layout_candidates as printed
from selection import line_id

FIELDS = ("number", "issued_on")
VIEWS = ("full-automatic", "full-sparse", "left-column", "right-column")
HEADER_BOTTOM = {1: 620, 2: 400}
MAX_VIEW_LINES = 256
MAX_VIEW_ANCHORS = 24
MAX_CHOICES = 4

NUMBER_LABEL = printed.rx(
    r"\b(?:invoice\s*(?:number|no\b\.?|nr\b\.?|n[°º]|\#)|"
    r"rechnungs(?:nummer|[- ]?nr\b\.?)|num[eé]ro\s+(?:de\s+)?facture|"
    r"n[°ºo]\.?\s*(?:de\s+)?facture|facture\s*(?:n[°ºo]\.?|num[eé]ro)|"
    r"(?:numero|n[.°º])\s*(?:della\s+)?fattura|fattura\s*(?:n[.°º]|numero))"
)
TITLE = printed.rx(r"\b(?:invoice|facture|fattura|rechnung)\b")
OTHER = printed.rx(
    r"\b(?:purchase\s+order|po\b|order(?:\s+(?:number|date))?|delivery|service(?:\s+period)?|"
    r"performance\s+date|bestell(?:datum|nummer|nr)?|liefer(?:datum|schein)?|leistungs(?:zeitraum|datum)?|"
    r"commande|livraison|prestation|ordine|consegna|prestazione|customer|client|kundennummer|"
    r"numero\s+cliente|conto|bank\s+account|iban|vat|tva|mwst|page|seite|pagina)\b"
)
SEPARATORS = re.compile(r"[\s:;,#|=–—-]*")


def _roles(text):
    spans = [(m.start(), m.end(), role)
             for pattern, role in ((NUMBER_LABEL, "number"), (printed.ISSUE, "issued_on"),
                                   (printed.DUE, "other"), (printed.REF, "other"),
                                   (printed.BUYER, "other"), (OTHER, "other"))
             for m in pattern.finditer(text)]
    for match in TITLE.finditer(text):
        if all(match.end() <= start or match.start() >= end for start, end, _ in spans):
            spans.append((match.start(), match.end(), "title"))
    return sorted(set(spans))


def _printed_values(text, field):
    if field == "issued_on":
        return printed.dates(text)
    dated_spans = [m.span() for pattern in (printed.ISO_DATE, printed.DMY, printed.TEXTDATE, printed.MDYTEXT)
                   for m in pattern.finditer(text)]
    output = []
    for match in printed.TOKEN.finditer(text):
        code = match.group()
        if (3 <= len(code) <= 48 and any(char.isdigit() for char in code)
                and not any(a <= match.start() < b for a, b in dated_spans)
                and not printed.IBAN.fullmatch(code) and not printed.RF.fullmatch(code)
                and not re.fullmatch(r"\d+[.,]\d{2}", code)):
            output.append((match.start(), code))
    return output


def _project(line):
    return {k: line[k] for k in ("page", "view", "box", "text")}


def _relation(anchor, value):
    x, y, right, bottom = anchor["box"]
    left, top, end, base = value["box"]
    row_gap = left - right
    mid_delta = abs((top + base) - (y + bottom)) / 2
    if -3 <= row_gap <= 205 and mid_delta <= 12:
        return 1, max(0, row_gap) + 2 * mid_delta
    gap = top - bottom
    if (0 <= gap <= 45 and
            (abs(x - left) <= 75 or (x <= left < right and left - x <= 105))):
        return 2, 2 * gap + abs(x - left)
    return None


def _line_groups(doc):
    lines = doc["lines"]
    if not isinstance(lines, list) or not 0 <= len(lines) <= 16000:
        raise ValueError("invalid_original_raster_lines")
    groups = defaultdict(dict)
    for line in lines:
        identity = line_id(line)
        page, view, box, _ = identity
        if page in HEADER_BOTTOM and 0 <= box[3] <= HEADER_BOTTOM[page]:
            groups[page, view][identity] = line
    return {key: sorted(group.values(), key=lambda row: (row["box"][1], row["box"][0],
                    row["box"][3], row["box"][2], row["text"]))[:MAX_VIEW_LINES]
            for key, group in groups.items()}


def choices(doc, field):
    """Return ranked literal alternatives with their original page, view and exact boxes."""
    if field not in FIELDS:
        raise ValueError("unsupported_lean_field")
    best = {}

    def record(value, label, row, rank):
        rank = (*rank, row["page"], row["box"][1], row["box"][0], VIEWS.index(row["view"]),
                value, label["text"], row["text"])
        if value not in best or rank < best[value][0]:
            evidence = [_project(row)] if label is row else [_project(label), _project(row)]
            best[value] = rank, {"value": value, "evidence": evidence}

    for rows in _line_groups(doc).values():
        marked = [(row, _roles(row["text"])) for row in rows]
        anchors = [(row, roles) for row, roles in marked if roles][:MAX_VIEW_ANCHORS]
        for row, roles in marked:
            text = row["text"]
            values = _printed_values(text, field)
            for pos, value in values:
                previous = [s for s in roles if s[1] <= pos]
                if previous:
                    start, end, role = max(previous, key=lambda s: (s[1], -s[0]))
                    direct = role == field or (field == "number" and role == "title")
                    # A buyer/order qualifier directly modifying the heading owns its value.
                    qualified = any(other == "other" and b <= start and
                                    re.fullmatch(r"(?:[’']s)?\s+", text[b:start], re.I)
                                    for _, b, other in previous)
                    # A heading can establish only the immediately following literal.
                    if direct and not qualified and pos - end <= 44 and SEPARATORS.fullmatch(text[end:pos]):
                        record(value, row, row, (0 if role == field else 3, pos - end))
                    continue
                # A mixed-label OCR line has no word boxes to resolve a separate value row.
                if roles or not SEPARATORS.fullmatch(text[:pos]):
                    continue
                neighbors = []
                for anchor, tags in anchors:
                    roles_on_anchor = {tag[2] for tag in tags}
                    relation = _relation(anchor, row)
                    if relation:
                        neighbors.append((relation, roles_on_anchor, anchor))
                compatible = [n for n in neighbors if n[1] == {field}]
                if not compatible:
                    continue
                relation, _, label = min(compatible, key=lambda n: (n[0], n[2]["box"], n[2]["text"]))
                if any(n[1] != {field} and n[0] <= relation for n in neighbors):
                    continue
                record(value, label, row, relation)
    return [item for _, item in sorted(best.values(), key=lambda pair: pair[0])[:MAX_CHOICES]]
