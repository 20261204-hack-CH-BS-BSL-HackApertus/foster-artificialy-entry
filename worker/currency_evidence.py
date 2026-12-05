"""Identify visible invoice currency markers without consulting a bank account or country."""
from bisect import bisect_right
from dataclasses import dataclass
import re

from dates import _search_text


@dataclass(frozen=True)
class CurrencyEvidence:
    code: str | None
    kind: str
    page: int
    line: int
    excerpt: str
    marker: str
    can_interpret_franc: bool = False


# Permit one ordinary OCR line wrap inside an otherwise explicit currency name.
SPACE = r"(?:[ ]{1,6}|[ ]{0,3}\n[ ]{0,3})"
FRANC = r"(?:francs?|franken|franco|franchi)"
FOREIGN = (r"(?:cfa|cfp|belgians?|belges?|belgi(?:sche[nr]?|o|hi)|french|francais|franzosische[nr]?|"
           r"guine(?:an|ens?)|guineens?|burund(?:ian|ais)|rwand(?:an|ais)|congol(?:ese|ais)|djibout(?:ian|iens?))")
SWISS = (rf"(?:swiss{SPACE}francs?|francs?{SPACE}(?:suisses?|helvetiques?)|"
         rf"schweizer(?:{SPACE})?franken|schweizerische[nr]?{SPACE}franken|"
         rf"franc(?:o{SPACE}svizzero|hi{SPACE}svizzeri))")
UNSUPPORTED_ISO = (
    "usd gbp jpy cad aud nzd cny rmb hkd sgd sek nok dkk isk pln czk huf ron bgn try inr krw"
    " thb brl mxn zar aed sar ils idr myr php vnd twd rub uah clp cop ars pen egp"
    " xaf xof xpf cfa cfp fcfa fcfp gnf bif cdf djf rwf bef frf dem itl mad bam rsd"
).split()
ISO_PAIR = "(?:" + "|".join(("chf", "eur", *UNSUPPORTED_ISO)) + ")"
RULES = (
    ("foreign_franc", rf"{FOREIGN}{SPACE}{FRANC}|{FRANC}{SPACE}{FOREIGN}"),
    ("swiss", SWISS),
    ("qualified_fr", rf"swiss{SPACE}frs?[.]?|frs?[.]?{SPACE}(?:suisses?|helvetiques?)"),
    ("sfr", r"s[.]?[ ]{0,2}frs?[.]?"),
    ("iso_chf", r"chf"), ("iso_eur", r"eur"), ("euro", r"euros?"),
    ("split_chf", r"c(?:[ ]{1,3}h[ ]{0,3}f|h[ ]{1,3}f)"),
    ("split_eur", r"e(?:[ ]{1,3}u[ ]{0,3}r|u[ ]{1,3}r)"),
    ("unsupported_iso", "|".join(UNSUPPORTED_ISO)),
    ("unsupported_name", rf"(?:us|canadian|australian|new{SPACE}zealand){SPACE}dollars?|"
                         rf"pounds?{SPACE}sterling|dollars?|sterling|yen|yuan|renminbi|rupees?|sterline?"),
    ("franc", FRANC), ("fr", r"frs?[.]?"),
)
WORDS = re.compile(r"(?<![^\W\d])(?:" + "|".join(f"(?P<{name}>{rule})" for name, rule in RULES)
                   + r")(?![^\W\d])")
SYMBOLS = re.compile(r"[€$£¥￥₹₩₽₺₴₫₦₱฿₡]")
MONEY = re.compile(
    r"\b(?:currency|wahrung|monnaie|devise|valuta|denomination|amount|total[e]?|subtotal|brutto|netto|"
    r"betrag|montant|importo|preis|prezzo|price|payable|balance|zahlungen|solde|saldo)\b"
)
DECIMAL = re.compile(r"(?<![\w/])[-+]?(?:\d{1,3}(?:[ .'’]\d{3})+|\d{1,12})[.,]\d{2}(?![\w/])")
ID_LABEL = re.compile(r"\b(?:iban|bic|swift|qr(?:[ -]?(?:code|iban|reference))?|reference|referenz|"
                      r"rif(?:erimento)?|konto(?:nummer)?|account[ ]+(?:no|number)|document[ ]+id|"
                      r"(?:invoice|facture|fattura)[ ]+(?:no|n[°º]|number|nummer|numero)|rechnungsnummer|sku)\b")
LANGUAGE = re.compile(r"\b(?:language|langue|sprache|lingua|locale|version linguistique)\b")
PAYMENT_HEADING = re.compile(
    r"\b(?:amount|total[e]?|subtotal|brutto|netto|betrag|montant|importo|preis|prezzo|price|"
    r"payable|balance|solde|saldo|zahlung|totaal)\b"
)
NON_PAYMENT = re.compile(r"\b(?:fx|exchange|change|kurs|wechselkurs|cambio|banque|bank|banca|banking|"
                         r"address|adresse|indirizzo|postcode|postal|zip|plz|country|pays|land|paese)\b")
AMOUNT_NUMBER = re.compile(
    r"(?<![\w./,'’])[-+]?(?:[0-9]{1,3}(?:[ '’][0-9]{3})+|[0-9]{1,12})"
    r"(?:[.,](?:[0-9]{2}|-))?(?![\w/]|[.,][0-9])"
)


def _non_invoice_line(line):
    if NON_PAYMENT.search(line) or LANGUAGE.search(line) or ID_LABEL.search(line) or SYMBOLS.search(line):
        return True
    return any(m.lastgroup in {"foreign_franc", "unsupported_iso", "unsupported_name", "iso_eur",
                               "split_eur", "euro"} for m in WORDS.finditer(line))


def _printed_amounts(text, allow_integers):
    for m in AMOUNT_NUMBER.finditer(text):
        if allow_integers or re.search(r"[.,](?:[0-9]{2}|-)$", m.group()):
            yield m


def _franc_amount(before, after, line, neighbors):
    """Check visible monetary use of the marker; the resulting currency remains ambiguous."""
    if _non_invoice_line(line):
        return False
    header = bool(PAYMENT_HEADING.search(line))
    # Directly adjoining values can appear on either side of the printed abbreviation.
    direct = any(not before[m.end():].strip(" :()[]=") for m in _printed_amounts(before, header))
    direct |= any(not after[:m.start()].strip(" :()[]=") for m in _printed_amounts(after, header))
    if direct:
        return True
    if not header and not any(PAYMENT_HEADING.search(s) for s in neighbors):
        return False
    # A detached column heading needs a visible monetary row immediately next to it.
    for other in neighbors:
        if not other or _non_invoice_line(other):
            continue
        if any(_printed_amounts(other, False)):
            return True
        stripped = PAYMENT_HEADING.sub("", other).strip(" :()[]=")
        if header and AMOUNT_NUMBER.fullmatch(stripped):
            return True
    return False


def _near_money(before, after, adjacent):
    # The token itself may abut a printed amount, e.g. CHF12 or 12EUR.
    neighboring = before + " " + after
    return bool(MONEY.search(neighboring) or DECIMAL.search(neighboring)
                or re.search(r"(?<!\w)\d{1,9}[ ]*$", before) or re.match(r"[ ]*[-+]?\d{1,9}\b", after)
                or MONEY.search(adjacent) or DECIMAL.search(adjacent))


def _classification(group, marker, money, alone):
    if group in {"swiss", "iso_chf", "iso_eur"}:
        return "supported", "EUR" if group == "iso_eur" else "CHF"
    if group in {"split_chf", "split_eur", "sfr", "qualified_fr", "euro"}:
        if money or (alone and group == "euro"):
            return "supported", "EUR" if group in {"split_eur", "euro"} else "CHF"
    elif group in {"franc", "fr"}:
        if money:
            return "ambiguous", None
    elif group == "symbol":
        if marker == "€":
            return "supported", "EUR"
        return "unsupported", None
    elif group in {"foreign_franc", "unsupported_iso"} or (group == "unsupported_name" and (money or alone)):
        return "unsupported", None
    return None


def _page_evidence(number, text):
    normalized, offsets = _search_text(text)
    raw_lines = text.splitlines(keepends=True)
    starts = [0]
    for line in raw_lines:
        starts.append(starts[-1] + len(line))
    matches = sorted([*WORDS.finditer(normalized), *SYMBOLS.finditer(normalized)], key=lambda m: m.start())
    for match in matches:
        begin, end = match.span()
        left = normalized[max(0, begin - 100):begin]
        right = normalized[end:end + 100]
        currency_pair = match.lastgroup in {"iso_chf", "iso_eur", "unsupported_iso"} and (
            re.search(r"\b" + ISO_PAIR + "/$", left) or re.match("/" + ISO_PAIR + r"\b", right))
        if (not currency_pair and (re.search(r"\w[./_-]$", left) or re.match(r"[./_-]\w", right))
                or re.search(r"[^\W\d]\d+$", left) or re.match(r"\d+[^\W\d]", right)):
            continue
        line_left = re.split(r"[|;\n]", left)[-1]
        line_right = re.split(r"[|;\n]", right)[0]
        last_id = max((m.end() for m in ID_LABEL.finditer(line_left)), default=-1)
        last_money = max((m.end() for m in MONEY.finditer(line_left)), default=-1)
        if last_id > last_money or LANGUAGE.search(line_left):
            continue
        raw_begin, raw_end = offsets[begin][0], offsets[end - 1][1]
        line_index = bisect_right(starts, raw_begin) - 1
        last_index = bisect_right(starts, raw_end - 1) - 1
        adjacent = []
        for neighbor in (line_index - 1, last_index + 1):
            if 0 <= neighbor < len(raw_lines):
                adjacent.append(_search_text(raw_lines[neighbor].strip()[:95])[0])
        # Detached QR/reference labels apply to the following unlabelled value as well.
        if not line_left.strip() and line_index > 0:
            preceding = _search_text(raw_lines[line_index - 1].strip()[-75:])[0]
            if ID_LABEL.fullmatch(preceding.rstrip(" :")) or LANGUAGE.fullmatch(preceding.rstrip(" :")):
                continue
        money = _near_money(line_left, line_right, " ".join(adjacent))
        alone = not line_left.strip(" :") and not line_right.strip(" .:")
        result = _classification(match.lastgroup or "symbol", match.group(), money, alone)
        if result is None:
            continue
        kind, code = result
        marker = text[raw_begin:raw_end]
        lo = max(starts[max(0, line_index - 1)], raw_begin - 98)
        hi = min(starts[min(len(raw_lines), last_index + 2)], raw_end + 76)
        can_interpret = False
        if kind == "ambiguous" and match.lastgroup in {"franc", "fr"}:
            full_line = _search_text(raw_lines[line_index])[0]
            can_interpret = _franc_amount(line_left, line_right, full_line, adjacent)
        yield CurrencyEvidence(code, kind, number, line_index + 1, text[lo:hi], marker, can_interpret)


def evidence(pages):
    """Return exact OCR currency markers, their source lines and bounded contiguous excerpts."""
    records = []
    for page in pages:
        number, text = page.get("page"), page.get("text")
        if type(number) is not int or number < 1 or page.get("method") != "ocr" or not isinstance(text, str):
            raise ValueError("Expected numbered OCR text.")
        records.extend(_page_evidence(number, text))
    return records
