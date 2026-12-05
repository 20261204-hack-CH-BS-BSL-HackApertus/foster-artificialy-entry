"""Keep a proposed supplier UID only when the rendered page text supports its ownership."""
import re
import unicodedata
from dataclasses import dataclass


SPACING = r"[ \t\u00a0\u202f]"
DASHES = "-‐‑‒–—"
SEPARATOR = rf"[. {re.escape(DASHES)}\t\u00a0\u202f]*"
SWISS_CORE = rf"(?P<core>(?i:CHE){SEPARATOR}[0-9]{{3}}{SEPARATOR}[0-9]{{3}}{SEPARATOR}[0-9]{{3}})"
SWISS = SWISS_CORE + rf"(?:{SPACING}*(?i:MWST|TVA|IVA|VAT))?"
# A complete token is required. Do not extract a plausible nine-digit prefix of a longer ID.
BOUNDARY = rf"(?![\w]|[.{re.escape(DASHES)}][0-9]|{SPACING}+[0-9])"
PRINTED_SWISS = re.compile(r"(?<![\w])" + SWISS + BOUNDARY)
FOREIGN = r"(?:AT|BE|DE|ES|FI|FR|GB|GR|IE|IT|LI|LU|MT|NL|PT)[A-Z0-9 .-]{4,19}[A-Z0-9]"
PRINTED_FOREIGN = re.compile(r"(?<![\w])" + FOREIGN + BOUNDARY)

SELLER = (r"(?:supplier|vendor|issuer|seller|biller|lieferant(?:in|en)?|rechnungssteller|"
          r"rechnungsaussteller|verkaufer|leistungserbringer|fournisseur|emetteur|vendeur|"
          r"prestataire|fornitore|emittente|cedente|venditore|issued by|invoiced by|rechnung von|"
          r"ausgestellt von|emis par|emessa da)")
BUYER = (r"(?:buyer|customer|client(?:e)?|purchaser|recipient|bill(?:ed|ing)? to|invoice to|ship to|"
         r"sold to|rechnung an|kunde(?:n|in)?|kaufer|rechnungsempfanger|rechnungsempfangerin|rechnungsadresse|"
         r"leistungsempfanger|destinataire|acheteur|facture a|facturation a|facture au|"
         r"fatturato a|intestatario|destinatario|acquirente|cessionario|committente|elsinore research ag)")
LABEL = (r"(?:corporate id|company id|tax id|tax identification|vat registration|vat|uid|ide|idi|"
         r"mwst|tva|p ?iva|iva|ust idnr|ust id|ust)")
NUMBER = r"(?: ?(?:number|no|n|nr|id|nummer|numero|registration))?"
TAX = LABEL + NUMBER
LINK = r"(?: (?:of the|of|du|de la|del|dell|des|der|di|de))? ?"
SELLER_ROLE = re.compile(rf"\b{SELLER}(?:\b|(?={LABEL}))")
BUYER_ROLE = re.compile(rf"\b{BUYER}(?:\b|(?={LABEL}|nummer))")
SELLER_TAX = re.compile(rf"(?:{SELLER} ?{TAX}|{TAX}{LINK}{SELLER})")
TAX_LABEL = re.compile(TAX)


def words(text):
    # Fold accents and punctuation in *labels and names* only, never in UID digits or letters.
    decomposed = unicodedata.normalize("NFD", text.casefold())
    folded = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return " ".join(re.findall(r"[^\W_]+", folded))


def swiss_key(match):
    return "CHE" + re.sub(r"[^0-9]", "", match["core"])


def has_name(line, name):
    return bool(name) and f" {name} " in f" {line} "


def buyer_name(pages, name):
    if not name:
        return False
    for page in pages:
        previous = ""
        for raw_line in page.text.splitlines():
            line = words(raw_line)
            if ((BUYER_ROLE.search(line) and not SELLER_ROLE.search(line) and has_name(line, name))
                    or (BUYER_ROLE.fullmatch(previous) and line == name)):
                return True
            previous = line
    return False


def supplier_heading(label, name):
    if not name:
        return False
    return bool(re.fullmatch(rf"{SELLER} {re.escape(name)}", label))


def corroborated_name(lines, name):
    """A model-proposed party name needs an independent printed supplier-role attribution."""
    if name:
        previous = ""
        for raw in lines:
            label = words(raw)
            has_supplier_identity = (supplier_heading(label, name)
                                     or (SELLER_ROLE.fullmatch(previous) and label == name)
                                     or re.fullmatch(rf"{SELLER} {re.escape(name)} {TAX} .*", label))
            if has_supplier_identity and not BUYER_ROLE.search(label) and "|" not in raw:
                return name
            previous = label
    return ""


def issuer_and_tax(label, name):
    if not name:
        return False
    return bool(re.fullmatch(rf"(?:{SELLER} )?{re.escape(name)} {TAX}", label))


def classify(line, start, end, previous, previous_raw, in_buyer_block, name, explicit_only, multiple):
    label = words(line)
    before = words(line[:start])
    after = words(line[end:])
    seller = SELLER_ROLE.search(label)
    buyer = BUYER_ROLE.search(label)
    if multiple or (buyer and seller):
        return "ambiguous_supplier"
    if buyer or (in_buyer_block and not seller):
        return "buyer_evidence"
    # An OCR text row may flatten adjacent columns. Never join evidence across visible cell dividers.
    if "|" in line:
        return "ambiguous_supplier"
    if SELLER_TAX.fullmatch(before) and not after:
        return "supported"
    if not before and not after and SELLER_TAX.fullmatch(previous) and "|" not in previous_raw:
        return "supported"
    if explicit_only or after:
        return "unattributed"
    if issuer_and_tax(before, name) or supplier_heading(before, name):
        return "supported"
    # Exact one-line continuations only. A bare name followed by a bare number has no role link.
    if (not before or TAX_LABEL.fullmatch(before)) and "|" not in previous_raw:
        if supplier_heading(previous, name) or (TAX_LABEL.fullmatch(before) and previous == name and name):
            return "supported"
    return "unattributed"


@dataclass(frozen=True)
class Finding:
    key: str
    visible: str
    reason: str
    page: int
    line: int


def guard_supplier_uid(proposed, issuer_name, pages):
    """Return the OCR spelling or None and a private, row-level provenance record."""
    audit = {"proposal": proposed, "reason": "not_proposed", "page": None, "line": None}
    if proposed is None:
        return None, audit
    candidate = re.fullmatch(SWISS, proposed) if isinstance(proposed, str) else None
    if candidate:
        target = swiss_key(candidate)
    elif (isinstance(proposed, str) and re.fullmatch(FOREIGN, proposed)
          and sum(character.isdigit() for character in proposed) >= 6):
        # Other country-prefixed IDs require the exact printed literal and an explicit supplier-ID label.
        target = proposed
    else:
        audit["reason"] = "invalid_format"
        return None, audit

    name = words(issuer_name or "")
    if len(name) < 4 or buyer_name(pages, name):
        name = ""
    findings = []
    for page in pages:
        lines = page.text.splitlines()
        local_name = corroborated_name(lines, name)
        previous = ""
        previous_raw = ""
        buyer_block = False
        for index, line in enumerate(lines, 1):
            label = words(line)
            matches = [(match, swiss_key(match), False) for match in PRINTED_SWISS.finditer(line)]
            matches += [(match, match.group(), True) for match in PRINTED_FOREIGN.finditer(line)
                        if sum(character.isdigit() for character in match.group()) >= 6]
            for match, key, explicit_only in matches:
                reason = classify(line, match.start(), match.end(), previous, previous_raw,
                                  buyer_block, local_name, explicit_only, len(matches) > 1)
                findings.append(Finding(key, match.group(), reason, page.number, index))
            if BUYER_ROLE.search(label):
                buyer_block = True
            elif SELLER_ROLE.search(label):
                buyer_block = False
            previous, previous_raw = label, line

    relevant = [item for item in findings if item.key == target]
    if not relevant:
        audit["reason"] = "not_visible"
        return None, audit
    # A known buyer identifier anywhere on the invoice vetoes reuse as a supplier identifier.
    reasons = {item.reason for item in relevant}
    supported_keys = {item.key for item in findings if item.reason == "supported"}
    if "buyer_evidence" in reasons:
        reason = "buyer_evidence"
    elif "ambiguous_supplier" in reasons or len(supported_keys) > 1:
        reason = "ambiguous_supplier"
    elif "supported" in reasons:
        reason = "supported"
    else:
        reason = "unattributed"
    item = next((item for item in relevant if item.reason == reason), relevant[0])
    audit.update(reason=reason, page=item.page, line=item.line)
    return (item.visible if reason == "supported" else None), audit
