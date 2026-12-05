"""Pure Swiss/European checksum, decimal, date, and accent-preserving utilities."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, InvalidOperation
import re
import unicodedata

from top1_pipeline.config import BUYER_UID_DIGITS, IBAN_COUNTRY_LENGTHS

SWISS_UID_WEIGHTS: tuple[int, ...] = (5, 4, 3, 2, 7, 6, 5, 4)
QRR_MOD10_TABLE: tuple[int, ...] = (0, 9, 4, 6, 8, 2, 7, 1, 3, 5)

SWISS_UID_CANDIDATE_RE = re.compile(
    r"\bCHE[\s.\-–—]*([0-9OØIl]{3})[\s.\-–—]*([0-9OØIl]{3})[\s.\-–—]*([0-9OØIl]{3})"
    r"(?:\s*(?:MWST|TVA|IVA))?\b",
    re.IGNORECASE,
)
IBAN_CANDIDATE_RE = re.compile(
    r"\b([A-Z]{2}[0-9OØ]{2}(?:[\s\-]?[A-Z0-9OØ]{4}){3,7}[\s\-]?[A-Z0-9OØ]{0,4})\b"
)
EU_VAT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("AT", re.compile(r"\b(ATU\s*\d{8})\b", re.IGNORECASE)),
    ("DE", re.compile(r"\b(DE\s*\d{9})\b", re.IGNORECASE)),
    ("FR", re.compile(r"\b(FR\s*[A-Z0-9]{2}\s*\d{9})\b", re.IGNORECASE)),
    ("IT", re.compile(r"\b(IT\s*\d{11})\b", re.IGNORECASE)),
    ("NL", re.compile(r"\b(NL\s*\d{9}B\d{2})\b", re.IGNORECASE)),
    ("BE", re.compile(r"\b(BE\s*[01]\d{9})\b", re.IGNORECASE)),
    ("LU", re.compile(r"\b(LU\s*\d{8})\b", re.IGNORECASE)),
    ("ES", re.compile(r"\b(ES\s*[A-Z0-9]\d{7}[A-Z0-9])\b", re.IGNORECASE)),
    ("IE", re.compile(r"\b(IE\s*\d[A-Z0-9+*]\d{5}[A-Z]{1,2})\b", re.IGNORECASE)),
    ("FI", re.compile(r"\b(FI\s*\d{8})\b", re.IGNORECASE)),
    ("PT", re.compile(r"\b(PT\s*\d{9})\b", re.IGNORECASE)),
)

MONTH_MAP: dict[str, int] = {
    "jan": 1, "januar": 1, "january": 1, "janvier": 1, "gennaio": 1, "gen": 1,
    "feb": 2, "februar": 2, "february": 2, "fevrier": 2, "février": 2, "fevr": 2, "febbraio": 2,
    "mar": 3, "marz": 3, "märz": 3, "maerz": 3, "march": 3, "mars": 3, "marzo": 3,
    "apr": 4, "april": 4, "avril": 4, "avr": 4, "aprile": 4,
    "mai": 5, "may": 5, "maggio": 5, "mag": 5,
    "jun": 6, "juni": 6, "june": 6, "juin": 6, "giugno": 6, "giu": 6,
    "jul": 7, "juli": 7, "july": 7, "juillet": 7, "juil": 7, "luglio": 7, "lug": 7,
    "aug": 8, "august": 8, "aout": 8, "août": 8, "agosto": 8, "ago": 8,
    "sep": 9, "sept": 9, "september": 9, "septembre": 9, "settembre": 9, "set": 9,
    "okt": 10, "oct": 10, "oktober": 10, "october": 10, "octobre": 10, "ottobre": 10, "ott": 10,
    "nov": 11, "november": 11, "novembre": 11,
    "dez": 12, "dec": 12, "dezember": 12, "december": 12, "decembre": 12, "décembre": 12, "dicembre": 12, "dic": 12,
}

ISO_DATE_RE = re.compile(r"\b(20\d{2}|19\d{2})-([01]\d)-([0-3]\d)\b")
DMY_NUMERIC_RE = re.compile(r"\b([0-3]?\d)[./\-]([01]?\d)[./\-](20\d{2}|19\d{2}|\d{2})\b")
DMY_TEXT_RE = re.compile(
    r"\b([0-3]?\d)\.?\s+([A-Za-zÄÖÜäöüéèêûàùìò]{3,12})\.?\s+(20\d{2}|19\d{2})\b"
)


def strip_accents_preserve_eszett(value: str) -> str:
    """Strip combining marks via NFKD and lowercase WITHOUT folding 'ß' into 'ss'."""
    decomposed = unicodedata.normalize("NFKD", value)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return stripped.lower()


def normalize_whitespace(value: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", value)).strip()


def swiss_uid_mod11_valid(digits9: str) -> bool:
    if len(digits9) != 9 or not digits9.isdigit():
        return False
    weighted = sum(int(d) * w for d, w in zip(digits9[:8], SWISS_UID_WEIGHTS))
    check = (11 - (weighted % 11)) % 11
    return check != 10 and check == int(digits9[8])


def format_swiss_uid(digits9: str) -> str:
    return f"CHE-{digits9[:3]}.{digits9[3:6]}.{digits9[6:9]}"


def normalize_swiss_uid(raw: str | None, *, allow_ocr_zero_repair: bool = True) -> str | None:
    """Canonicalize Swiss UID to CHE-ddd.ddd.ddd if Mod-11 valid."""
    if not raw:
        return None
    m = SWISS_UID_CANDIDATE_RE.search(raw.strip())
    token = "".join(m.groups()) if m else re.sub(r"[^0-9OØIl]", "", raw.upper().removeprefix("CHE"))
    if len(token) != 9:
        return None
    if token.isdigit() and swiss_uid_mod11_valid(token):
        return format_swiss_uid(token)
    if allow_ocr_zero_repair:
        repaired = token.translate(str.maketrans({"O": "0", "Ø": "0", "I": "1", "l": "1"}))
        if repaired.isdigit() and swiss_uid_mod11_valid(repaired):
            return format_swiss_uid(repaired)
    return None


def scan_valid_swiss_uids(text: str, *, exclude_buyer: bool = True) -> list[str]:
    found: list[str] = []
    for m in SWISS_UID_CANDIDATE_RE.finditer(text or ""):
        raw_digits = "".join(m.groups())
        repaired = raw_digits.translate(str.maketrans({"O": "0", "Ø": "0", "I": "1", "l": "1"}))
        if repaired.isdigit() and swiss_uid_mod11_valid(repaired):
            if exclude_buyer and repaired == BUYER_UID_DIGITS:
                continue
            uid = format_swiss_uid(repaired)
            if uid not in found:
                found.append(uid)
    return found


def scan_eu_vat_ids(text: str) -> list[str]:
    results: list[str] = []
    for _cc, pat in EU_VAT_PATTERNS:
        for m in pat.finditer(text or ""):
            norm = re.sub(r"\s+", "", m.group(1).upper())
            if norm not in results:
                results.append(norm)
    return results


def clean_iban(raw: str | None) -> str:
    if not raw:
        return ""
    return re.sub(r"[^A-Z0-9]", "", raw.upper())


def iban_mod97_valid(raw: str | None) -> bool:
    iban = clean_iban(raw)
    if len(iban) < 15 or len(iban) > 34:
        return False
    cc = iban[:2]
    expected_len = IBAN_COUNTRY_LENGTHS.get(cc)
    if expected_len is not None and len(iban) != expected_len:
        return False
    if not (cc.isalpha() and iban[2:4].isdigit()):
        return False
    rearranged = iban[4:] + iban[:4]
    numeric = "".join(str(ord(ch) - 55) if ch.isalpha() else ch for ch in rearranged)
    return int(numeric) % 97 == 1


def try_repair_iban_ocr(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = re.sub(r"[^A-Z0-9OØ]", "", raw.upper())
    if iban_mod97_valid(cleaned):
        return clean_iban(cleaned)
    if len(cleaned) >= 15 and cleaned[:2].isalpha():
        body = cleaned[2:].replace("Ø", "0").replace("O", "0")
        candidate = cleaned[:2] + body
        if iban_mod97_valid(candidate):
            return candidate
    return None


def scan_valid_ibans(text: str) -> list[str]:
    found: list[str] = []
    for m in IBAN_CANDIDATE_RE.finditer((text or "").upper()):
        fixed = try_repair_iban_ocr(m.group(1))
        if fixed and fixed not in found:
            found.append(fixed)
    return found


def qrr_mod10_valid(digits27: str) -> bool:
    if len(digits27) != 27 or not digits27.isdigit():
        return False
    carry = 0
    for ch in digits27[:26]:
        carry = QRR_MOD10_TABLE[(carry + int(ch)) % 10]
    return ((10 - carry) % 10) == int(digits27[26])


def rf_mod97_valid(ref: str) -> bool:
    cleaned = re.sub(r"[^A-Z0-9]", "", ref.upper())
    if len(cleaned) < 5 or len(cleaned) > 25 or not cleaned.startswith("RF") or not cleaned[2:4].isdigit():
        return False
    rearranged = cleaned[4:] + cleaned[:4]
    numeric = "".join(str(ord(ch) - 55) if ch.isalpha() else ch for ch in rearranged)
    return int(numeric) % 97 == 1


def parse_swiss_decimal(raw: str | float | int | Decimal | None) -> Decimal | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, Decimal):
        return raw if raw.is_finite() else None
    if isinstance(raw, (int, float)):
        try:
            d = Decimal(str(raw))
            return d if d.is_finite() else None
        except InvalidOperation:
            return None
    s = str(raw).strip()
    s = re.sub(r"^(?:CHF|EUR|SFr\.?|Fr\.?|€)\s*", "", s, flags=re.IGNORECASE)
    s = s.replace("’", "'").replace("‘", "'").replace("`", "'").replace("\u00a0", " ")
    s = re.sub(r"\.(?:—|–|-)$", ".00", s)
    s = re.sub(r",(?:-|\u2013|\u2014)$", ",00", s)
    s = s.replace("'", "").replace(" ", "")
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s:
        parts = s.split(",")
        if len(parts) == 2 and len(parts[1]) in (1, 2):
            s = f"{parts[0]}.{parts[1]}"
        else:
            s = s.replace(",", "")
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return None
    try:
        val = Decimal(m.group(0))
        return val if val.is_finite() else None
    except InvalidOperation:
        return None


def _safe_iso(y: int, m: int, d: int) -> str | None:
    if y < 100:
        y = 2000 + y if y <= 69 else 1900 + y
    if not (1990 <= y <= 2035):
        return None
    try:
        return date(y, m, d).isoformat()
    except ValueError:
        return None


def parse_multilingual_date(raw: str | None) -> str | None:
    if not raw:
        return None
    text = normalize_whitespace(raw)
    m = ISO_DATE_RE.search(text)
    if m:
        return _safe_iso(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m = DMY_NUMERIC_RE.search(text)
    if m:
        return _safe_iso(int(m.group(3)), int(m.group(2)), int(m.group(1)))
    m = DMY_TEXT_RE.search(text)
    if m:
        mon_key = m.group(2).lower().rstrip(".")
        mon = MONTH_MAP.get(mon_key) or MONTH_MAP.get(strip_accents_preserve_eszett(mon_key))
        if mon:
            return _safe_iso(int(m.group(3)), mon, int(m.group(1)))
    return None
