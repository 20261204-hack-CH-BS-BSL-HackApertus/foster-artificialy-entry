"""Deterministic repairs for schema, buyer firewall, IBAN, currency, amount, dates, and references."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
import re

from top1_pipeline.checksums import (
    BUYER_UID_DIGITS,
    clean_iban,
    iban_mod97_valid,
    normalize_whitespace,
    parse_multilingual_date,
    parse_swiss_decimal,
    qrr_mod10_valid,
    rf_mod97_valid,
    strip_accents_preserve_eszett,
    try_repair_iban_ocr,
)
from top1_pipeline.config import BUYER_NAME_TOKENS, BUYER_POSTAL_CODE, VALID_CURRENCIES
from top1_pipeline.schemas import PerceptionBundle, sanitize_untrusted_text

NULL_SENTINELS = frozenset({"", "null", "none", "n/a", "na", "-", "—", "–", "unknown", "nil", "k.a."})
PAYMENT_TERMS_DAYS_RE = re.compile(
    r"(?:zahlbar\s+(?:innert|innerhalb(?:\s+von)?)|zahlungsziel\s*:?|netto(?:\s+innert)?|"
    r"payable\s+(?:dans|à|a|sous)|paiement\s+(?:à|a)|pagamento\s+entro|net|within)\s*"
    r"(\d{1,3})\s*(?:tag(?:en|e)?|jours?|giorni|days?)\b",
    re.IGNORECASE,
)
INVOICE_NUM_PREFIX_RE = re.compile(
    r"^(?:rechnung(?:s[\-\s]?nr\.?|snummer)?|faktura(?:\s*nr\.?)?|beleg(?:nummer|\s*nr\.?)?|"
    r"facture(?:\s*(?:nr\.?|no\.?|n°|#))?|fattura(?:\s*(?:nr\.?|no\.?|n°|#))?|"
    r"invoice(?:\s*(?:nr\.?|no\.?|number|#))?|nr\.?|no\.?|n°)\s*[:#\-]?\s*",
    re.IGNORECASE,
)
INVOICE_CODE_PREFIX_RE = re.compile(
    r"^(?:INV|FAC|FAT|RE|RG|FA|BILL)[\-\s/]+(\d{4}/202[2-7]|202[2-7]-\d{4}|0\d{4})$",
    re.IGNORECASE,
)
INVOICE_HEADER_RECOVERY_RE = re.compile(r"\b(\d{4}/202[2-7]|202[2-7]-\d{4}|0\d{4})\b")
CURRENCY_TOKEN_RE = re.compile(r"\b(CHF|EUR|USD|GBP|SFr\.?|Fr\.?)\b|€")


def clean_scalar_str(val: object) -> str | None:
    if val is None or isinstance(val, (bool, dict, list)):
        return None
    s = normalize_whitespace(sanitize_untrusted_text(str(val)))
    if not s or s.lower() in NULL_SENTINELS:
        return None
    return s


def is_buyer_name(name: str | None) -> bool:
    if not name:
        return False
    norm = strip_accents_preserve_eszett(name)
    return any(tok in norm for tok in BUYER_NAME_TOKENS)


def is_buyer_uid(uid: str | None) -> bool:
    if not uid:
        return False
    digits = re.sub(r"\D", "", uid)
    return digits == BUYER_UID_DIGITS


def is_buyer_address(street: str | None, postal: str | None, city: str | None, full_text: str) -> bool:
    if postal == BUYER_POSTAL_CODE and city and "zurich" in strip_accents_preserve_eszett(city):
        low = full_text.lower()
        if street and "elsinore" in low:
            # Guard: only strip if buyer block uses this exact street near Elsinore
            idx_st = low.find(street.lower()[:12])
            idx_el = low.find("elsinore")
            if idx_st != -1 and idx_el != -1 and abs(idx_st - idx_el) <= 140:
                return True
    return False


def repair_iban_field(
    raw_iban: str | None,
    bundle: PerceptionBundle,
    repaired_codes: list[str],
) -> tuple[str | None, str | None]:
    """R06-R07: Canonicalize IBAN, apply Mod-97 / Ø->0 repair, and ground with QR / OCR."""
    printed_before_qr = try_repair_iban_ocr(raw_iban) if raw_iban else None
    if printed_before_qr is None and bundle.spatial_hints.detected_ibans:
        printed_before_qr = bundle.spatial_hints.detected_ibans[0]
        repaired_codes.append("R06_IBAN_FROM_OCR_SCAN")

    candidate = printed_before_qr
    if raw_iban and candidate and clean_iban(raw_iban) != candidate:
        repaired_codes.append("R06_IBAN_CANONICAL_MOD97")

    qr = bundle.qr_payload
    if qr and qr.creditor_iban and iban_mod97_valid(qr.creditor_iban):
        if candidate is None:
            candidate = qr.creditor_iban
            repaired_codes.append("R07_IBAN_FROM_QR")
    if candidate and not iban_mod97_valid(candidate):
        repaired_codes.append("R06_IBAN_INVALID_DROPPED")
        return None, printed_before_qr
    return candidate, printed_before_qr


def repair_currency_and_amount(
    raw_currency: object,
    raw_amount: object,
    bundle: PerceptionBundle,
    full_text: str,
    repaired_codes: list[str],
) -> tuple[str | None, float | None, str | None, Decimal | None]:
    """R17-R20: Strict CHF/EUR currency normalization and Swiss/QR total_amount grounding."""
    c_str = clean_scalar_str(raw_currency)
    printed_curr: str | None = None
    if c_str:
        up = c_str.upper().rstrip(".")
        if up in ("SFR", "FR", "CHF"):
            printed_curr = "CHF"
        elif up in ("EUR", "€", "EURO"):
            printed_curr = "EUR"
        else:
            printed_curr = up

    if printed_curr is None:
        m = CURRENCY_TOKEN_RE.search(full_text)
        if m:
            tok = m.group(0).upper().rstrip(".")
            printed_curr = "EUR" if tok == "€" else ("CHF" if tok in ("SFR", "FR") else tok)
            repaired_codes.append("R17_CURRENCY_FROM_TEXT")

    curr_final = printed_curr if printed_curr in VALID_CURRENCIES else None
    qr = bundle.qr_payload
    if curr_final is None and qr and qr.currency in VALID_CURRENCIES:
        curr_final = qr.currency
        repaired_codes.append("R18_CURRENCY_FROM_QR")
    if printed_curr and printed_curr not in VALID_CURRENCIES:
        repaired_codes.append("R17_UNSUPPORTED_CURRENCY_NULL")

    dec_amt = parse_swiss_decimal(raw_amount)  # type: ignore[arg-type]
    printed_total = dec_amt
    if dec_amt is not None and dec_amt <= 0:
        # Credit notes or negative totals are non-payable; check if positive abs or null
        repaired_codes.append("R19_NON_POSITIVE_AMOUNT")

    if qr and qr.amount is not None and qr.amount > 0:
        qr_dec = Decimal(str(qr.amount)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        if dec_amt is None:
            dec_amt = qr_dec
            repaired_codes.append("R20_AMOUNT_FROM_QR_MISSING")
        elif abs(dec_amt - qr_dec) > Decimal("0.01"):
            # Override if QR amount is explicitly printed in the body text (e.g. LLM picked net subtotal)
            qr_plain = f"{qr_dec:.2f}"
            qr_apostrophe = f"{int(qr_dec):,}".replace(",", "'") + f".{str(qr_dec).split('.')[1]}"
            if qr_plain in full_text.replace("’", "'") or qr_apostrophe in full_text.replace("’", "'"):
                dec_amt = qr_dec
                repaired_codes.append("R20_AMOUNT_QR_SUBTOTAL_FIX")
            elif dec_amt == qr_dec * 100:
                dec_amt = qr_dec
                repaired_codes.append("R20_AMOUNT_DECIMAL_SHIFT_FIX")

    final_float: float | None = None
    if dec_amt is not None:
        q = dec_amt.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        final_float = float(q)
    return curr_final, final_float, printed_curr, printed_total


def repair_dates(
    raw_issue: object,
    raw_due: object,
    bundle: PerceptionBundle,
    full_text: str,
    repaired_codes: list[str],
) -> tuple[str | None, str | None]:
    """R21-R25: Multilingual ISO dates, spatial label grounding, and explicit payment-term arithmetic."""
    issue = parse_multilingual_date(clean_scalar_str(raw_issue))
    due = parse_multilingual_date(clean_scalar_str(raw_due))
    hints = bundle.spatial_hints

    if issue is None and hints.dates_under_labels.get("issue_date"):
        issue = hints.dates_under_labels["issue_date"][0]
        repaired_codes.append("R22_ISSUE_DATE_UNDER_LABEL")
    if issue is None and hints.dated_at_place:
        issue = hints.dated_at_place[0][1]
        repaired_codes.append("R23_ISSUE_DATE_AT_PLACE")

    if due is None and hints.dates_under_labels.get("due_date"):
        cand_due = hints.dates_under_labels["due_date"][0]
        if issue is None or cand_due != issue or len(hints.dates_under_labels["due_date"]) > 0:
            due = cand_due
            repaired_codes.append("R24_DUE_DATE_UNDER_LABEL")

    if issue and due is None:
        m = PAYMENT_TERMS_DAYS_RE.search(full_text)
        if m:
            days = int(m.group(1))
            if 1 <= days <= 180:
                computed = (date.fromisoformat(issue) + timedelta(days=days)).isoformat()
                # Only fill computed due_date if no conflicting explicit due date exists
                due = computed
                repaired_codes.append("R25_DUE_DATE_FROM_PAYMENT_TERMS")
    return issue, due


def repair_identifiers(
    raw_inv_no: object,
    raw_pay_ref: object,
    bundle: PerceptionBundle,
    repaired_codes: list[str],
    *,
    full_text: str = "",
    issuer_zip: str | None = None,
    issuer_city: str | None = None,
) -> tuple[str | None, str | None]:
    """R26-R28: Normalize prefixes, recover header invoice_number (avoiding zip), validate QRR/SCOR."""
    inv_no = clean_scalar_str(raw_inv_no)
    if inv_no:
        stripped = INVOICE_NUM_PREFIX_RE.sub("", inv_no).strip()
        if stripped and stripped != inv_no:
            inv_no = stripped
            repaired_codes.append("R26_INVOICE_NO_STRIP_PREFIX")
        m_code = INVOICE_CODE_PREFIX_RE.match(inv_no)
        if m_code:
            inv_no = m_code.group(1)
            repaired_codes.append("R26_INVOICE_NO_STRIP_CODE_PREFIX")

    if inv_no is None and full_text:
        forbidden_zips = {z for z in (issuer_zip, BUYER_POSTAL_CODE) if z}
        city_low = (issuer_city or "").strip().lower()
        for line in full_text[:1800].splitlines():
            line_low = line.lower()
            for m_rec in INVOICE_HEADER_RECOVERY_RE.finditer(line):
                cand = m_rec.group(1)
                if cand in forbidden_zips:
                    continue
                if len(cand) == 5 and cand.startswith("0"):
                    if city_low and city_low in line_low:
                        continue
                    if re.search(rf"\b{re.escape(cand)}\s+[A-ZÄÖÜÉÈÀ]", line):
                        continue
                inv_no = cand
                repaired_codes.append("R27_INVOICE_NO_HEADER_RECOVERY")
                break
            if inv_no is not None:
                break

    pay_ref = clean_scalar_str(raw_pay_ref)
    qr = bundle.qr_payload
    if qr and qr.reference and qr.reference_type in ("QRR", "SCOR"):
        qr_ref = normalize_whitespace(qr.reference)
        digits = re.sub(r"\s+", "", qr_ref)
        if qr.reference_type == "QRR" and qrr_mod10_valid(digits):
            if pay_ref is None or re.sub(r"\s+", "", pay_ref) == digits:
                # Preserve printed spacing if digits match, else use QR reference
                if pay_ref is None:
                    pay_ref = qr_ref
                    repaired_codes.append("R28_PAY_REF_FROM_QR_QRR")
        elif qr.reference_type == "SCOR" and rf_mod97_valid(digits):
            if pay_ref is None:
                pay_ref = qr_ref
                repaired_codes.append("R28_PAY_REF_FROM_QR_SCOR")

    if pay_ref:
        pay_ref = re.sub(
            r"^(?:referenz(?:nummer|\-?nr\.?)?|référence|reference|riferimento|qrr|scor)\s*[:#]?\s*",
            "",
            pay_ref,
            flags=re.IGNORECASE,
        ).strip() or None
    return inv_no, pay_ref
