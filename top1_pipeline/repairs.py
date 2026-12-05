"""Orchestrator for R01-R28 deterministic grounding repairs and Pydantic schema canonicalization."""

from __future__ import annotations

from decimal import Decimal
import json
import re
import sqlite3
from pathlib import Path
from urllib.parse import quote

from utils.models import InvoiceExtraction

from top1_pipeline.checksums import (
    clean_iban,
    normalize_swiss_uid,
    parse_swiss_decimal,
    strip_accents_preserve_eszett,
)
from top1_pipeline.repairs_codes import (
    clean_scalar_str,
    repair_currency_and_amount,
    repair_dates,
    repair_iban_field,
    repair_identifiers,
)
from top1_pipeline.repairs_text import (
    repair_issuer_address,
    repair_issuer_name,
    repair_issuer_uid,
)
from top1_pipeline.schemas import AuditInputExtras, ExtractedVatRow, PerceptionBundle

SUBTOTAL_RE = re.compile(
    r"(?:zwischensumme|subtotal|nettobetrag|total\s+ht|montant\s+ht|imponibile|net\s+amount)"
    r"\s*[:.]?\s*(?:CHF|EUR|SFr\.?)?\s*([0-9][0-9'’.,]{1,14})",
    re.IGNORECASE,
)
VAT_LINE_RE = re.compile(
    r"(?:mwst|tva|iva|vat|ust|mehrwertsteuer)[^\n\d]{0,18}(\d{1,2}[.,]\d{1,2})\s*%"
    r"[^\n\d]{0,24}([0-9][0-9'’.,]{1,14})",
    re.IGNORECASE,
)
DOC_KIND_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("quote", re.compile(r"\b(?:offerte|angebot|kostenvoranschlag|devis|preventivo|quotation|pro[\-\s]?forma)\b", re.I)),
    ("delivery_note", re.compile(r"\b(?:lieferschein|bon\s+de\s+livraison|bolla\s+di\s+consegna|delivery\s+note|packing\s+slip)\b", re.I)),
    ("order_confirmation", re.compile(r"\b(?:auftragsbestätigung|auftragsbestaetigung|confirmation\s+de\s+commande|conferma\s+d'ordine|order\s+confirmation|bestellung|bon\s+de\s+commande)\b", re.I)),
    ("credit_note", re.compile(r"\b(?:gutschrift|avoir|nota\s+di\s+credito|credit\s+note)\b", re.I)),
    ("statement", re.compile(r"\b(?:kontoauszug|kontoblatt|relevé\s+de\s+compte|estratto\s+conto|account\s+statement)\b", re.I)),
)
INVOICE_HEADER_RE = re.compile(
    r"\b(?:rechnung|faktura|schlussrechnung|teilrechnung|facture|fattura|invoice|honorarnote|gebührenrechnung)\b",
    re.IGNORECASE,
)


class VendorLookupHint:
    """Lightweight read-only vendor index for R12 accent grounding (never fabricates fields)."""

    def __init__(self, sqlite_path: Path | None = None) -> None:
        self.by_uid: dict[str, dict] = {}
        self.by_iban: dict[str, dict] = {}
        if sqlite_path and sqlite_path.is_file():
            uri = f"file:{quote(str(sqlite_path.resolve()))}?mode=ro"
            conn = sqlite3.connect(uri, uri=True)
            conn.row_factory = sqlite3.Row
            try:
                conn.execute("PRAGMA query_only = ON;")
                for row in conn.execute(
                    "SELECT vendor_key, name, uid, iban, country FROM vendors"
                ):
                    d = dict(row)
                    uid = normalize_swiss_uid(d.get("uid")) or clean_scalar_str(d.get("uid"))
                    if uid:
                        self.by_uid[uid.upper()] = d
                    iban = clean_iban(d.get("iban"))
                    if iban:
                        self.by_iban[iban] = d
            finally:
                conn.close()

    def find_vendor_name(self, uid: str | None, iban: str | None) -> str | None:
        if uid and uid.upper() in self.by_uid:
            # Guard NULL vendor name (76/140 rows in elsinore.sqlite)
            name = self.by_uid[uid.upper()].get("name")
            if name:
                return str(name)
        if iban and clean_iban(iban) in self.by_iban:
            name = self.by_iban[clean_iban(iban)].get("name")
            if name:
                return str(name)
        return None


def parse_llm_json_lenient(raw_text: str) -> tuple[dict, bool]:
    """Extract first valid JSON object from model completion without raising."""
    if not raw_text:
        return {}, False
    s = raw_text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.IGNORECASE | re.DOTALL).strip()
    start = s.find("{")
    end = s.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return {}, False
    candidate = s[start : end + 1]
    for attempt in (candidate, re.sub(r",\s*([}\]])", r"\1", candidate)):
        try:
            obj = json.loads(attempt)
            if isinstance(obj, dict):
                return obj, True
        except Exception:
            continue
    return {}, False


def _extract_audit_extras_from_text(
    full_text: str,
    printed_curr: str | None,
    printed_total: object,
    printed_iban: str | None,
    repaired_codes: list[str],
) -> AuditInputExtras:
    header_slice = full_text[:1200]
    doc_kind = "invoice"
    has_inv_word = bool(INVOICE_HEADER_RE.search(header_slice))
    for kind, pat in DOC_KIND_PATTERNS:
        if pat.search(header_slice) and not has_inv_word:
            doc_kind = kind
            break

    sub_m = SUBTOTAL_RE.search(full_text)
    subtotal = parse_swiss_decimal(sub_m.group(1)) if sub_m else None
    vat_rows: list[ExtractedVatRow] = []
    for vm in VAT_LINE_RE.finditer(full_text):
        rate = parse_swiss_decimal(vm.group(1))
        v_amt = parse_swiss_decimal(vm.group(2))
        if rate is not None and v_amt is not None:
            vat_rows.append(ExtractedVatRow(rate_percent=rate, vat_amount=v_amt))
    vat_sum = sum((r.vat_amount for r in vat_rows if r.vat_amount is not None), Decimal("0"))
    return AuditInputExtras(
        document_kind=doc_kind,
        printed_currency_before_qr=printed_curr,
        printed_total_before_qr=parse_swiss_decimal(printed_total),  # type: ignore[arg-type]
        printed_iban_before_qr=printed_iban,
        subtotal_net=subtotal,
        vat_total=vat_sum if vat_rows else None,
        vat_rows=vat_rows,
        repaired_codes=list(repaired_codes),
    )


def repair_extraction(
    raw_pred: dict | None,
    bundle: PerceptionBundle,
    vendor_hint: VendorLookupHint | None = None,
) -> tuple[dict, AuditInputExtras]:
    """Run R01-R28 repairs and return canonical InvoiceExtraction dict + AuditInputExtras."""
    repaired_codes: list[str] = []
    pred = raw_pred if isinstance(raw_pred, dict) else {}
    raw_issuer = pred.get("issuer") if isinstance(pred.get("issuer"), dict) else {}
    raw_addr = raw_issuer.get("address") if isinstance(raw_issuer.get("address"), dict) else {}
    raw_payment = pred.get("payment") if isinstance(pred.get("payment"), dict) else {}

    full_text = "\n".join(
        part
        for part in (
            bundle.rows_view,
            bundle.second_look.upscaled_full_text,
            bundle.second_look.upscaled_footer_text,
        )
        if part
    )

    raw_iban_val = raw_payment.get("iban") if "iban" in raw_payment else pred.get("iban")
    raw_ref_val = raw_payment.get("reference") if "reference" in raw_payment else pred.get("payment_reference")
    raw_total_val = pred.get("total") if "total" in pred else pred.get("total_amount")
    raw_sub_val = pred.get("subtotal")
    raw_issued_val = pred.get("issued_on") if "issued_on" in pred else pred.get("issue_date")
    raw_due_val = pred.get("due_on") if "due_on" in pred else pred.get("due_date")
    raw_num_val = pred.get("number") if "number" in pred else pred.get("invoice_number")

    iban, printed_iban = repair_iban_field(clean_scalar_str(raw_iban_val), bundle, repaired_codes)
    uid = repair_issuer_uid(raw_issuer.get("uid"), bundle, full_text, repaired_codes)
    v_name = vendor_hint.find_vendor_name(uid, iban) if vendor_hint else None
    name = repair_issuer_name(raw_issuer.get("name"), bundle, v_name, repaired_codes)
    address = repair_issuer_address(raw_addr, bundle, full_text, uid, iban, repaired_codes)
    currency, total_amount, printed_curr, printed_total = repair_currency_and_amount(
        pred.get("currency"), raw_total_val, bundle, full_text, repaired_codes
    )
    sub_dec = parse_swiss_decimal(raw_sub_val)  # type: ignore[arg-type]
    subtotal_float = float(round(sub_dec, 2)) if sub_dec is not None else None
    issued_on, due_on = repair_dates(raw_issued_val, raw_due_val, bundle, full_text, repaired_codes)
    inv_number, pay_ref = repair_identifiers(
        raw_num_val,
        raw_ref_val,
        bundle,
        repaired_codes,
        full_text=full_text,
        issuer_zip=address.get("zip"),
        issuer_city=address.get("city"),
    )

    candidate = {
        "number": inv_number,
        "issued_on": issued_on,
        "due_on": due_on,
        "currency": currency,
        "issuer": {
            "name": name,
            "uid": uid,
            "address": address,
        },
        "subtotal": subtotal_float,
        "total": total_amount,
        "payment": {
            "iban": iban,
            "reference": pay_ref,
        },
    }
    validated = InvoiceExtraction.model_validate(candidate)
    canonical = validated.model_dump(mode="json")
    extras = _extract_audit_extras_from_text(
        full_text, printed_curr, printed_total, printed_iban, repaired_codes
    )
    if subtotal_float is not None and extras.subtotal_net is None:
        extras.subtotal_net = Decimal(str(subtotal_float))
    return canonical, extras
