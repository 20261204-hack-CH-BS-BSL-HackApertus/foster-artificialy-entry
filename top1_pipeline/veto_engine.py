"""14-control fail-closed read-only elsinore.sqlite and Decimal VAT veto engine."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path
import re
import sqlite3
from urllib.parse import quote

from top1_pipeline.checksums import (
    SWISS_UID_CANDIDATE_RE,
    clean_iban,
    format_swiss_uid,
    iban_mod97_valid,
    normalize_swiss_uid,
    parse_swiss_decimal,
    strip_accents_preserve_eszett,
)
from top1_pipeline.config import STATUTORY_SWISS_VAT_RATES, VALID_CURRENCIES
from top1_pipeline.repairs_codes import INVOICE_CODE_PREFIX_RE
from top1_pipeline.schemas import AuditInputExtras, PerceptionBundle, VetoVerdict

LEGAL_SUFFIX_RE = re.compile(
    r"\b(?:ag|sa|gmbh|sarl|sàrl|sagl|ltd|inc|llc|kg|ohg|srl|bv|nv|se|co)\b", re.IGNORECASE
)


def _norm_company_key(name: str | None) -> str:
    if not name:
        return ""
    base = strip_accents_preserve_eszett(name)
    base = re.sub(r"[^\w\sß]", " ", base)
    base = LEGAL_SUFFIX_RE.sub(" ", base)
    return re.sub(r"\s+", " ", base).strip()


def vendor_names_compatible(printed_name: str | None, registry_name: str | None) -> bool:
    """Return True if registry_name is NULL (76/140 rows!) or shares core tokens with printed_name."""
    if not registry_name or not printed_name:
        return True
    kp, kr = _norm_company_key(printed_name), _norm_company_key(registry_name)
    if not kp or not kr or kp == kr or kp in kr or kr in kp:
        return True
    tp = {t for t in kp.split() if len(t) >= 3}
    tr = {t for t in kr.split() if len(t) >= 3}
    return bool(tp and tr and (tp & tr))


class ElsinoreReadOnlyStore:
    """Strict read-only SQLite registry handling sparse NULLs and parameterized queries."""

    def __init__(self, sqlite_path: Path) -> None:
        self.sqlite_path = sqlite_path.resolve(strict=True)
        uri = f"file:{quote(str(self.sqlite_path))}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA query_only = ON;")
            q_v = "SELECT vendor_key, name, uid, iban, country FROM vendors"
            q_b = "SELECT name, uid, iban, reason FROM blacklist"
            q_p = "SELECT vendor_key, invoice_number, issued_on, total, currency, paid_on FROM paid_invoices"
            self.vendors: list[dict] = [dict(r) for r in conn.execute(q_v)]
            self.blacklist: list[dict] = [dict(r) for r in conn.execute(q_b)]
            self.paid_invoices: list[dict] = [dict(r) for r in conn.execute(q_p)]
        finally:
            conn.close()

        self.vendor_by_key: dict[str, dict] = {}
        self.vendors_by_uid: dict[str, list[dict]] = {}
        self.vendors_by_iban: dict[str, list[dict]] = {}
        self.vendors_by_name: dict[str, list[dict]] = {}
        for v in self.vendors:
            vk = str(v["vendor_key"])
            self.vendor_by_key[vk] = v
            u = self._canon_uid(v.get("uid"))
            if u:
                self.vendors_by_uid.setdefault(u, []).append(v)
            ib = clean_iban(v.get("iban"))
            if ib:
                self.vendors_by_iban.setdefault(ib, []).append(v)
            if v.get("name"):
                nk = _norm_company_key(str(v["name"]))
                if nk:
                    self.vendors_by_name.setdefault(nk, []).append(v)

        self.bl_uids, self.bl_ibans, self.bl_names = set(), set(), set()
        for b in self.blacklist:
            if bu := self._canon_uid(b.get("uid")):
                self.bl_uids.add(bu)
            if bi := clean_iban(b.get("iban")):
                self.bl_ibans.add(bi)
            if b.get("name") and (bn := _norm_company_key(str(b["name"]))):
                self.bl_names.add(bn)

        self.paid_by_vendor_inv: dict[tuple[str, str], list[dict]] = {}
        for p in self.paid_invoices:
            vk = str(p.get("vendor_key") or "")
            inv_no = str(p.get("invoice_number") or "").strip().casefold()
            if vk and inv_no:
                self.paid_by_vendor_inv.setdefault((vk, inv_no), []).append(p)
                m_c = INVOICE_CODE_PREFIX_RE.match(inv_no)
                if m_c:
                    self.paid_by_vendor_inv.setdefault((vk, m_c.group(1).casefold()), []).append(p)

    @staticmethod
    def _canon_uid(uid: str | None) -> str:
        if not uid:
            return ""
        swiss = normalize_swiss_uid(uid, allow_ocr_zero_repair=False)
        if swiss:
            return swiss
        m_syn = SWISS_UID_CANDIDATE_RE.search(uid.strip())
        if m_syn and "".join(m_syn.groups()).isdigit():
            return format_swiss_uid("".join(m_syn.groups()))
        return re.sub(r"[^A-Z0-9]", "", uid.upper())

    def check_blacklist(self, uid: str | None, iban: str | None, name: str | None) -> bool:
        """Bug 3 fix: 3-key independent OR across uid, iban, and NFKD normalized name."""
        cu, ci, cn = self._canon_uid(uid), clean_iban(iban), _norm_company_key(name)
        return bool((cu and cu in self.bl_uids) or (ci and ci in self.bl_ibans) or (cn and cn in self.bl_names))

    def match_vendor(self, uid: str | None, iban: str | None, name: str | None) -> list[dict]:
        cu, cn, ci = self._canon_uid(uid), _norm_company_key(name), clean_iban(iban)
        if cu and cu in self.vendors_by_uid:
            return self.vendors_by_uid[cu]
        if cn and cn in self.vendors_by_name:
            return self.vendors_by_name[cn]
        if ci and ci in self.vendors_by_iban:
            return self.vendors_by_iban[ci]
        return []

    def iban_owners(self, iban: str | None) -> list[dict]:
        ci = clean_iban(iban)
        return self.vendors_by_iban.get(ci, []) if ci else []

    def is_duplicate_paid(self, vendor_key: str | None, invoice_number: str | None) -> bool:
        """Bug 3 fix: key ONLY on (vendor_key, invoice_number.strip().casefold()), ignoring issued_on."""
        if not vendor_key or not invoice_number:
            return False
        raw_k = invoice_number.strip().casefold()
        m_c = INVOICE_CODE_PREFIX_RE.match(raw_k)
        alt_k = m_c.group(1).casefold() if m_c else raw_k
        return (vendor_key, raw_k) in self.paid_by_vendor_inv or (vendor_key, alt_k) in self.paid_by_vendor_inv


def _is_valid_swiss_vat_rate(rate_pct: Decimal) -> bool:
    return any(abs(rate_pct - r) <= Decimal("0.45") for r in STATUTORY_SWISS_VAT_RATES)


def evaluate_14_controls(
    extraction: dict,
    extras: AuditInputExtras,
    bundle: PerceptionBundle,
    store: ElsinoreReadOnlyStore,
    *,
    p_pay_calibrated: float | None = None,
    pay_threshold: float = 0.50,
) -> VetoVerdict:
    """Evaluate all 14 deterministic controls + calibrated Auditor probability."""
    triggered: list[str] = []
    evidence: dict[str, str] = {}

    issuer, addr, payment = extraction.get("issuer") or {}, (extraction.get("issuer") or {}).get("address") or {}, extraction.get("payment") or {}
    name, uid, country = issuer.get("name"), issuer.get("uid"), addr.get("country")
    inv_no = extraction.get("number") if "number" in extraction else extraction.get("invoice_number")
    issue_dt = extraction.get("issued_on") if "issued_on" in extraction else extraction.get("issue_date")
    due_dt = extraction.get("due_on") if "due_on" in extraction else extraction.get("due_date")
    currency = extraction.get("currency")
    total_val = parse_swiss_decimal(extraction.get("total") if "total" in extraction else extraction.get("total_amount"))
    iban = payment.get("iban") if "iban" in payment else extraction.get("iban")
    qr = bundle.qr_payload

    # C01: Non-invoice document kind
    if extras.document_kind != "invoice":
        triggered.append("C01_NON_INVOICE_DOCUMENT")
        evidence["C01"] = extras.document_kind

    # C02: Wrong buyer entity when explicit third-party debtor is in QR
    if qr and qr.debtor_name:
        dn = strip_accents_preserve_eszett(qr.debtor_name)
        if dn and "elsinore" not in dn:
            triggered.append("C02_WRONG_BUYER_ENTITY")
            evidence["C02"] = f"qr_debtor={qr.debtor_name}"

    # C03: Mandatory payable fields
    if not name or total_val is None or total_val <= Decimal("0") or currency not in VALID_CURRENCIES or not issue_dt:
        triggered.append("C03_MISSING_MANDATORY_FIELDS")

    # C04: Impossible date ordering
    if issue_dt and due_dt:
        try:
            if date.fromisoformat(due_dt) < date.fromisoformat(issue_dt):
                triggered.append("C04_DATE_ORDER_IMPOSSIBLE")
                evidence["C04"] = f"{due_dt}<{issue_dt}"
        except ValueError:
            triggered.append("C04_DATE_INVALID")

    # C05: Unsupported or mismatched QR vs printed currency
    if extras.printed_currency_before_qr and extras.printed_currency_before_qr not in VALID_CURRENCIES:
        triggered.append("C05_UNSUPPORTED_CURRENCY")
    if qr and qr.currency and extras.printed_currency_before_qr and qr.currency != extras.printed_currency_before_qr:
        triggered.append("C05_CURRENCY_MISMATCH_QR_VS_DOC")

    # C06: QR amount vs printed total discrepancy
    if qr and qr.amount is not None and qr.amount > 0 and extras.printed_total_before_qr is not None:
        qr_dec = Decimal(str(qr.amount))
        if abs(qr_dec - extras.printed_total_before_qr) > Decimal("0.05"):
            triggered.append("C06_TOTAL_MISMATCH_QR_VS_DOC")
            evidence["C06"] = f"qr={qr_dec} vs printed={extras.printed_total_before_qr}"

    # C07: Subtotal + VAT arithmetic check
    if extras.subtotal_net is not None and extras.vat_total is not None and total_val is not None:
        expected_gross = extras.subtotal_net + extras.vat_total
        if abs(expected_gross - total_val) > Decimal("0.05") and extras.subtotal_net != total_val:
            triggered.append("C07_ARITHMETIC_MISMATCH")

    # C08: Statutory Swiss VAT rate check (+/-0.45%) scoped strictly to domestic CH invoices
    sub_val = parse_swiss_decimal(extraction.get("subtotal")) or extras.subtotal_net
    if country == "CH":
        if sub_val is not None and sub_val > Decimal("0") and total_val is not None and total_val >= sub_val:
            implied_rate = ((total_val - sub_val) / sub_val) * Decimal("100")
            if not _is_valid_swiss_vat_rate(implied_rate):
                triggered.append("C08_INVALID_SWISS_VAT_RATE")
                evidence["C08"] = f"implied_rate={implied_rate:.2f}%"
        if "C08_INVALID_SWISS_VAT_RATE" not in triggered:
            for vrow in extras.vat_rows:
                if vrow.rate_percent is not None and not _is_valid_swiss_vat_rate(vrow.rate_percent):
                    triggered.append("C08_INVALID_SWISS_VAT_RATE")
                    evidence["C08"] = f"rate={vrow.rate_percent}"
                    break

    # C09: 3-key OR Blacklist check (printed + QR)
    if store.check_blacklist(uid, iban, name) or (
        qr and store.check_blacklist(None, qr.creditor_iban, qr.creditor_name)
    ):
        triggered.append("C09_BLACKLISTED_ENTITY")

    # C10: Vendor existence & name compatibility (guarding NULL vendor.name on 76/140 rows!)
    matches = store.match_vendor(uid, iban, name)
    matched_vendor = matches[0] if len(matches) == 1 else (matches[0] if matches else None)
    matched_vk = str(matched_vendor["vendor_key"]) if matched_vendor else None
    if matched_vendor is None:
        triggered.append("C10_UNKNOWN_VENDOR")
    elif matched_vendor.get("name") and name and not vendor_names_compatible(name, str(matched_vendor["name"])):
        triggered.append("C10_VENDOR_NAME_MISMATCH")

    # C11: IBAN ownership across ALL 140 vendors + vendor IBAN match + Mod-97 + QR IBAN match
    eff_iban = clean_iban(iban)
    vendor_has_iban = bool(matched_vendor and clean_iban(matched_vendor.get("iban")))
    if not eff_iban and not vendor_has_iban:
        triggered.append("C11_NO_PAYABLE_IBAN_ANYWHERE")
    elif eff_iban and not iban_mod97_valid(eff_iban):
        triggered.append("C11_INVALID_IBAN_MOD97")
    elif eff_iban:
        owners = store.iban_owners(eff_iban)
        if owners and matched_vk and all(str(o["vendor_key"]) != matched_vk for o in owners):
            triggered.append("C11_IBAN_BELONGS_TO_OTHER_VENDOR")
        if vendor_has_iban:
            reg_iban = clean_iban(str(matched_vendor["iban"]))  # type: ignore[index]
            if reg_iban and reg_iban != eff_iban:
                triggered.append("C11_IBAN_MISMATCH_VENDOR_REGISTRY")
        if qr and qr.creditor_iban and clean_iban(qr.creditor_iban) != eff_iban:
            triggered.append("C11_IBAN_MISMATCH_QR_VS_DOC")
        if extras.printed_iban_before_qr and clean_iban(extras.printed_iban_before_qr) != eff_iban:
            triggered.append("C11_IBAN_MISMATCH_PRINTED_VS_QR")

    # C12: Vendor UID registry conflict (do NOT veto synthetic non-Mod-11 Swiss UIDs!)
    if matched_vendor and matched_vendor.get("uid") and uid:
        reg_u = store._canon_uid(str(matched_vendor["uid"]))
        doc_u = store._canon_uid(uid)
        if reg_u and doc_u and reg_u != doc_u:
            triggered.append("C12_UID_MISMATCH_VENDOR_REGISTRY")

    # C13: Duplicate paid invoice on (vendor_key, invoice_number.casefold()) ignoring issued_on
    if store.is_duplicate_paid(matched_vk, inv_no):
        triggered.append("C13_DUPLICATE_PAID_INVOICE")

    # C14: Calibrated Sovereign Apertus Auditor head veto
    if not triggered and p_pay_calibrated is not None and p_pay_calibrated < pay_threshold:
        triggered.append("C14_CALIBRATED_AUDITOR_VETO")
        evidence["C14"] = f"p_pay={p_pay_calibrated:.4f}<{pay_threshold:.4f}"

    veto = len(triggered) > 0
    return VetoVerdict(
        disposition="not_pay" if veto else "pay",
        veto_triggered=veto,
        triggered_controls=triggered,
        primary_reason=triggered[0] if triggered else "CLEAN_PAYABLE",
        matched_vendor_key=matched_vk,
        p_pay_calibrated=p_pay_calibrated,
        evidence=evidence,
    )
