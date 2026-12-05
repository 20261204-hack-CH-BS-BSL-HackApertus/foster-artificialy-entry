"""6-section CaseFile serializer and counterfactual twin synthesis for Auditor SFT."""

from __future__ import annotations

import copy
from datetime import date, timedelta
import json
import random

from top1_pipeline.checksums import clean_iban, iban_mod97_valid, parse_swiss_decimal
from top1_pipeline.schemas import (
    AuditInputExtras,
    PerceptionBundle,
    VetoVerdict,
    sanitize_untrusted_text,
    wrap_untrusted_ocr_xml,
)
from top1_pipeline.veto_engine import ElsinoreReadOnlyStore, evaluate_14_controls

CONTROL_NAMES: tuple[str, ...] = (
    "C01_DOCUMENT_KIND",
    "C02_BUYER_ENTITY",
    "C03_MANDATORY_FIELDS",
    "C04_DATE_ORDER",
    "C05_CURRENCY_CHECK",
    "C06_QR_VS_PRINTED_TOTAL",
    "C07_SUBTOTAL_VAT_MATH",
    "C08_SWISS_VAT_RATES",
    "C09_BLACKLIST_SCREEN",
    "C10_VENDOR_MASTER_MATCH",
    "C11_IBAN_OWNERSHIP_AND_MOD97",
    "C12_UID_MOD11_AND_REGISTRY",
    "C13_DUPLICATE_PAID_LEDGER",
    "C14_RESIDUAL_CONSISTENCY",
)


def extract_14_control_features(
    extraction: dict,
    extras: AuditInputExtras,
    bundle: PerceptionBundle,
    store: ElsinoreReadOnlyStore,
) -> tuple[list[float], VetoVerdict]:
    """Compute binary 14-control violation indicators (1.0 = violated, 0.0 = clean) + VetoVerdict."""
    verdict = evaluate_14_controls(extraction, extras, bundle, store, p_pay_calibrated=None)
    prefixes = [f"C{i:02d}_" for i in range(1, 15)]
    vec = [
        1.0 if any(ctrl.startswith(pref) for ctrl in verdict.triggered_controls) else 0.0
        for pref in prefixes
    ]
    return vec, verdict


def render_case_file_xml(
    extraction: dict,
    extras: AuditInputExtras,
    bundle: PerceptionBundle,
    store: ElsinoreReadOnlyStore,
    *,
    shuffle_seed: int | None = None,
) -> str:
    """Build deterministic 6-section CaseFile wrapped in zero-trust <invoice_ocr_data> tags."""
    vec, verdict = extract_14_control_features(extraction, extras, bundle, store)
    qr = bundle.qr_payload
    qr_summary = {
        "present": qr is not None,
        "standard": qr.qr_standard if qr else None,
        "creditor_iban": qr.creditor_iban if qr else None,
        "creditor_name": sanitize_untrusted_text(qr.creditor_name) if qr else None,
        "amount": qr.amount if qr else None,
        "currency": qr.currency if qr else None,
        "debtor_name": sanitize_untrusted_text(qr.debtor_name) if qr else None,
        "reference": sanitize_untrusted_text(qr.reference) if qr else None,
    }
    evidence_items = [
        f"E{idx + 1:02d} [{name}]: {'VIOLATION' if vec[idx] > 0.5 else 'PASS'}"
        for idx, name in enumerate(CONTROL_NAMES)
    ]
    if shuffle_seed is not None:
        rng = random.Random(shuffle_seed)
        rng.shuffle(evidence_items)

    excerpt_lines = [ln.strip() for ln in bundle.rows_view.splitlines() if ln.strip()][:28]
    payload = {
        "S1_DOCUMENT_HEADER": {
            "page_count": bundle.page_count,
            "document_kind_detected": extras.document_kind,
            "native_text_clean": bundle.has_clean_native_text,
        },
        "S2_EXTRACTED_FIELDS": extraction,
        "S3_ARITHMETIC_AND_VAT": {
            "printed_total_before_qr": str(extras.printed_total_before_qr) if extras.printed_total_before_qr is not None else None,
            "printed_currency_before_qr": extras.printed_currency_before_qr,
            "subtotal_net": str(extras.subtotal_net) if extras.subtotal_net is not None else None,
            "vat_total": str(extras.vat_total) if extras.vat_total is not None else None,
            "vat_rates_percent": [str(r.rate_percent) for r in extras.vat_rows if r.rate_percent is not None],
        },
        "S4_QR_CROSSCHECK": qr_summary,
        "S5_ELSINORE_REGISTRY_EVIDENCE": {
            "matched_vendor_key": verdict.matched_vendor_key,
            "triggered_controls": verdict.triggered_controls,
            "checks": evidence_items,
        },
        "S6_OCR_EXCERPT": "\n".join(excerpt_lines)[:1400],
    }
    serialized = json.dumps(payload, ensure_ascii=False, indent=2)
    return wrap_untrusted_ocr_xml(serialized)


def synthesize_counterfactual_not_pay(
    extraction: dict,
    extras: AuditInputExtras,
    bundle: PerceptionBundle,
    store: ElsinoreReadOnlyStore,
    rng: random.Random,
) -> tuple[dict, AuditInputExtras, PerceptionBundle, list[str]]:
    """Create a realistic counterfactual 'not_pay' twin from a clean 'pay' invoice."""
    ext_cf = copy.deepcopy(extraction)
    extras_cf = extras.model_copy(deep=True)
    bundle_cf = bundle.model_copy(deep=True)

    issuer = ext_cf.get("issuer") or {}
    payment_cf = ext_cf.setdefault("payment", {"iban": None, "reference": None})
    matches = store.match_vendor(issuer.get("uid"), payment_cf.get("iban"), issuer.get("name"))
    vk = str(matches[0]["vendor_key"]) if matches else None

    modes = ["date_inversion", "iban_hijack", "blacklist_iban", "duplicate_paid", "qr_mismatch", "bad_vat"]
    rng.shuffle(modes)
    chosen = modes[0]

    for mode in modes:
        if mode == "duplicate_paid" and vk:
            paid_for_vk = [
                p["invoice_number"]
                for p in store.paid_invoices
                if str(p.get("vendor_key")) == vk and p.get("invoice_number")
            ]
            if paid_for_vk:
                ext_cf["number"] = str(rng.choice(paid_for_vk))
                chosen = mode
                break
        elif mode == "iban_hijack":
            other_ibans = [
                clean_iban(v.get("iban"))
                for v in store.vendors
                if v.get("iban") and str(v.get("vendor_key")) != vk and iban_mod97_valid(v.get("iban"))
            ]
            if other_ibans:
                hijacked = rng.choice(other_ibans)
                payment_cf["iban"] = hijacked
                if bundle_cf.qr_payload:
                    bundle_cf.qr_payload.creditor_iban = hijacked
                chosen = mode
                break
        elif mode == "blacklist_iban" and store.bl_ibans:
            bl_ib = rng.choice(sorted(store.bl_ibans))
            payment_cf["iban"] = bl_ib
            chosen = mode
            break
        elif mode == "qr_mismatch" and bundle_cf.qr_payload and ext_cf.get("total"):
            amt = parse_swiss_decimal(ext_cf["total"]) or parse_swiss_decimal("100.00")
            if amt is not None:
                extras_cf.printed_total_before_qr = amt
                bundle_cf.qr_payload.amount = float(amt + parse_swiss_decimal("125.00"))  # type: ignore[operator]
                chosen = mode
                break
        elif mode == "date_inversion" and ext_cf.get("issued_on"):
            try:
                iss = date.fromisoformat(str(ext_cf["issued_on"]))
                ext_cf["due_on"] = (iss - timedelta(days=rng.randint(5, 30))).isoformat()
                chosen = mode
                break
            except ValueError:
                continue

    if chosen == "bad_vat":
        extras_cf.document_kind = "quote"

    verdict = evaluate_14_controls(ext_cf, extras_cf, bundle_cf, store)
    if not verdict.triggered_controls:
        extras_cf.document_kind = "delivery_note"
        verdict = evaluate_14_controls(ext_cf, extras_cf, bundle_cf, store)
    return ext_cf, extras_cf, bundle_cf, verdict.triggered_controls
