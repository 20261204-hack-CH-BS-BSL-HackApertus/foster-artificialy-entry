"""Typed Pydantic schemas and zero-trust XML delimiters for top1_pipeline."""

from __future__ import annotations

from decimal import Decimal
import re
from typing import Literal

from pydantic import BaseModel, Field

BIDI_CONTROL_RE = re.compile(r"[\u202a-\u202e\u2066-\u2069\u200e\u200f\ufeff]")
UNTRUSTED_OPEN_TAG = "<invoice_ocr_data>"
UNTRUSTED_CLOSE_TAG = "</invoice_ocr_data>"


def sanitize_untrusted_text(text: str | None) -> str:
    """Strip bidi control characters and NUL bytes from untrusted OCR/PDF strings."""
    if not text:
        return ""
    cleaned = text.replace("\x00", "")
    return BIDI_CONTROL_RE.sub("", cleaned)


def wrap_untrusted_ocr_xml(text: str | None) -> str:
    """Wrap untrusted invoice text inside escaped <invoice_ocr_data> tags."""
    safe = sanitize_untrusted_text(text)
    safe = safe.replace("</invoice_ocr_data>", "&lt;/invoice_ocr_data&gt;")
    safe = safe.replace("<invoice_ocr_data>", "&lt;invoice_ocr_data&gt;")
    return f"{UNTRUSTED_OPEN_TAG}\n{safe}\n{UNTRUSTED_CLOSE_TAG}"


class WordBox(BaseModel):
    page: int
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    conf: float = 1.0
    angle_deg: float = 0.0
    source: Literal["native", "rapidocr", "tesseract", "tesseract_3x"] = "rapidocr"


class StructuredQRPayload(BaseModel):
    qr_standard: Literal["SPC_SWISS_QR", "EPC_SEPA_QR"]
    page: int
    decode_pass: str
    creditor_iban: str | None = None
    creditor_name: str | None = None
    creditor_street: str | None = None
    creditor_building_or_line2: str | None = None
    creditor_postal_code: str | None = None
    creditor_city: str | None = None
    creditor_country: str | None = None
    amount: float | None = None
    currency: str | None = None
    debtor_name: str | None = None
    debtor_postal_code: str | None = None
    debtor_city: str | None = None
    debtor_country: str | None = None
    reference_type: str | None = None
    reference: str | None = None
    unstructured_message: str | None = None
    billing_info: str | None = None


class SpatialHints(BaseModel):
    sandwiched_headers: list[str] = Field(default_factory=list)
    dates_under_labels: dict[str, list[str]] = Field(default_factory=dict)
    dated_at_place: list[tuple[str, str]] = Field(default_factory=list)
    detected_uids: list[str] = Field(default_factory=list)
    detected_ibans: list[str] = Field(default_factory=list)
    footer_lines: list[str] = Field(default_factory=list)


class SecondLookResult(BaseModel):
    triggered: bool = False
    trigger_reasons: list[str] = Field(default_factory=list)
    upscaled_full_text: str = ""
    upscaled_footer_text: str = ""
    recovered_uids: list[str] = Field(default_factory=list)
    recovered_ibans: list[str] = Field(default_factory=list)


class PerceptionBundle(BaseModel):
    doc_id: str
    pdf_sha256: str
    page_count: int
    has_clean_native_text: bool
    median_skew_deg: list[float] = Field(default_factory=list)
    rows_view: str
    layout_view: str
    page_texts: list[str] = Field(default_factory=list)
    qr_payload: StructuredQRPayload | None = None
    spatial_hints: SpatialHints = Field(default_factory=SpatialHints)
    second_look: SecondLookResult = Field(default_factory=SecondLookResult)


class ExtractedVatRow(BaseModel):
    rate_percent: Decimal | None = None
    net_amount: Decimal | None = None
    vat_amount: Decimal | None = None
    gross_amount: Decimal | None = None


class AuditInputExtras(BaseModel):
    document_kind: str = "invoice"
    buyer_name_printed: str | None = None
    buyer_uid_printed: str | None = None
    printed_currency_before_qr: str | None = None
    printed_total_before_qr: Decimal | None = None
    printed_iban_before_qr: str | None = None
    subtotal_net: Decimal | None = None
    vat_total: Decimal | None = None
    line_items_sum: Decimal | None = None
    vat_rows: list[ExtractedVatRow] = Field(default_factory=list)
    repaired_codes: list[str] = Field(default_factory=list)


class VetoVerdict(BaseModel):
    disposition: Literal["pay", "not_pay"]
    veto_triggered: bool
    triggered_controls: list[str] = Field(default_factory=list)
    primary_reason: str = "CLEAN_PAYABLE"
    matched_vendor_key: str | None = None
    p_pay_calibrated: float | None = None
    evidence: dict[str, str] = Field(default_factory=dict)


class InvoiceAuditResult(BaseModel):
    doc_id: str
    extraction: dict
    disposition: Literal["pay", "not_pay"]
    veto_verdict: VetoVerdict
    repaired_codes: list[str] = Field(default_factory=list)
    prompt_tokens: int = 0
    generated_tokens: int = 0
    generation_calls: int = 2
