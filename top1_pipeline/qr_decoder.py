"""Reverse-page multi-pass SIX Swiss QR (SPC v0200) and SEPA EPC (BCD) decoder."""

from __future__ import annotations

import re

import cv2
import numpy as np

from top1_pipeline.checksums import clean_iban, iban_mod97_valid, parse_swiss_decimal
from top1_pipeline.schemas import StructuredQRPayload, sanitize_untrusted_text

COMBINED_POSTAL_CITY_RE = re.compile(r"^(?:[A-Z]{1,2}[-\s])?(\d{4,5})\s+(.+)$")


def _clean_qr_line(line: str) -> str | None:
    s = sanitize_untrusted_text(line).strip()
    return s if s else None


def _parse_qr_address(
    addr_type: str,
    name: str,
    line1: str,
    line2: str,
    postal: str,
    city: str,
    country: str,
) -> tuple[str | None, str | None, str | None, str | None, str | None, str | None]:
    c_name = _clean_qr_line(name)
    c_country = (_clean_qr_line(country) or "").upper() or None
    if addr_type == "S":
        street = _clean_qr_line(line1)
        bldg = _clean_qr_line(line2)
        return c_name, street, bldg, _clean_qr_line(postal), _clean_qr_line(city), c_country
    if addr_type == "K":
        street = _clean_qr_line(line1)
        combined = _clean_qr_line(line2) or ""
        p_code: str | None = None
        c_city: str | None = None
        m = COMBINED_POSTAL_CITY_RE.match(combined)
        if m:
            p_code, c_city = m.group(1), m.group(2).strip()
        elif combined:
            c_city = combined
        return c_name, street, None, p_code, c_city, c_country
    return c_name, None, None, None, None, c_country


def parse_swiss_spc_qr(raw_text: str, page: int, decode_pass: str) -> StructuredQRPayload | None:
    lines = [ln.rstrip("\r") for ln in raw_text.split("\n")]
    if len(lines) < 28 or lines[0].strip() != "SPC":
        return None

    def get_line(idx: int) -> str:
        return lines[idx].strip() if idx < len(lines) else ""

    raw_iban = clean_iban(get_line(3))
    iban = raw_iban if iban_mod97_valid(raw_iban) else (raw_iban or None)
    c_name, c_street, c_bldg, c_postal, c_city, c_country = _parse_qr_address(
        get_line(4).upper(),
        get_line(5),
        get_line(6),
        get_line(7),
        get_line(8),
        get_line(9),
        get_line(10),
    )
    amt_dec = parse_swiss_decimal(get_line(18))
    amount = float(amt_dec) if (amt_dec is not None and amt_dec > 0) else None
    currency = get_line(19).upper() or None

    d_name, _d_st, _d_bl, d_postal, d_city, d_country = _parse_qr_address(
        get_line(20).upper(),
        get_line(21),
        get_line(22),
        get_line(23),
        get_line(24),
        get_line(25),
        get_line(26),
    )
    ref_type = get_line(27).upper() or None
    ref_val = _clean_qr_line(get_line(28))
    if ref_type == "NON":
        ref_val = None
    unstructured = _clean_qr_line(get_line(29))
    billing = _clean_qr_line(get_line(31)) if len(lines) > 31 else None

    return StructuredQRPayload(
        qr_standard="SPC_SWISS_QR",
        page=page,
        decode_pass=decode_pass,
        creditor_iban=iban,
        creditor_name=c_name,
        creditor_street=c_street,
        creditor_building_or_line2=c_bldg,
        creditor_postal_code=c_postal,
        creditor_city=c_city,
        creditor_country=c_country,
        amount=amount,
        currency=currency,
        debtor_name=d_name,
        debtor_postal_code=d_postal,
        debtor_city=d_city,
        debtor_country=d_country,
        reference_type=ref_type,
        reference=ref_val,
        unstructured_message=unstructured,
        billing_info=billing,
    )


def parse_epc_sepa_qr(raw_text: str, page: int, decode_pass: str) -> StructuredQRPayload | None:
    lines = [ln.rstrip("\r") for ln in raw_text.split("\n")]
    if len(lines) < 7 or lines[0].strip() != "BCD":
        return None

    def get_line(idx: int) -> str:
        return lines[idx].strip() if idx < len(lines) else ""

    c_name = _clean_qr_line(get_line(5))
    raw_iban = clean_iban(get_line(6))
    iban = raw_iban if iban_mod97_valid(raw_iban) else (raw_iban or None)
    amt_raw = get_line(7).upper()
    currency: str | None = None
    amount: float | None = None
    if len(amt_raw) >= 4 and amt_raw[:3].isalpha():
        currency = amt_raw[:3]
        amt_dec = parse_swiss_decimal(amt_raw[3:])
        if amt_dec is not None and amt_dec > 0:
            amount = float(amt_dec)
    ref = _clean_qr_line(get_line(9))
    remit = _clean_qr_line(get_line(10))
    return StructuredQRPayload(
        qr_standard="EPC_SEPA_QR",
        page=page,
        decode_pass=decode_pass,
        creditor_iban=iban,
        creditor_name=c_name,
        creditor_country=iban[:2] if iban else None,
        amount=amount,
        currency=currency,
        reference_type="SCOR" if ref else "NON",
        reference=ref,
        unstructured_message=remit,
    )


def _decode_candidates_from_gray(gray: np.ndarray) -> list[str]:
    results: list[str] = []
    try:
        import zxingcpp

        barcodes = zxingcpp.read_barcodes(gray)
        for bc in barcodes:
            if bc.text:
                results.append(bc.text)
    except Exception:
        pass
    if results:
        return results
    try:
        detector = cv2.QRCodeDetector()
        ok, decoded_info, _pts, _ = detector.detectAndDecodeMulti(gray)
        if ok and decoded_info:
            results.extend([txt for txt in decoded_info if txt])
        else:
            single, _p, _ = detector.detectAndDecode(gray)
            if single:
                results.append(single)
    except Exception:
        pass
    return results


def decode_payment_qr_reverse(pages_rgb: list[np.ndarray]) -> StructuredQRPayload | None:
    """Scan pages from last to first across 1.0x, 0.5x, and adaptive threshold passes."""
    for page_idx in range(len(pages_rgb) - 1, -1, -1):
        rgb = pages_rgb[page_idx]
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        h, w = gray.shape[:2]
        half = cv2.resize(gray, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
        thresh = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 51, 11
        )
        for pass_name, img in (("1.0x_gray", gray), ("0.5x_area", half), ("adaptive_thresh", thresh)):
            for raw in _decode_candidates_from_gray(img):
                parsed = parse_swiss_spc_qr(raw, page_idx, pass_name) or parse_epc_sepa_qr(
                    raw, page_idx, pass_name
                )
                if parsed is not None:
                    return parsed
    return None
