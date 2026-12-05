"""Checksum-triggered 3x CLAHE/Otsu Tesseract second-look and parallel PDF batch runner."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import re

import cv2
import numpy as np

from top1_pipeline.checksums import (
    SWISS_UID_CANDIDATE_RE,
    parse_swiss_decimal,
    scan_valid_ibans,
    scan_valid_swiss_uids,
    swiss_uid_mod11_valid,
)
from top1_pipeline.ocr_engine import (
    cluster_rows_page,
    deskew_word_boxes_page,
    extract_spatial_hints,
    ocr_page_words,
    render_dual_views,
)
from top1_pipeline.pdf_gate import (
    compute_pdf_sha256,
    extract_native_words_and_gate,
    render_pdf_pages_rgb,
)
from top1_pipeline.qr_decoder import decode_payment_qr_reverse
from top1_pipeline.schemas import (
    PerceptionBundle,
    SecondLookResult,
    StructuredQRPayload,
    WordBox,
    sanitize_untrusted_text,
)

AMOUNT_HINT_RE = re.compile(
    r"(?:total|gesamt|betrag|montant|totale|zahlbar|netto|ttc|chf|eur)\s*[:.]?\s*([0-9][0-9'’.,\s]{1,14})",
    re.IGNORECASE,
)


def evaluate_second_look_triggers(
    rows_view: str,
    qr_payload: StructuredQRPayload | None,
    detected_uids: list[str],
    detected_ibans: list[str],
) -> list[str]:
    reasons: list[str] = []
    for m in SWISS_UID_CANDIDATE_RE.finditer(rows_view):
        raw_digits = "".join(m.groups())
        if not (raw_digits.isdigit() and swiss_uid_mod11_valid(raw_digits)):
            reasons.append("uid_fails_swiss_mod11")
            break
    if not detected_uids and "CHE" in rows_view.upper():
        reasons.append("uid_mention_unvalidated")
    has_qr_iban = bool(qr_payload and qr_payload.creditor_iban)
    if not detected_ibans and not has_qr_iban:
        reasons.append("iban_missing_or_fails_mod97")
    has_amount = bool(qr_payload and qr_payload.amount)
    if not has_amount:
        for m in AMOUNT_HINT_RE.finditer(rows_view):
            if parse_swiss_decimal(m.group(1)) is not None:
                has_amount = True
                break
    if not has_amount:
        reasons.append("amount_missing")
    return reasons


def _upscale_clahe_otsu(rgb_crop: np.ndarray, scale: int = 3) -> np.ndarray:
    gray = cv2.cvtColor(rgb_crop, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape[:2]
    # Cap upscaled dimension so 300 DPI full pages stay fast (~3600px max height)
    eff_scale = min(float(scale), max(1.5, 4200.0 / max(1, max(h, w))))
    up = cv2.resize(
        gray,
        (max(1, int(round(w * eff_scale))), max(1, int(round(h * eff_scale)))),
        interpolation=cv2.INTER_CUBIC,
    )
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(up)
    blur = cv2.GaussianBlur(clahe, (0, 0), sigmaX=1.1)
    sharp = cv2.addWeighted(clahe, 1.55, blur, -0.55, 0)
    _, binary = cv2.threshold(sharp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def run_second_look_ocr(pages_rgb: list[np.ndarray], reasons: list[str]) -> SecondLookResult:
    if not reasons or not pages_rgb:
        return SecondLookResult(triggered=False)
    import pytesseract

    p0 = pages_rgb[0]
    h0 = p0.shape[0]
    header_crop = p0[: max(1, int(h0 * 0.36)), :]
    p_last = pages_rgb[-1]
    hl = p_last.shape[0]
    footer_crop = p_last[int(hl * 0.68) :, :]

    bin_hdr = _upscale_clahe_otsu(header_crop, scale=3)
    bin_ftr = _upscale_clahe_otsu(footer_crop, scale=3)
    hdr_txt = sanitize_untrusted_text(
        pytesseract.image_to_string(bin_hdr, lang="deu+fra+ita+eng", config="--oem 1 --psm 6")
    ).strip()
    ftr_txt = sanitize_untrusted_text(
        pytesseract.image_to_string(bin_ftr, lang="deu+fra+ita+eng", config="--oem 1 --psm 6")
    ).strip()
    combined = f"{hdr_txt}\n{ftr_txt}".strip()
    return SecondLookResult(
        triggered=True,
        trigger_reasons=reasons,
        upscaled_full_text=hdr_txt,
        upscaled_footer_text=ftr_txt,
        recovered_uids=scan_valid_swiss_uids(combined),
        recovered_ibans=scan_valid_ibans(combined),
    )


def _merge_header_logo_ocr(
    native_p0: list[WordBox], rgb_p0: np.ndarray
) -> list[WordBox]:
    """Supplement born-digital page 1 if top 25% has rasterized logo text missing in native layer."""
    h0 = float(rgb_p0.shape[0])
    top_native = [b for b in native_p0 if b.y0 <= 0.25 * h0]
    if len(top_native) >= 4:
        return native_p0
    crop = rgb_p0[: max(1, int(h0 * 0.28)), :]
    ocr_top = ocr_page_words(crop, page_idx=0)
    existing_tokens = {b.text.lower() for b in top_native}
    extra = [b for b in ocr_top if b.text.lower() not in existing_tokens]
    return extra + native_p0 if extra else native_p0


def process_invoice_pdf(doc_id: str, pdf_path: Path, dpi: int = 300) -> PerceptionBundle:
    """Run full hybrid native/OCR/deskew/QR/second-look perception on one PDF."""
    pdf_sha = compute_pdf_sha256(pdf_path)
    has_clean_native, native_pages, _ = extract_native_words_and_gate(pdf_path, dpi=dpi)
    pages_rgb = render_pdf_pages_rgb(pdf_path, dpi=dpi)
    qr_payload = decode_payment_qr_reverse(pages_rgb)

    skews: list[float] = []
    pages_rows: list[list[list[WordBox]]] = []
    widths: list[float] = []
    heights: list[float] = []

    for idx, rgb in enumerate(pages_rgb):
        h, w = float(rgb.shape[0]), float(rgb.shape[1])
        widths.append(w)
        heights.append(h)
        if has_clean_native and idx < len(native_pages) and len(native_pages[idx]) >= 8:
            words = _merge_header_logo_ocr(native_pages[idx], rgb) if idx == 0 else native_pages[idx]
            skew = 0.0
        else:
            raw_words = ocr_page_words(rgb, page_idx=idx)
            words, skew = deskew_word_boxes_page(raw_words, w, h)
        skews.append(skew)
        pages_rows.append(cluster_rows_page(words))

    rows_view, layout_view, page_texts = render_dual_views(pages_rows, widths)
    spatial_hints = extract_spatial_hints(pages_rows, heights)
    reasons = evaluate_second_look_triggers(
        rows_view, qr_payload, spatial_hints.detected_uids, spatial_hints.detected_ibans
    )
    if has_clean_native:
        reasons = [r for r in reasons if r == "uid_fails_swiss_mod11"]
    second_look = run_second_look_ocr(pages_rgb, reasons)
    for uid in second_look.recovered_uids:
        if uid not in spatial_hints.detected_uids:
            spatial_hints.detected_uids.append(uid)
    for iban in second_look.recovered_ibans:
        if iban not in spatial_hints.detected_ibans:
            spatial_hints.detected_ibans.append(iban)

    return PerceptionBundle(
        doc_id=doc_id,
        pdf_sha256=pdf_sha,
        page_count=len(pages_rgb),
        has_clean_native_text=has_clean_native,
        median_skew_deg=skews,
        rows_view=rows_view,
        layout_view=layout_view,
        page_texts=page_texts,
        qr_payload=qr_payload,
        spatial_hints=spatial_hints,
        second_look=second_look,
    )


def _worker_entry(args: tuple[str, str, str, int]) -> str:
    doc_id, pdf_str, cache_str, dpi = args
    cache_path = Path(cache_str)
    if cache_path.is_file() and cache_path.stat().st_size > 32:
        return doc_id
    bundle = process_invoice_pdf(doc_id, Path(pdf_str), dpi=dpi)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".json.tmp")
    tmp.write_text(bundle.model_dump_json(indent=2), encoding="utf-8")
    tmp.replace(cache_path)
    return doc_id


def process_pdf_batch(
    items: list[tuple[str, Path]],
    cache_dir: Path,
    workers: int = 16,
    dpi: int = 300,
) -> dict[str, PerceptionBundle]:
    """Run perception across parallel worker processes with atomic JSON caching."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(doc_id, str(pdf_path), str(cache_dir / f"{doc_id}.json"), dpi) for doc_id, pdf_path in items]
    pending = [t for t in tasks if not Path(t[2]).is_file()]
    if pending:
        if workers <= 1:
            for t in pending:
                _worker_entry(t)
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(_worker_entry, t) for t in pending]
                for fut in as_completed(futures):
                    fut.result()
    bundles: dict[str, PerceptionBundle] = {}
    for doc_id, _pdf in items:
        raw = json.loads((cache_dir / f"{doc_id}.json").read_text(encoding="utf-8"))
        bundles[doc_id] = PerceptionBundle.model_validate(raw)
    return bundles
