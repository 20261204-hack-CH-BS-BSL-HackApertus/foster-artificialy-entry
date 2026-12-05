"""PDF SHA-256 hashing, pypdfium2 native text gate, and 300 DPI RGB rendering."""

from __future__ import annotations

import hashlib
from pathlib import Path
import re

import numpy as np

from top1_pipeline.schemas import WordBox, sanitize_untrusted_text


def compute_pdf_sha256(pdf_path: Path) -> str:
    h = hashlib.sha256()
    with pdf_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _split_rect_tokens(
    raw: str,
    page_idx: int,
    left: float,
    bottom: float,
    right: float,
    top: float,
    h_pt: float,
    scale: float,
) -> list[WordBox]:
    text = sanitize_untrusted_text(raw).strip()
    if not text:
        return []
    x0 = max(0.0, left * scale)
    x1 = max(x0 + 1.0, right * scale)
    y0 = max(0.0, (h_pt - top) * scale)
    y1 = max(y0 + 1.0, (h_pt - bottom) * scale)
    tokens = [tok for tok in re.split(r"\s+", text) if tok]
    if len(tokens) <= 1:
        return [WordBox(page=page_idx, text=text, x0=x0, y0=y0, x1=x1, y1=y1, conf=1.0, source="native")]
    total_chars = max(1, sum(len(t) for t in tokens) + len(tokens) - 1)
    width = x1 - x0
    boxes: list[WordBox] = []
    cursor = x0
    for tok in tokens:
        seg_w = width * (len(tok) / total_chars)
        boxes.append(
            WordBox(
                page=page_idx,
                text=tok,
                x0=cursor,
                y0=y0,
                x1=max(cursor + 1.0, cursor + seg_w),
                y1=y1,
                conf=1.0,
                source="native",
            )
        )
        cursor += width * ((len(tok) + 1) / total_chars)
    return boxes


def extract_native_words_and_gate(pdf_path: Path, dpi: int = 300) -> tuple[bool, list[list[WordBox]], list[str]]:
    """Extract native PDF word boxes via pypdfium2 and evaluate clean-text gate."""
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(str(pdf_path))
    scale = dpi / 72.0
    pages_words: list[list[WordBox]] = []
    page_texts: list[str] = []
    raw_chunks: list[str] = []
    try:
        for page_idx in range(len(doc)):
            page = doc[page_idx]
            _w_pt, h_pt = page.get_size()
            textpage = page.get_textpage()
            full_page_text = sanitize_untrusted_text(textpage.get_text_range())
            page_texts.append(full_page_text)
            raw_chunks.append(full_page_text)
            n_rects = textpage.count_rects()
            words: list[WordBox] = []
            for r_idx in range(n_rects):
                left, bottom, right, top = textpage.get_rect(r_idx)
                snippet = textpage.get_text_bounded(left=left, bottom=bottom, right=right, top=top)
                words.extend(_split_rect_tokens(snippet, page_idx, left, bottom, right, top, h_pt, scale))
            pages_words.append(words)
            textpage.close()
            page.close()
    finally:
        doc.close()

    joined = " ".join(raw_chunks)
    non_ws = sum(1 for c in joined if not c.isspace())
    alnum = sum(1 for c in joined if c.isalnum())
    has_replacement = "\ufffd" in joined
    alnum_ratio = (alnum / non_ws) if non_ws > 0 else 0.0
    has_clean_native = (non_ws >= 160) and (not has_replacement) and (alnum_ratio >= 0.45)
    return has_clean_native, pages_words, page_texts


def render_pdf_pages_rgb(pdf_path: Path, dpi: int = 300) -> list[np.ndarray]:
    """Render every PDF page at 300 DPI into an RGB uint8 ndarray."""
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(str(pdf_path))
    scale = dpi / 72.0
    images: list[np.ndarray] = []
    try:
        for page_idx in range(len(doc)):
            page = doc[page_idx]
            bitmap = page.render(scale=scale, rotation=0)
            pil_image = bitmap.to_pil().convert("RGB")
            images.append(np.asarray(pil_image, dtype=np.uint8))
            bitmap.close()
            page.close()
    finally:
        doc.close()
    return images
