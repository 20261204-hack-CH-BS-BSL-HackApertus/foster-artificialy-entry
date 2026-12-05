"""Hybrid RapidOCR + Tesseract word extraction, median deskew, spatial hints, and Dual-View renderer."""

from __future__ import annotations

import math
import re
from statistics import median

import cv2
import numpy as np

from top1_pipeline.checksums import (
    parse_multilingual_date,
    scan_valid_ibans,
    scan_valid_swiss_uids,
)
from top1_pipeline.schemas import SpatialHints, WordBox, sanitize_untrusted_text

_RAPID_ENGINE = None

ISSUE_DATE_LABELS = (
    "rechnungsdatum", "ausstellungsdatum", "belegdatum", "datum",
    "date de facture", "date facture", "date d'emission", "date d’émission",
    "data fattura", "data documento", "invoice date", "issued on", "date",
)
DUE_DATE_LABELS = (
    "falligkeitsdatum", "fälligkeitsdatum", "fallig am", "fällig am",
    "zahlbar bis", "zahlungsziel", "nettovaluta", "echeance", "échéance",
    "date d'echeance", "date d’échéance", "payable jusqu", "scadenza",
    "data scadenza", "due date", "payment due",
)
COMPANY_LEGAL_RE = re.compile(
    r"\b(?:AG|SA|GmbH|Sàrl|Sarl|Sagl|S\.A\.|S\.r\.l\.|Srl|KG|OHG|Inc\.?|Ltd\.?|LLC|BV|NV|SE|Co\.?\s*KG)\b"
)
DATED_AT_PLACE_RE = re.compile(
    r"\b([A-ZÄÖÜÉÈÊÀ][A-Za-zÄÖÜäöüéèêëàâîïôûùçß.\-\s]{1,28}?)\s*,\s*(?:den|le|il|am)?\s*"
    r"([0-3]?\d[./\-\s]+(?:[01]?\d|[A-Za-zÄÖÜäöüéèêûà]{3,10})[./\-\s]+(?:20\d{2}|19\d{2}|\d{2}))\b"
)


def _get_rapid_engine():
    global _RAPID_ENGINE
    if _RAPID_ENGINE is None:
        try:
            from rapidocr_onnxruntime import RapidOCR

            _RAPID_ENGINE = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1)
        except Exception:
            _RAPID_ENGINE = False
    return _RAPID_ENGINE if _RAPID_ENGINE is not False else None


def ocr_page_words(rgb: np.ndarray, page_idx: int) -> list[WordBox]:
    """Run RapidOCR (with quad angle estimation) and fallback to Tesseract 5.5."""
    engine = _get_rapid_engine()
    boxes: list[WordBox] = []
    if engine is not None:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        result, _ = engine(bgr)
        for item in result or []:
            quad, raw_txt, conf = item[0], str(item[1]), float(item[2])
            txt = sanitize_untrusted_text(raw_txt).strip()
            if not txt or conf < 0.25:
                continue
            xs = [ float(pt[0]) for pt in quad ]
            ys = [ float(pt[1]) for pt in quad ]
            dx = float(quad[1][0]) - float(quad[0][0])
            dy = float(quad[1][1]) - float(quad[0][1])
            angle = math.degrees(math.atan2(dy, dx)) if abs(dx) > 4.0 else 0.0
            boxes.append(
                WordBox(
                    page=page_idx,
                    text=txt,
                    x0=min(xs),
                    y0=min(ys),
                    x1=max(xs),
                    y1=max(ys),
                    conf=conf,
                    angle_deg=angle,
                    source="rapidocr",
                )
            )
    if len(boxes) >= 6:
        return boxes
    return tesseract_page_words(rgb, page_idx)


def tesseract_page_words(rgb: np.ndarray, page_idx: int) -> list[WordBox]:
    import pytesseract

    data = pytesseract.image_to_data(
        rgb,
        lang="deu+fra+ita+eng",
        config="--oem 1 --psm 6",
        output_type=pytesseract.Output.DICT,
    )
    boxes: list[WordBox] = []
    n = len(data.get("text", []))
    for i in range(n):
        txt = sanitize_untrusted_text(data["text"][i]).strip()
        conf_raw = float(data["conf"][i]) if str(data["conf"][i]) != "-1" else -1.0
        if not txt or conf_raw < 20.0:
            continue
        x = float(data["left"][i])
        y = float(data["top"][i])
        w = max(1.0, float(data["width"][i]))
        h = max(1.0, float(data["height"][i]))
        boxes.append(
            WordBox(
                page=page_idx, text=txt, x0=x, y0=y, x1=x + w, y1=y + h,
                conf=min(1.0, conf_raw / 100.0), source="tesseract",
            )
        )
    return boxes


def deskew_word_boxes_page(
    boxes: list[WordBox], width: float, height: float
) -> tuple[list[WordBox], float]:
    """Rotate word coordinates around page center when |median_angle| > 0.2 deg."""
    angles = [
        b.angle_deg for b in boxes
        if (b.x1 - b.x0) >= 40.0 and -12.0 <= b.angle_deg <= 12.0 and b.angle_deg != 0.0
    ]
    skew = float(median(angles)) if len(angles) >= 5 else 0.0
    if abs(skew) <= 0.2:
        return boxes, 0.0
    rad = math.radians(-skew)
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    cx, cy = width / 2.0, height / 2.0
    rotated: list[WordBox] = []
    for b in boxes:
        mx, my = (b.x0 + b.x1) / 2.0 - cx, (b.y0 + b.y1) / 2.0 - cy
        rx, ry = mx * cos_a - my * sin_a + cx, mx * sin_a + my * cos_a + cy
        hw, hh = (b.x1 - b.x0) / 2.0, (b.y1 - b.y0) / 2.0
        rotated.append(b.model_copy(update={"x0": rx - hw, "y0": ry - hh, "x1": rx + hw, "y1": ry + hh}))
    return rotated, round(skew, 3)


def cluster_rows_page(boxes: list[WordBox]) -> list[list[WordBox]]:
    if not boxes:
        return []
    heights = [max(6.0, b.y1 - b.y0) for b in boxes]
    tol = max(8.0, float(median(heights)) * 0.48)
    ordered = sorted(boxes, key=lambda b: ((b.y0 + b.y1) / 2.0, b.x0))
    rows: list[list[WordBox]] = []
    row_centers: list[float] = []
    for b in ordered:
        cy = (b.y0 + b.y1) / 2.0
        placed = False
        for idx, r_cy in enumerate(row_centers):
            if abs(cy - r_cy) <= tol:
                rows[idx].append(b)
                row_centers[idx] = (r_cy * (len(rows[idx]) - 1) + cy) / len(rows[idx])
                placed = True
                break
        if not placed:
            rows.append([b])
            row_centers.append(cy)
    for row in rows:
        row.sort(key=lambda b: b.x0)
    return rows


def render_dual_views(
    pages_rows: list[list[list[WordBox]]], page_widths: list[float], cols: int = 120
) -> tuple[str, str, list[str]]:
    """Build reading-order rows_view and 120-column proportional layout_view."""
    rows_chunks: list[str] = []
    layout_chunks: list[str] = []
    per_page_texts: list[str] = []
    for p_idx, rows in enumerate(pages_rows):
        width = max(1.0, page_widths[p_idx] if p_idx < len(page_widths) else 2480.0)
        p_rows: list[str] = []
        p_layout: list[str] = [f"=== PAGE {p_idx + 1} ==="]
        for row in rows:
            p_rows.append(" ".join(b.text for b in row))
            canvas = [" "] * cols
            cursor = 0
            for b in row:
                target_col = min(cols - 1, max(cursor, int(round((b.x0 / width) * (cols - 1)))))
                txt = b.text
                end_col = min(cols, target_col + len(txt))
                for k, ch in enumerate(txt[: end_col - target_col]):
                    canvas[target_col + k] = ch
                cursor = min(cols - 1, end_col + 1)
            p_layout.append("".join(canvas).rstrip())
        page_plain = "\n".join(p_rows)
        per_page_texts.append(page_plain)
        rows_chunks.append(f"=== PAGE {p_idx + 1} ===\n{page_plain}".strip())
        layout_chunks.append("\n".join(p_layout).strip())
    return "\n\n".join(rows_chunks), "\n\n".join(layout_chunks), per_page_texts


def _x_overlap_ratio(a0: float, a1: float, b0: float, b1: float) -> float:
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    denom = max(1.0, min(a1 - a0, b1 - b0))
    return inter / denom


def extract_spatial_hints(
    pages_rows: list[list[list[WordBox]]], page_heights: list[float]
) -> SpatialHints:
    """Extract sandwiched 2/3-line headers, dates under labels, and dated_at_place."""
    sandwiched: list[str] = []
    dates_map: dict[str, list[str]] = {"issue_date": [], "due_date": []}
    dated_place: list[tuple[str, str]] = []
    all_text_lines: list[str] = []
    footer_lines: list[str] = []

    if pages_rows:
        h0 = max(1.0, page_heights[0] if page_heights else 3508.0)
        top_rows = [r for r in pages_rows[0] if r and r[0].y0 <= 0.35 * h0]
        for idx in range(len(top_rows) - 1):
            r1, r2 = top_rows[idx], top_rows[idx + 1]
            t1 = " ".join(b.text for b in r1).strip()
            t2 = " ".join(b.text for b in r2).strip()
            h_est = max(10.0, r1[0].y1 - r1[0].y0)
            if abs(r1[0].x0 - r2[0].x0) <= 65.0 and (r2[0].y0 - r1[0].y1) <= 2.4 * h_est:
                joined2 = f"{t1} {t2}".strip()
                if COMPANY_LEGAL_RE.search(joined2) and len(joined2) <= 85:
                    if joined2 not in sandwiched:
                        sandwiched.append(joined2)
                if idx + 2 < len(top_rows):
                    r3 = top_rows[idx + 2]
                    t3 = " ".join(b.text for b in r3).strip()
                    if abs(r2[0].x0 - r3[0].x0) <= 65.0 and (r3[0].y0 - r2[0].y1) <= 2.4 * h_est:
                        joined3 = f"{t1} {t2} {t3}".strip()
                        if COMPANY_LEGAL_RE.search(t2 + " " + t3) and len(joined3) <= 95:
                            if joined3 not in sandwiched:
                                sandwiched.append(joined3)

    for p_idx, rows in enumerate(pages_rows):
        p_h = max(1.0, page_heights[p_idx] if p_idx < len(page_heights) else 3508.0)
        for r_idx, row in enumerate(rows):
            line_str = " ".join(b.text for b in row)
            all_text_lines.append(line_str)
            if row and row[0].y0 >= 0.72 * p_h:
                footer_lines.append(line_str)
            for m in DATED_AT_PLACE_RE.finditer(line_str):
                city_cand = m.group(1).strip(" ,.-")
                iso = parse_multilingual_date(m.group(2))
                if iso and len(city_cand) >= 2 and not any(ch.isdigit() for ch in city_cand):
                    pair = (city_cand, iso)
                    if pair not in dated_place:
                        dated_place.append(pair)
            low_line = line_str.lower()
            for role, vocab in (("due_date", DUE_DATE_LABELS), ("issue_date", ISSUE_DATE_LABELS)):
                if not any(lbl in low_line for lbl in vocab):
                    continue
                for b in row:
                    if any(lbl in b.text.lower() for lbl in vocab) or len(row) <= 4:
                        lx0 = row[0].x0 if len(row) <= 4 else b.x0
                        lx1 = row[-1].x1 if len(row) <= 4 else max(b.x1, b.x0 + 180.0)
                        ly1 = b.y1
                        h_row = max(12.0, b.y1 - b.y0)
                        for next_r in rows[r_idx + 1 : r_idx + 4]:
                            if not next_r or (next_r[0].y0 - ly1) > 3.8 * h_row:
                                continue
                            for nb in next_r:
                                if _x_overlap_ratio(lx0, lx1, nb.x0, nb.x1) >= 0.35:
                                    iso = parse_multilingual_date(nb.text)
                                    if not iso:
                                        iso = parse_multilingual_date(" ".join(w.text for w in next_r))
                                    if iso and iso not in dates_map[role]:
                                        dates_map[role].append(iso)

    joined_all = "\n".join(all_text_lines)
    return SpatialHints(
        sandwiched_headers=sandwiched[:6],
        dates_under_labels=dates_map,
        dated_at_place=dated_place[:6],
        detected_uids=scan_valid_swiss_uids(joined_all),
        detected_ibans=scan_valid_ibans(joined_all),
        footer_lines=footer_lines[-20:],
    )
