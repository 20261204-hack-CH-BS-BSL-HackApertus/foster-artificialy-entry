"""Collect private invoice geometry and independent cell OCR from the same visible page pixels."""
from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path
import re
import tempfile
import time

from geometry_roles import BLACK, HEADER, _annotate, _physical_lines, _segments
from pages import MAX_PAGES, MAX_PDF_BYTES, OCR_LANGUAGES, PageReadError, _run
from run import snapshot


MODES = (6, 11)
MAX_SIDE = 2400
MAX_TSV_BYTES = 2 * 1024**2
MAX_TSV_WORDS = 4500
MAX_CAPTURE_WORDS = 60000
MAX_CROPS_PER_PAGE = 12
MAX_CROPS = 48
DOCUMENT_SECONDS = 300
CROP_SECONDS = 70
TSV_HEADER = b"level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"
ID_PREFIX = re.compile(r"(?<![A-Za-z0-9])(?:C[ .-]*H(?:[ .-]*E)?|L[ .-]*I)(?=[\s.\d/-]|$)"
                       r"|(?<![A-Za-z0-9])[A-Za-z]{2}\s*\d{2}(?=[ .\dA-Za-z/-]|$)", re.I)
ID_ROLES = {"uid", "iban"}


def _page_count(pdf, folder, deadline):
    raw = _run(["pdfinfo", str(pdf)], folder, deadline)
    matches = re.findall(rb"^Pages:[ \t]+([0-9]{1,4})[ \t]*\r?$", raw, re.MULTILINE)
    if len(matches) != 1 or not 1 <= int(matches[0]) <= MAX_PAGES:
        raise PageReadError("Invalid visible page count.")
    return int(matches[0])


def _raster(path):
    if not 0 < path.stat().st_size <= MAX_SIDE**2 + 128:
        raise PageReadError("Rendered page exceeds the pixel budget.")
    image = path.read_bytes()
    header = HEADER.match(image)
    if not header:
        raise PageReadError("Invalid grayscale raster.")
    width, height = map(int, header.groups())
    pixels = image[header.end():]
    if not 1 <= min(width, height) <= max(width, height) <= MAX_SIDE or len(pixels) != width * height:
        raise PageReadError("Invalid grayscale raster dimensions.")
    return width, height, pixels


def _validate_tsv(tsv, width, height):
    lines = tsv.splitlines()
    if len(tsv) > MAX_TSV_BYTES or not lines or lines[0] != TSV_HEADER:
        raise PageReadError("Invalid OCR geometry header or size.")
    count = 0
    for row in lines[1:]:
        fields = row.split(b"\t", 11)
        if len(fields) != 12 or fields[0] not in {b"1", b"2", b"3", b"4", b"5"} or fields[1] != b"1":
            raise PageReadError("Invalid OCR page or row shape.")
        if fields[0] != b"5" or not fields[11].strip():
            continue
        count += 1
        if count > MAX_TSV_WORDS:
            raise PageReadError("OCR geometry exceeds the per-page word budget.")
        try:
            x, y, w, h = map(int, fields[6:10])
            conf = float(fields[10])
            word = fields[11].decode("utf-8")
        except (ValueError, UnicodeError):
            raise PageReadError("Invalid OCR word measurement.") from None
        if (min(x, y) < 0 or min(w, h) <= 0 or x + w > width or y + h > height
                or not isfinite(conf) or not -1 <= conf <= 100 or len(word) > 2048
                or any(ord(c) < 32 for c in word)):
            raise PageReadError("OCR word outside the page or evidence budget.")
    return count


def _rows(tsv, number, width, height, black):
    rows = []
    for line, words in enumerate(_physical_lines(tsv), 1):
        segments = _segments(words, width)
        rows.append({"page": number, "line": line, "text": " ".join(w["text"] for w in words),
                     "words": words, "segments": segments, "roles": sorted({r for s in segments for r in s["roles"]})})
    _annotate(rows, width, height, black)
    return rows


def _capture_page(pdf, number, folder, deadline):
    prefix = folder / f"page-{number}"
    _run(["pdftoppm", "-f", str(number), "-l", str(number), "-singlefile", "-gray", "-cropbox",
          "-scale-to", str(MAX_SIDE), str(pdf), str(prefix)], folder, deadline)
    raster = prefix.with_suffix(".pgm")
    width, height, pixels = _raster(raster)
    black = pixels.translate(BLACK)
    modes, words = {}, 0
    for mode in MODES:
        tsv = _run(["tesseract", str(raster), "stdout", "-l", "+".join(OCR_LANGUAGES),
                    "--psm", str(mode), "tsv"], folder, deadline, limit=MAX_TSV_BYTES)
        words += _validate_tsv(tsv, width, height)
        modes[str(mode)] = _rows(tsv, number, width, height, black)
    return {"page": number, "width": width, "height": height, "modes": modes}, raster, words


def _near(a, b):
    height = max(a["h"], b["h"])
    separation = max(0, a["x"] - b["x"] - b["w"], b["x"] - a["x"] - a["w"])
    return separation <= 12 * height and abs(a["y"] - b["y"]) <= 4 * height


def _priority(cell, anchors):
    text = cell["text"]
    digits = sum(c.isdigit() for c in text)
    prefix = ID_PREFIX.search(text) is not None
    if prefix and digits >= 3:
        return 0
    if set(cell["roles"]) & ID_ROLES or prefix or digits >= 8:
        return 1
    if (digits >= 2 or re.fullmatch(r"[A-Z0-9][A-Z0-9 .-]{2,25}", text)) and any(_near(cell, a) for a in anchors):
        return 2
    return None


def _box(cell, width, height):
    x, y, w, h = (cell[k] for k in ("x", "y", "w", "h"))
    dx, dy = max(8, h // 2), max(3, h // 4)
    left, top = max(0, x - dx), max(0, y - dy)
    return (left, top, min(width, x + w + dx) - left, min(height, y + h + dy) - top)


def _crop_targets(pages):
    targets, priorities = defaultdict(list), {}
    for page in pages:
        for rows in page["modes"].values():
            for index, row in enumerate(rows):
                nearby = rows[max(0, index - 2):index + 3]
                anchors = [s for r in nearby for s in r["segments"]
                           if set(s["roles"]) & ID_ROLES or ID_PREFIX.search(s["text"])]
                for cell in row["segments"]:
                    cell.update(crop_box=None, crop_text=None, crop_status="not_requested")
                    priority = _priority(cell, anchors)
                    if priority is None:
                        continue
                    box = _box(cell, page["width"], page["height"])
                    key = (page["page"], box)
                    # The same pixel rectangle needs only one independent reread across both layouts.
                    targets[key].append(cell)
                    priorities[key] = min(priority, priorities.get(key, priority))
                    cell.update(crop_box=list(box), crop_status="budget_exhausted")
    return targets, priorities


def _crop_text(raster, width, box, folder, deadline):
    x, y, w, h = box
    crop = folder / "cell.pgm"
    with crop.open("wb") as out:
        out.write(f"P5\n{w} {h}\n255\n".encode("ascii"))
        for line in range(y, y + h):
            offset = width * line + x
            out.write(raster[offset:offset + w])
    try:
        raw = _run(["tesseract", str(crop), "stdout", "-l", "+".join(OCR_LANGUAGES), "--psm", "7"],
                   folder, deadline, limit=8192)
        # PSM7 provides a second observation of one physical line independently of TSV tokenization.
        text = raw.decode("utf-8").strip()
        if any(ord(c) < 32 and c not in "\r\n\t" for c in text):
            return None, "read_failure"
        return (text, "read") if text else (None, "unreadable")
    except (PageReadError, UnicodeError):
        return None, "read_failure"
    finally:
        crop.unlink(missing_ok=True)


def _reread_cells(pages, rasters, folder, deadline):
    targets, priorities = _crop_targets(pages)
    by_page, scheduled = defaultdict(list), 0
    # Bind rereads to physical rectangles before applying document/page budgets.
    for page, box in sorted(targets, key=lambda k: (priorities[k], k[0], k[1][1], k[1][0])):
        if scheduled == MAX_CROPS:
            break
        if len(by_page[page]) < MAX_CROPS_PER_PAGE:
            by_page[page].append(box)
            scheduled += 1
    for page, boxes in by_page.items():
        if time.monotonic() >= deadline:
            break
        width, _height, pixels = _raster(rasters[page])
        for box in boxes:
            if time.monotonic() >= deadline:
                break
            text, status = _crop_text(pixels, width, box, folder, deadline)
            for cell in targets[page, box]:
                cell.update(crop_text=text, crop_status=status)
    return dict(Counter(c["crop_status"] for cells in targets.values() for c in cells))


def render_evidence(pdf_path, scratch):
    """Capture all visible pages in order and return geometry/crop results in process memory."""
    deadline = time.monotonic() + DOCUMENT_SECONDS
    try:
        with tempfile.TemporaryDirectory(prefix="visible-", dir=Path(scratch).resolve(strict=True)) as tmp:
            folder = Path(tmp)
            pdf = folder / "source.pdf"
            digest = snapshot(Path(pdf_path), pdf, MAX_PDF_BYTES)
            count = _page_count(pdf, folder, deadline)
            langs = _run(["tesseract", "--list-langs"], folder, deadline).decode("utf-8").splitlines()
            if set(OCR_LANGUAGES).difference(langs):
                raise PageReadError("Required offline OCR languages are unavailable.")
            pages, rasters, word_count = [], {}, 0
            for number in range(1, count + 1):
                page, rasters[number], words = _capture_page(pdf, number, folder, deadline)
                word_count += words
                if word_count > MAX_CAPTURE_WORDS or time.monotonic() >= deadline:
                    raise PageReadError("Visible OCR exceeded the complete document budget.")
                pages.append(page)
            crops = _reread_cells(pages, rasters, folder, min(deadline, time.monotonic() + CROP_SECONDS))
            return {"version": 1, "pdf_sha256": digest, "page_count": count, "pages": pages,
                    "crop_counts": crops, "payment_slips": [], "qr_status": "unexamined"}
    except PageReadError:
        raise
    except (OSError, ValueError, OverflowError):
        raise PageReadError("Unable to capture the requested visible document.") from None
