"""Find candidate invoice values and their positions on the rendered PDF."""

import argparse
import csv
import hashlib
import io
import json
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from candidates import build


VIEWS = ("full-automatic", "full-sparse", "left-column", "right-column")
MAX_BYTES = 32 * 1024 * 1024
MAX_PAGES = 10


def command(args):
    env = {**os.environ, "OMP_THREAD_LIMIT": "1", "LC_ALL": "C.UTF-8"}
    try:
        return subprocess.run(args, check=True, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, timeout=80, env=env).stdout
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise ValueError(f"{args[0]} failed while reading the PDF") from error


def page_count(pdf):
    counts = re.findall(rb"^Pages:\s*(\d+)\s*$", command(["pdfinfo", str(pdf)]), re.MULTILINE)
    if len(counts) != 1 or not 1 <= int(counts[0]) <= MAX_PAGES:
        raise ValueError(f"expected a PDF with 1 through {MAX_PAGES} pages")
    return int(counts[0])


def image_size(path):
    with path.open("rb") as image:
        if image.readline().strip() != b"P5":
            raise ValueError("renderer returned an invalid grayscale image")
        dimensions = image.readline()
        while dimensions.startswith(b"#"):
            dimensions = image.readline()
        width, height = map(int, dimensions.split())
        if not (0 < width <= 4000 and 0 < height <= 4000 and image.readline().strip() == b"255"):
            raise ValueError("renderer returned unsupported image dimensions or depth")
    return width, height


def read_view(path, view, mode, page, width, height, x_origin):
    tsv = command(["tesseract", str(path), "stdout", "-l", "deu+fra+ita+eng", "--psm", str(mode), "tsv"])
    if len(tsv) > 4 * 1024 * 1024:
        raise ValueError("OCR output exceeds 4 MiB per view")
    words_by_line = defaultdict(list)
    for word in csv.DictReader(io.StringIO(tsv.decode("utf-8")), delimiter="\t", quoting=csv.QUOTE_NONE):
        text = (word.get("text") or "").strip()
        if word.get("level") != "5" or not text:
            continue
        left, top, w, h = (int(word[key]) for key in ("left", "top", "width", "height"))
        left += x_origin
        box = (left * 1000 // width, top * 1000 // height,
               (left + w) * 1000 // width, (top + h) * 1000 // height)
        line = tuple(int(word[key]) for key in ("block_num", "par_num", "line_num"))
        words_by_line[line].append((text, box, float(word["conf"])))

    lines = []
    for (block, paragraph, line), words in words_by_line.items():
        text = " ".join(word[0] for word in words)
        if len(text) > 2000:
            raise ValueError("OCR line exceeds 2000 characters")
        left, top, right, bottom = zip(*(word[1] for word in words))
        lines.append({"page": page, "view": view, "block": block, "line": paragraph * 10000 + line,
                      "text": text, "box": [min(left), min(top), max(right), max(bottom)],
                      "conf": round(sum(word[2] for word in words) / len(words), 1)})
    return lines


def read_page(pdf, page, directory):
    options = ["pdftoppm", "-f", str(page), "-l", str(page), "-singlefile", "-gray",
               "-cropbox", "-r", "300", "-scale-to", "3300"]
    full, left, right = (directory / name for name in ("full", "left", "right"))
    command([*options, str(pdf), str(full)])
    full_image = full.with_suffix(".pgm")
    width, height = image_size(full_image)
    right_start = int(width * .45)
    left_end = int(width * .55)
    for target, start, length in ((left, 0, left_end), (right, right_start, width - right_start)):
        command([*options, "-x", str(start), "-y", "0", "-W", str(length), "-H", str(height),
                 str(pdf), str(target)])
    settings = [(full_image, VIEWS[0], 3, 0), (full_image, VIEWS[1], 11, 0),
                (left.with_suffix(".pgm"), VIEWS[2], 6, 0),
                (right.with_suffix(".pgm"), VIEWS[3], 6, right_start)]
    with ThreadPoolExecutor(max_workers=len(settings)) as pool:
        jobs = [pool.submit(read_view, image, view, mode, page, width, height, x)
                for image, view, mode, x in settings]
        return [line for job in jobs for line in job.result()]


def extract(pdf, output):
    if os.path.lexists(output):
        raise FileExistsError(f"output already exists: {output}")
    if not pdf.is_file():
        raise ValueError("input must be a PDF file")
    with pdf.open("rb") as source:
        content = source.read(MAX_BYTES + 1)
    if not 0 < len(content) <= MAX_BYTES:
        raise ValueError("expected a nonempty PDF of at most 32 MiB")
    with TemporaryDirectory(prefix=".printed-layout-", dir=output.parent) as temporary:
        scratch = Path(temporary)
        snapshot = scratch / "invoice.pdf"
        snapshot.write_bytes(content)
        pages = page_count(snapshot)
        lines = []
        for number in range(1, pages + 1):
            with TemporaryDirectory(dir=scratch) as page_scratch:
                lines.extend(read_page(snapshot, number, Path(page_scratch)))
        result = {"format": "foster-printed-layout-v1", "pdf_sha256": hashlib.sha256(content).hexdigest(),
                  "pages": pages, "views": list(VIEWS), "candidates": build(lines)}
        # Publish a complete private file, including when a second process uses the same output name.
        staged = scratch / "result.json"
        with open(staged, "x", encoding="utf-8", opener=lambda path, flags: os.open(path, flags, 0o600)) as out:
            json.dump(result, out, ensure_ascii=False, allow_nan=False, sort_keys=True)
            out.write("\n")
        os.link(staged, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, required=True, help="one source PDF")
    parser.add_argument("--output", type=Path, required=True, help="new JSON file in an existing directory")
    args = parser.parse_args()
    try:
        extract(args.pdf, args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
