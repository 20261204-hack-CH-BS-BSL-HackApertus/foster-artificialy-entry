"""Read only the rendered, visible surface of each invoice page with local OCR."""

import os
import re
import resource
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path


MAX_PDF_BYTES = 32 * 1024**2
MAX_PAGES = 30
MAX_PAGE_BYTES = 128 * 1024
OCR_LANGUAGES = ("deu", "fra", "ita", "eng")


class PageReadError(ValueError):
    """A document could not be read completely within the worker limits."""


@dataclass(frozen=True)
class Page:
    number: int
    text: str
    method: str


def _worker_limits():
    for kind, maximum in ((resource.RLIMIT_AS, 2 * 1024**3), (resource.RLIMIT_FSIZE, 32 * 1024**2)):
        _, hard = resource.getrlimit(kind)
        limit = maximum if hard == resource.RLIM_INFINITY else min(hard, maximum)
        resource.setrlimit(kind, (limit, limit))


def _run(args, folder, deadline, *, limit=MAX_PAGE_BYTES):
    seconds = min(50.0, deadline - time.monotonic())
    if seconds <= 0:
        raise PageReadError("PDF exceeded the document time budget.")
    env = {**os.environ, "LC_ALL": "C", "OMP_THREAD_LIMIT": "1", "TMPDIR": str(folder)}
    with tempfile.TemporaryFile(dir=folder) as output:
        try:
            subprocess.run(args, stdout=output, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                           env=env, cwd=folder, check=True, timeout=seconds, preexec_fn=_worker_limits)
        except FileNotFoundError:
            raise PageReadError(f"Install {args[0]} on the offline worker.") from None
        except (subprocess.SubprocessError, OSError):
            raise PageReadError(f"{args[0]} failed or exceeded a worker limit.") from None
        if output.tell() > limit:
            raise PageReadError(f"{args[0]} output exceeded its size limit.")
        output.seek(0)
        return output.read()


def _ocr_page(pdf, number, folder, deadline):
    prefix = folder / "scan"
    _run(["pdftoppm", "-f", str(number), "-l", str(number), "-singlefile", "-gray", "-cropbox",
          "-scale-to", "2400", str(pdf), str(prefix)], folder, deadline)
    image = prefix.with_suffix(".pgm")
    try:
        raw = _run(["tesseract", str(image), "stdout", "-l", "+".join(OCR_LANGUAGES),
                    "--psm", "6"], folder, deadline)
        return raw.decode("utf-8", errors="replace").strip()
    finally:
        image.unlink(missing_ok=True)


def extract_pages(pdf: Path, scratch: Path) -> list[Page]:
    """Return visible page OCR in print order. Scratch is an existing private directory."""
    path = Path(pdf).resolve(strict=True)
    if not path.is_file() or not 0 < path.stat().st_size <= MAX_PDF_BYTES:
        raise PageReadError("Expected a non-empty PDF up to 32 MiB.")
    deadline = time.monotonic() + 180
    with tempfile.TemporaryDirectory(prefix="invoice-pages-", dir=Path(scratch).resolve(strict=True)) as tmp:
        folder = Path(tmp)
        info = _run(["pdfinfo", str(path)], folder, deadline)
        matches = re.findall(rb"^Pages:[ \t]+([0-9]+)[ \t]*$", info, re.MULTILINE)
        if len(matches) != 1 or not 1 <= int(matches[0]) <= MAX_PAGES:
            raise PageReadError(f"Expected a PDF with 1–{MAX_PAGES} readable pages.")
        langs = _run(["tesseract", "--list-langs"], folder, deadline).decode().splitlines()
        if set(OCR_LANGUAGES).difference(langs):
            raise PageReadError("Install the German, French, Italian and English Tesseract data.")
        # Digital PDFs can retain extractable text underneath a visually opaque redaction.
        return [Page(number, _ocr_page(path, number, folder, deadline), "ocr")
                for number in range(1, int(matches[0]) + 1)]
