"""Reread one locally mounted invoice with the registered nine-field Apertus selector."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
LAYOUT = HERE.parent
ENTRY = LAYOUT.parents[2]
SOURCE_HASHES = {
    HERE / "selection.py": "242e5929a10515c47e091e585403656ef114fa70da55aed9979ff05777f27fec",
    HERE / "model_forward.py": "80558f16553b7bf8230fe9904365917b77269baf234348b2fd3d0b62e922ee2f",
    LAYOUT / "candidates.py": "ab9e8f76741443943cc0494c38064a9e6cef1734db6acf83ac31c544fede4e21",
    LAYOUT / "extract.py": "45e83245b545d0b02ba04561dd0e6c0c43a28aa6d61d5caa51e12a2ecc00bbbb",
    ENTRY / "service/model.py": "6955a3d817b90b080a720802aa2f219cdcdca496b20818ecad2804874a5d8a41",
    ENTRY / "offline/adapter.py": "a9fa8f58fffc35a8d2bb4fe878ea94201a363bcf91c84f07c08e0900cc1667c0",
    ENTRY / "offline/config.py": "0c160299b86f99ee48272737e5cfe4bc3f05f503042341f2b4bc64ebb55e937c",
}


def source_fingerprints():
    verified = {}
    for path, expected in SOURCE_HASHES.items():
        actual = sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Source fingerprint mismatch for {path.name}")
        verified[path.relative_to(ENTRY).as_posix()] = actual
    return verified


SOURCES = source_fingerprints()
sys.path[:0] = [str(HERE), str(LAYOUT), str(ENTRY / "offline"), str(ENTRY / "service")]
import candidates
import extract
from adapter import _load, validate_extraction
from model import MANIFEST_SHA256, MODEL_ID, REVISION, NativeModel
from model_forward import NativeForward

# The frozen selector imports this parser by its original filename.
sys.modules["layout_candidates"] = candidates
from selection import choose_rows, validate_doc


def read_bytes(path, limit):
    if not path.is_file():
        raise ValueError("Expected a regular input file.")
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if not 0 < len(raw) <= limit:
        raise ValueError("Empty or oversized input file.")
    return raw


def read_baseline(raw, pdf_sha256):
    baseline = _load(raw)
    if not isinstance(baseline, dict) or (
        baseline.get("pdf_sha256"), baseline.get("model"), baseline.get("revision"),
        baseline.get("status", "accepted"),
    ) != (pdf_sha256, MODEL_ID, REVISION, "accepted"):
        raise ValueError("The prior extraction must identify this PDF and the pinned native model.")
    prior = baseline.get("extraction")
    if validate_extraction(prior) != prior:
        raise ValueError("The prior extraction must contain the complete canonical invoice schema.")
    return prior


def capture_document(pdf_bytes, directory):
    snapshot = directory / "invoice.pdf"
    with snapshot.open("xb") as stream:
        stream.write(pdf_bytes)
    pdf_sha256 = sha256(pdf_bytes).hexdigest()
    pages = extract.page_count(snapshot)
    lines = []
    for page in range(1, pages + 1):
        with TemporaryDirectory(dir=directory) as temp:
            lines.extend(extract.read_page(snapshot, page, Path(temp)))
        if len(lines) > 16000:
            raise ValueError("The rendered invoice exceeds the registered OCR line budget.")
    document = {
        "id": "doc-" + pdf_sha256[:12], "sha256": pdf_sha256, "pages": pages,
        "lines": lines, "candidates": candidates.build(lines),
    }
    return validate_doc(document)


def open_forward(snapshot):
    native = NativeModel(snapshot, manifest=ENTRY / "selfhost/checkpoint.json")
    expected = {"model": MODEL_ID, "revision": REVISION, "manifest_sha256": MANIFEST_SHA256,
                "device": "Tesla T4", "quantization": "NF4-double", "dtype": "float32"}
    if any(native.metadata.get(key) != value for key, value in expected.items()):
        raise ValueError("The pinned experimental profile requires an FP32-compute NF4 Tesla T4.")
    return NativeForward(native), {"execution": "native_apertus", **expected}


def write_private_result(output, record):
    # The hard link publishes only a complete file and fails atomically on an existing name.
    with TemporaryDirectory(prefix=".layout-result-", dir=output.parent) as folder:
        staged = Path(folder) / "result.json"
        with open(staged, "x", encoding="utf-8", opener=lambda path, flags: os.open(path, flags, 0o600)) as stream:
            json.dump(record, stream, ensure_ascii=False, allow_nan=False, sort_keys=True)
            stream.write("\n")
        os.link(staged, output)


def run(pdf, baseline, snapshot, output):
    if os.path.lexists(output):
        raise FileExistsError("Output already exists.")
    pdf_bytes = read_bytes(pdf, extract.MAX_BYTES)
    pdf_sha256 = sha256(pdf_bytes).hexdigest()
    baseline_bytes = read_bytes(baseline, 2 << 20)
    prior = read_baseline(baseline_bytes, pdf_sha256)
    with TemporaryDirectory(prefix=".layout-page-", dir=output.parent) as folder:
        document = capture_document(pdf_bytes, Path(folder))
    forward, model = open_forward(snapshot)
    extraction, audit = choose_rows(document, prior, forward)
    if validate_extraction(extraction) != extraction:
        raise ValueError("Native selection produced an invalid invoice extraction.")
    ballots = [ballot for field in audit.values() for ballot in field["forwards"]]
    selected = sum(field["action"] == "selected_printed_value" for field in audit.values())
    write_private_result(output, {
        "format": "foster-printed-layout-native-v1", "pdf_sha256": pdf_sha256,
        "baseline_sha256": sha256(baseline_bytes).hexdigest(), "source_sha256": SOURCES,
        "model": model, "extraction": extraction, "audit": audit,
        "metrics": {"pages": document["pages"], "ocr_lines": len(document["lines"]),
                    "forwards": len(ballots), "prompt_tokens": sum(row["prompt_tokens"] for row in ballots),
                    "selected_fields": selected, "retained_fields": len(audit) - selected},
    })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", required=True, type=Path, help="source PDF")
    parser.add_argument("--baseline", required=True, type=Path, help="private JSON checkpoint for this PDF")
    parser.add_argument("--snapshot", required=True, type=Path, help="local directory of pinned model weights")
    parser.add_argument("--output", required=True, type=Path, help="new private JSON file")
    args = parser.parse_args(argv)
    try:
        run(args.pdf, args.baseline, args.snapshot, args.output)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
