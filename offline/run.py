"""Extract private invoices, consult a frozen ledger and write a complete prediction CSV."""
import argparse
import csv
import hashlib
import json
import os
import re
import sqlite3
import stat
import tempfile
from collections import Counter
from pathlib import Path

from adapter import ModelError, ServiceError, empty_extraction
from ledger import Ledger
from pages import MAX_PDF_BYTES, PageReadError, extract_pages
from runner_client import RunnerApertus
from supplier_uid import guard_supplier_uid


COLUMNS = ["id", "extraction", "disposition"]
ID = re.compile(r"doc-[a-f0-9]{12}\Z")


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def snapshot(source, destination, size_limit):
    """Bind inference and provenance to one bounded copy of a regular input."""
    fingerprint = hashlib.sha256()
    with os.fdopen(os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as original:
        before = os.fstat(original.fileno())
        if not stat.S_ISREG(before.st_mode) or not 0 < before.st_size <= size_limit:
            raise ValueError("Expected a non-empty regular input within its size limit.")
        size = 0
        with destination.open("xb") as target:
            while block := original.read(1 << 20):
                size += len(block)
                if size > size_limit:
                    raise ValueError("Input grew past its size limit during capture.")
                target.write(block)
                fingerprint.update(block)
        after = os.fstat(original.fileno())
        if size != before.st_size or after.st_mtime_ns != before.st_mtime_ns or after.st_ctime_ns != before.st_ctime_ns:
            raise ValueError("An input changed during capture. Freeze the source files and retry.")
    return fingerprint.hexdigest()


def select_docs(manifest, pdf_dir, *, test):
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        expected = COLUMNS if test else ["id"]
        if reader.fieldnames != expected:
            raise ValueError("Test requires a blank three-column template; holdout requires an id-only CSV.")
        ids = []
        for row in reader:
            if None in row or not ID.fullmatch(row.get("id") or ""):
                raise ValueError("Invalid invoice ID or CSV row width.")
            if test and any(row[key] != "" for key in COLUMNS[1:]):
                raise ValueError("Test extraction and disposition cells must be empty.")
            ids.append(row["id"])
    if not ids or len(set(ids)) != len(ids) or len(ids) > 400:
        raise ValueError("Manifest must contain 1–400 distinct invoice IDs.")
    folder = pdf_dir.resolve(strict=True)
    if test and (len(ids) != 200 or {p.stem for p in folder.glob("*.pdf")} != set(ids)):
        raise ValueError("Test requires exactly 200 IDs and exact PDF filename coverage.")
    documents = []
    for doc_id in ids:
        path = folder / f"{doc_id}.pdf"
        if path.is_symlink() or not path.is_file() or path.resolve().parent != folder:
            raise ValueError("A manifest PDF is missing or outside the selected directory.")
        documents.append((doc_id, path))
    return documents


def predict(model, ledger, pdf, scratch):
    source = []
    flags = None
    uid_audit = None
    extraction = empty_extraction()
    status = "accepted"
    try:
        pages = extract_pages(pdf, scratch)
        source = [{"page": page.number, "source": page.method} for page in pages]
        if not any(page.text.strip() for page in pages):
            return extraction, "not_pay", "empty_text", source, flags, uid_audit
    except PageReadError:
        return extraction, "not_pay", "page_read_failure", source, flags, uid_audit
    try:
        extraction = model.extract(pages)
    except ModelError:
        return extraction, "not_pay", "extraction_failure", source, flags, uid_audit
    issuer = extraction["issuer"]
    issuer["uid"], uid_audit = guard_supplier_uid(issuer["uid"], issuer["name"], pages)
    flags = ledger.flags(extraction)
    try:
        decision = model.decide(extraction, flags)
    except ModelError:
        decision, status = "not_pay", "decision_failure"
    return extraction, decision, status, source, flags, uid_audit


def run(args):
    model = RunnerApertus.from_env()
    manifest = args.template or args.ids
    output = args.output_dir
    output.mkdir(mode=0o700, exist_ok=False)
    try:
        counts = Counter()
        with tempfile.TemporaryDirectory(prefix="inputs-", dir=output) as scratch:
            working = Path(scratch)
            manifest_copy = working / "manifest.csv"
            manifest_hash = snapshot(manifest, manifest_copy, 1 << 20)
            documents = select_docs(manifest_copy, args.pdf_dir, test=args.template is not None)
            ledger_copy = working / "ledger.sqlite"
            ledger_hash = snapshot(args.ledger, ledger_copy, 64 << 20)
            ledger = Ledger(ledger_copy)
            with (output / "predictions.csv").open("x", encoding="utf-8", newline="") as csv_file, (
                output / "provenance.jsonl"
            ).open("x", encoding="utf-8") as provenance:
                writer = csv.DictWriter(csv_file, fieldnames=COLUMNS)
                writer.writeheader()
                for doc_id, path in documents:
                    captured = working / "input.pdf"
                    pdf_hash = snapshot(path, captured, MAX_PDF_BYTES)
                    extraction, decision, status, sources, flags, uid_audit = predict(model, ledger, captured, working)
                    captured.unlink()
                    writer.writerow({"id": doc_id, "extraction": json.dumps(extraction, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False), "disposition": decision})
                    provenance.write(json.dumps({"id": doc_id, "pdf_sha256": pdf_hash, "status": status,
                                                 "pages": sources, "lookup": flags,
                                                 "supplier_uid": uid_audit}, ensure_ascii=False) + "\n")
                    counts[status] += 1
        if not counts["accepted"]:
            raise ValueError("No document completed both inference stages. Check dependencies and model responses.")
        receipt = {"rows": len(documents), "status_counts": dict(counts), "model": model.model,
                   "manifest_sha256": manifest_hash, "ledger_sha256": ledger_hash,
                   "predictions_sha256": digest(output / "predictions.csv"),
                   "provenance_sha256": digest(output / "provenance.jsonl"),
                   "cohort": "test_template" if args.template else "held_out_ids"}
        with (output / "receipt.json").open("x", encoding="utf-8") as handle:
            json.dump(receipt, handle, indent=2)
            handle.write("\n")
        return receipt
    except BaseException:
        # A fresh 0700 directory belongs to this run. Remove only its known outputs.
        for name in ("predictions.csv", "provenance.jsonl", "receipt.json"):
            (output / name).unlink(missing_ok=True)
        try:
            output.rmdir()
        except OSError:
            pass
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory inside a private workspace.")
    cohort = parser.add_mutually_exclusive_group(required=True)
    cohort.add_argument("--ids", type=Path, help="Frozen id-only holdout manifest.")
    cohort.add_argument("--template", type=Path, help="Unfilled sponsor test CSV with exactly 200 IDs.")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        receipt = run(args)
    except (ServiceError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
    except (OSError, csv.Error, sqlite3.Error):
        parser.exit(2, "Check local input files, the ledger schema and the new output directory.\n")
    print(json.dumps({"rows": receipt["rows"], "status_counts": receipt["status_counts"]}))


if __name__ == "__main__":
    main()
