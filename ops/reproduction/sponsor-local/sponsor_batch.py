"""Run fresh focused Apertus 8B inference on sponsor-owned invoices in an offline Linux container."""
import argparse
import csv
from io import StringIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path[:0] = [str(Path(__file__).resolve().parent), "/opt/foster/offline"]
from sponsor_io import canonical, digest, publish
from adapter import validate_extraction
from ledger import Ledger
from pages import MAX_PDF_BYTES
from run import COLUMNS, select_docs, snapshot


def score_inputs(args, predictor):
    if os.path.lexists(args.output_dir):
        raise ValueError("Output already exists. Choose a new result directory.")
    csv_output = StringIO(newline="")
    writer = csv.writer(csv_output, lineterminator="\n")
    writer.writerow(COLUMNS)
    records = bytearray()
    with TemporaryDirectory() as private:
        scratch = Path(private)
        manifest = scratch / "input.csv"
        manifest_hash = snapshot(args.template or args.ids, manifest, 1 << 20)
        documents = select_docs(manifest, args.pdf_dir, test=args.template is not None)
        ledger_copy = scratch / "ledger.sqlite"
        ledger_hash = snapshot(args.ledger, ledger_copy, 64 << 20)
        ledger = Ledger(ledger_copy)
        with predictor(args.snapshot) as predict:
            for invoice_id, source in documents:
                with TemporaryDirectory(dir=scratch) as work:
                    pdf = Path(work) / "input.pdf"
                    pdf_hash = snapshot(source, pdf, MAX_PDF_BYTES)
                    processing = Path(work) / "processing"
                    processing.mkdir(mode=0o700)
                    row = predict(invoice_id, pdf, pdf_hash, ledger, processing)
                    extraction, disposition = row["extraction"], row["disposition"]
                    if (row["id"] != invoice_id or row["pdf_sha256"] != pdf_hash
                            or row["status"] != "accepted" or disposition not in ("pay", "not_pay")
                            or validate_extraction(extraction) != extraction or ledger.flags(extraction) != row["ledger"]):
                        raise ValueError("Prediction failed the source or evidence check.")
                    encoded = canonical(extraction)
                    writer.writerow((invoice_id, encoded.decode(), disposition))
                    records.extend(canonical({"id": invoice_id, "pdf_sha256": pdf_hash,
                        "extraction_sha256": digest(encoded), "ledger_sha256": digest(canonical(row["ledger"])),
                        "disposition": disposition}) + b"\n")
    predictions = csv_output.getvalue().encode()
    receipt = {"schema": 1, "method": "sponsor_local_focused_8b", "baseline": "single_r8_fresh_extraction",
               "model": "swiss-ai/Apertus-v1.5-8B", "revision": "1519de0ae7f3d114879291810a58259966f64c99",
               "native_profile": {"device": "Tesla T4", "quantization": "NF4-double", "dtype": "float32"},
               "rows": len(documents), "accepted": len(documents), "manifest_sha256": manifest_hash,
               "ledger_sha256": ledger_hash, "predictions_sha256": digest(predictions), "records_sha256": digest(records)}
    publish(args.output_dir, {"predictions.csv": predictions, "records.jsonl": bytes(records),
                             "receipt.json": canonical(receipt) + b"\n"})
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("pdf-dir", "ledger", "snapshot", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    manifests = parser.add_mutually_exclusive_group(required=True)
    manifests.add_argument("--ids", type=Path, help="ID-only manifest of 1–400 sponsor documents.")
    manifests.add_argument("--template", type=Path, help="Blank 200-row competition-format manifest.")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        from focused import open_predictor
        receipt = score_inputs(args, open_predictor)
    except Exception:
        parser.exit(2, "Focused run failed. Check input formats, permissions, the verified source and the T4 profile.\n")
    print(json.dumps({"accepted": receipt["accepted"], "predictions_sha256": receipt["predictions_sha256"]}))


if __name__ == "__main__":
    main()
