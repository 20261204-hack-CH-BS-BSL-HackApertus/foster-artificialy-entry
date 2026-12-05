"""Exercise the sponsor batch boundary with a temporary ledger and two fictional invoice inputs."""
from contextlib import contextmanager
import csv
from io import StringIO
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from sponsor_batch import score_inputs
from sponsor_io import canonical, digest, publish
from adapter import empty_extraction


def fixture(root):
    pdfs = root / "pdfs"
    pdfs.mkdir()
    ids = root / "ids.csv"
    ids.write_text("id\ndoc-000000000002\ndoc-000000000001\n")
    for stem in ("doc-000000000001", "doc-000000000002"):
        (pdfs / (stem + ".pdf")).write_bytes(b"%PDF-1.4\n% fictional capture " + stem.encode() + b"\n")
    ledger = root / "ledger.sqlite"
    with sqlite3.connect(ledger) as db:
        db.executescript("""
            CREATE TABLE vendors(vendor_key INTEGER, name TEXT, uid TEXT, iban TEXT);
            CREATE TABLE blacklist(name TEXT, uid TEXT, iban TEXT);
            CREATE TABLE paid_invoices(vendor_key INTEGER, invoice_number TEXT, paid_on TEXT);
        """)
    return SimpleNamespace(ids=ids, template=None, pdf_dir=pdfs, ledger=ledger,
                           snapshot=root / "unused-weight-path", output_dir=root / "fresh8")


@contextmanager
def fixture_predictor(snapshot):
    def predict(invoice_id, pdf, pdf_hash, ledger, scratch):
        if digest(pdf.read_bytes()) != pdf_hash or list(scratch.iterdir()):
            raise ValueError("Fictional captured input or scratch mismatch.")
        data = empty_extraction()
        data["number"] = 'Mock "A", B'
        data["issuer"]["name"] = "Exemple SA"
        decision = "pay" if invoice_id.endswith("1") else "not_pay"
        return {"id": invoice_id, "pdf_sha256": pdf_hash, "status": "accepted",
                "extraction": data, "disposition": decision, "ledger": ledger.flags(data)}
    yield predict


class SponsorBatchTests(unittest.TestCase):
    def setUp(self):
        self.workspace = TemporaryDirectory()
        self.addCleanup(self.workspace.cleanup)
        self.root = Path(self.workspace.name)
        self.args = fixture(self.root)

    def test_order_evidence_hashes_and_wire_format(self):
        receipt = score_inputs(self.args, fixture_predictor)
        result = self.args.output_dir
        raw = (result / "predictions.csv").read_bytes()
        records = (result / "records.jsonl").read_bytes()
        self.assertEqual(receipt["predictions_sha256"], digest(raw))
        self.assertEqual(receipt["records_sha256"], digest(records))
        self.assertEqual(receipt["ledger_sha256"], digest(self.args.ledger.read_bytes()))
        self.assertEqual(receipt["manifest_sha256"], digest(self.args.ids.read_bytes()))
        self.assertEqual(receipt["accepted"], 2)
        self.assertEqual(json.loads((result / "receipt.json").read_bytes()), receipt)
        self.assertNotIn(b"\r", raw)
        self.assertEqual(len(raw.splitlines()), 3)
        rows = list(csv.DictReader(StringIO(raw.decode(), newline="")))
        proof = [json.loads(line) for line in records.splitlines()]
        self.assertEqual([r["id"] for r in rows], ["doc-000000000002", "doc-000000000001"])
        self.assertEqual([r["disposition"] for r in rows], ["not_pay", "pay"])
        for row, record in zip(rows, proof, strict=True):
            extracted = json.loads(row["extraction"])
            self.assertEqual(extracted["number"], 'Mock "A", B')
            self.assertEqual(record["extraction_sha256"], digest(canonical(extracted)))
            self.assertEqual(record["pdf_sha256"], digest((self.args.pdf_dir / (row["id"] + ".pdf")).read_bytes()))
            self.assertEqual(row["disposition"], record["disposition"])
        self.assertEqual(result.stat().st_mode & 0o777, 0o700)
        self.assertTrue(all((file.stat().st_mode & 0o777) == 0o600 for file in result.iterdir()))

    def test_mid_run_rejection_leaves_no_result(self):
        @contextmanager
        def rejected(path):
            with fixture_predictor(path) as original:
                def predict(*args):
                    result = original(*args)
                    if args[0].endswith("1"):
                        result["pdf_sha256"] = "0" * 64
                    return result
                yield predict
        with self.assertRaises(ValueError):
            score_inputs(self.args, rejected)
        self.assertFalse(self.args.output_dir.exists())

    def test_duplicate_id_and_nonempty_template_rejected_before_prediction(self):
        self.args.ids.write_text("id\ndoc-000000000001\ndoc-000000000001\n")
        with self.assertRaises(ValueError):
            score_inputs(self.args, None)
        self.args.template = self.args.ids
        self.args.ids = None
        self.args.template.write_text("id,extraction,disposition\ndoc-000000000001,{},pay\n")
        with self.assertRaises(ValueError):
            score_inputs(self.args, None)
        self.assertFalse(self.args.output_dir.exists())

    def test_existing_result_and_symbolic_output_refused(self):
        output = self.args.output_dir
        publish(output, {"original": b"keep"})
        with self.assertRaises(ValueError):
            score_inputs(self.args, None)
        self.assertEqual((output / "original").read_bytes(), b"keep")
        (self.root / "alias").symlink_to(output, target_is_directory=True)
        with self.assertRaises(ValueError):
            publish(self.root / "alias" / "nested", {"file": b"example"})
        self.assertFalse((output / "nested").exists())
