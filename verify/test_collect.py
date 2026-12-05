"""Source-only collector regression tests using generated documents and model receipts."""

import csv
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import collect


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def write_json(path, value):
    raw = json.dumps(value, sort_keys=True).encode("utf-8")
    path.write_bytes(raw)
    return digest(raw)


def write_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=collect.COLUMNS)
        writer.writeheader()
        writer.writerows(records)


class CollectTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name).resolve()
        self.args = SimpleNamespace(dataset=root / "dataset", manifest=root / "manifest.json",
                                    rows=root / "rows", output=root / "output")
        self.args.output.mkdir(mode=0o700)
        for split in ("train", "test"):
            (self.args.dataset / split).mkdir(parents=True)
            (self.args.rows / split).mkdir(parents=True)

        schema = {"type": "object", "properties": {"number": {"type": "string"}},
                  "$defs": {"ExtractedAddress": {"type": "object", "properties": {"city": {"type": "string"}}}}}
        schema_hash = write_json(self.args.dataset / "extraction.schema.json", schema)
        pin = patch.object(collect, "SCHEMA_SHA256", schema_hash)
        pin.start()
        self.addCleanup(pin.stop)
        ledger = b"generated ledger fingerprint fixture"
        (self.args.dataset / "elsinore.sqlite").write_bytes(ledger)
        self.ledger_hash = digest(ledger)
        self.docs = []
        for index in range(202):
            row_id = f"doc-{index:012x}"
            split = "test" if index < 200 else "train"
            content = f"%PDF-1.4\n% generated collection fixture {index}\n%%EOF\n".encode("ascii")
            (self.args.dataset / split / f"{row_id}.pdf").write_bytes(content)
            self.docs.append({"id": row_id, "split": split, "sha256": digest(content), "size": len(content)})
        self.template = [doc["id"] for doc in reversed(self.docs[:200])]
        write_csv(self.args.dataset / "submission.csv", ({"id": row_id} for row_id in self.template))
        write_csv(self.args.dataset / "train.csv", (
            {"id": doc["id"], "extraction": json.dumps({"number": doc["id"]}), "disposition": disposition}
            for doc, disposition in zip(self.docs[200:], ("pay", "not_pay"))
        ))
        self.manifest_hash = write_json(self.args.manifest,
                                        {"version": 1, "ledger_sha256": self.ledger_hash, "documents": self.docs})

    def checkpoint(self, index, **updates):
        doc = self.docs[index]
        row = {
            "id": doc["id"], "split": doc["split"], "pdf_sha256": doc["sha256"],
            "ledger_sha256": self.ledger_hash, "manifest_sha256": self.manifest_hash,
            "model": collect.MODEL, "revision": collect.REVISION, "status": "accepted",
            "pages": [{"page": 1, "source": "ocr"}], "generation": {"calls": 2}, "lookup": {},
            "disposition": "not_pay" if index % 2 else "pay", "extraction": {"number": doc["id"]},
        }
        row.update(updates)
        write_json(self.args.rows / doc["split"] / f"{doc['id']}.json", row)

    def audited(self):
        output = io.StringIO()
        with redirect_stdout(output):
            status = collect.collect(self.args)
        return status, json.loads(output.getvalue())

    def test_full_candidate_follows_template_and_prevents_conflicting_rewrite(self):
        for index in range(202):
            self.checkpoint(index)
        status, report = self.audited()
        self.assertEqual(status, 0)
        self.assertEqual(report["accepted"], {"test": 200, "train": 2})
        self.assertEqual(report["train_controls"]["product"], 1.0)
        candidate = self.args.output / "submission.csv"
        original = candidate.read_bytes()
        self.assertEqual(report["submission_sha256"], digest(original))
        with candidate.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            self.assertEqual(reader.fieldnames, collect.COLUMNS)
            rows = list(reader)
        self.assertEqual([r["id"] for r in rows], self.template)
        for row in rows:
            self.assertEqual(json.loads(row["extraction"]), {"number": row["id"]})
        self.assertEqual(self.audited(), (status, report))
        self.assertEqual(len(list(self.args.output.glob("audit-*.json"))), 1)

        self.checkpoint(0, disposition="not_pay")
        with self.assertRaisesRegex(ValueError, "output_exists_with_different_content"):
            self.audited()
        self.assertEqual(candidate.read_bytes(), original)

    def test_missing_and_failed_rows_do_not_produce_a_candidate(self):
        for index in range(199):
            self.checkpoint(index)
        self.checkpoint(0, status="decision_failure", disposition=None)
        self.checkpoint(200)
        status, report = self.audited()
        self.assertEqual(status, 2)
        self.assertEqual(report["accepted"], {"test": 198, "train": 1})
        self.assertEqual(report["failures"]["test"], {"decision_failure": 1, "missing": 1})
        self.assertEqual(report["train_controls"]["balanced_accuracy"], 0.5)
        self.assertEqual(report["train_controls"]["weighted_extraction"], 0.5)
        self.assertIsNone(report["submission_sha256"])
        self.assertFalse((self.args.output / "submission.csv").exists())

    def test_each_provenance_check_rejects_a_well_formed_prediction(self):
        self.checkpoint(0, manifest_sha256="0" * 64)
        self.checkpoint(1, ledger_sha256="0" * 64)
        self.checkpoint(2, pdf_sha256="0" * 64)
        self.checkpoint(3, revision="different-revision")
        self.checkpoint(4, generation={"calls": 1})
        self.checkpoint(5, lookup=None)
        self.checkpoint(6, pages=[{"page": 2, "source": "ocr"}])
        self.checkpoint(7, pages=[{"page": 1, "source": "pdf_text"}])
        self.checkpoint(8, extraction={"unexpected": "value"})
        status, report = self.audited()
        self.assertEqual(status, 2)
        self.assertEqual(report["failures"]["test"], {
            "row_input_hash_mismatch": 3, "row_checkpoint_mismatch": 1,
            "model_or_ledger_evidence_missing": 2, "ocr_evidence_missing": 2,
            "invalid_extraction": 1, "missing": 191,
        })
        self.assertFalse((self.args.output / "submission.csv").exists())

    def test_changed_input_pdf_fails_before_publication(self):
        doc = self.docs[0]
        (self.args.dataset / "test" / f"{doc['id']}.pdf").write_bytes(b"changed PDF content")
        with self.assertRaisesRegex(ValueError, "local_pdf_manifest_mismatch"):
            self.audited()
        self.assertFalse((self.args.output / "submission.csv").exists())


if __name__ == "__main__":
    unittest.main()
