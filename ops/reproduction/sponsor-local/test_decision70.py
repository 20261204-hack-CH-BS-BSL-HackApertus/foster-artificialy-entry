"""Fictional sponsor-local inputs, pinned ledger and decision code, and a stand-in model."""

import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import decision70


def encoding(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def csv_line(*fields):
    line = io.StringIO(newline="")
    csv.writer(line, lineterminator="\n").writerow(fields)
    return line.getvalue().encode("utf-8")


def extraction(number):
    return {
        "issuer": {"name": 'Atélier "Q", specimen', "uid": None,
                   "address": dict.fromkeys(("street", "house_number", "zip", "city", "country"))},
        "number": number, "issued_on": "2026-12-01", "due_on": None, "currency": "CHF",
        "subtotal": 10, "total": 12, "payment": {"iban": "QQ00DEMO", "reference": None},
    }


class Tokenizer:
    tokens = {"Y": 1089, "N": 1078}

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return [self.tokens[text]]

    def decode(self, ids, *, skip_special_tokens):
        assert not skip_special_tokens
        return {1089: "Y", 1078: "N"}[ids[0]]


class SponsorDecisions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = Path(os.environ.get("FOSTER_TEST_70B_SOURCE", "/opt/foster70-source"))
        cls.batch, cls.inputs, cls.ledger_class = decision70.load_sources(cls.source, decision70.LEDGER_MODULE)

    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.pdfs = self.root / "pdfs"
        self.focus = self.root / "focused"
        self.snapshot = self.root / "model"
        for directory in (self.pdfs, self.focus, self.snapshot):
            directory.mkdir()
        self.ledger = self.root / "ledger.sqlite"
        with sqlite3.connect(self.ledger) as conn:
            conn.executescript("""
                CREATE TABLE vendors(vendor_key INTEGER, name TEXT, uid TEXT, iban TEXT);
                CREATE TABLE blacklist(name TEXT, uid TEXT, iban TEXT);
                CREATE TABLE paid_invoices(vendor_key INTEGER, invoice_number TEXT, paid_on TEXT);
                INSERT INTO vendors VALUES (1, 'Atélier "Q", specimen', NULL, 'QQ00DEMO');
                INSERT INTO paid_invoices VALUES (1, 'B', '2026-11-28');
            """)
        self.ids = ["doc-000000000002", "doc-000000000001"]
        self.csv_path = self.focus / "predictions.csv"
        self.records_path = self.focus / "records.jsonl"
        self.receipt_path = self.focus / "receipt.json"
        self.header = csv_line("id", "extraction", "disposition")
        self.csv_rows = []
        self.records = []
        ledger = self.ledger_class(self.ledger)
        for doc_id, number, disposition in zip(self.ids, ("A", "B"), ("not_pay", "pay"), strict=True):
            fields = extraction(number)
            pdf = b"%PDF-1.4\n% Fictional digest-only fixture " + number.encode() + b"\n%%EOF\n"
            (self.pdfs / (doc_id + ".pdf")).write_bytes(pdf)
            self.csv_rows.append(csv_line(doc_id, encoding(fields).decode(), disposition))
            self.records.append({"id": doc_id, "pdf_sha256": digest(pdf), "disposition": disposition,
                                 "extraction_sha256": digest(encoding(fields)),
                                 "ledger_sha256": digest(encoding(ledger.flags(fields)))})
        self.csv_path.write_bytes(self.header + b"".join(self.csv_rows))
        self.receipt = {"schema": 1, "method": "sponsor_local_focused_8b", "rows": 2, "accepted": 2,
                        "model": "swiss-ai/Apertus-v1.5-8B", "revision": "1519de0ae7f3d114879291810a58259966f64c99",
                        "manifest_sha256": digest(b"fictional manifest"), "ledger_sha256": digest(self.ledger.read_bytes()),
                        "predictions_sha256": digest(self.csv_path.read_bytes()), "baseline": "single_r8_fresh_extraction",
                        "native_profile": {"device": "Tesla T4", "quantization": "NF4-double", "dtype": "float32"}}
        self.seal_records()
        self.output = self.root / "raw70"
        self.args = SimpleNamespace(focused_dir=self.focus, pdf_dir=self.pdfs, ledger=self.ledger,
                                    snapshot=self.snapshot, source=self.source, output_dir=self.output)

    def seal_records(self):
        raw = b"".join(encoding(row) + b"\n" for row in self.records)
        self.records_path.write_bytes(raw)
        self.receipt["records_sha256"] = digest(raw)
        self.receipt_path.write_bytes(encoding(self.receipt) + b"\n")

    def generation(self, native, row, protocol, answers):
        self.assertIsInstance(native.tokenizer, Tokenizer)
        self.assertEqual(answers, {1078: "N", 1089: "Y"})
        token = 1089 if row["id"] == self.ids[0] else 1078
        letter = answers[token]
        record = {k: row[k] for k in ("id", "pdf_sha256", "extraction_sha256", "flags_sha256")}
        record.update(prompt_sha256=digest(encoding(self.batch.messages_for(row, protocol))),
                      native_calls=1, completion_tokens=1, prompt_tokens=5, input_ids_sha256="a" * 64,
                      generated_token_id=token, native_answer=letter, disposition=protocol["tokens"][letter],
                      generation_s=0.0)
        return dict(record, forecast_sha256=digest(encoding(record)))

    def test_one_decision_per_row_preserves_csv_prefixes_and_order(self):
        with patch.object(self.batch, "NativeModel", return_value=SimpleNamespace(tokenizer=Tokenizer())) as model, \
             patch.object(self.batch, "generate_one", side_effect=self.generation) as generate:
            decision70.run(self.args)
        model.assert_called_once_with(self.snapshot, "cpu-bf16", 24)
        self.assertEqual(generate.call_count, 2)
        seen = [call.args[1] for call in generate.call_args_list]
        self.assertEqual([row["id"] for row in seen], self.ids)
        self.assertEqual([row["ledger"]["paid_before_invoice_issue"] for row in seen], [False, True])
        expected = [line.rsplit(b",", 1)[0] + b"," + verdict
                    for line, verdict in zip(self.csv_rows, (b"pay\n", b"not_pay\n"), strict=True)]
        raw = (self.output / "predictions.csv").read_bytes()
        self.assertEqual(raw, self.header + b"".join(expected))
        receipt = json.loads((self.output / "receipt.json").read_bytes())
        self.assertEqual(receipt["predictions_sha256"], digest(raw))
        self.assertEqual(receipt["records_sha256"], digest((self.output / "records.jsonl").read_bytes()))

    def test_actual_focused_writer_feeds_raw70_reader(self):
        from sponsor_batch import score_inputs
        from test_sponsor_batch import fixture, fixture_predictor

        chain = self.root / "two-stage"
        chain.mkdir()
        first = fixture(chain)
        score_inputs(first, fixture_predictor)
        second = SimpleNamespace(focused_dir=first.output_dir, pdf_dir=first.pdf_dir, ledger=first.ledger,
                                 snapshot=self.snapshot, source=self.source, output_dir=chain / "second")
        with patch.object(self.batch, "NativeModel", return_value=SimpleNamespace(tokenizer=Tokenizer())), \
             patch.object(self.batch, "generate_one", side_effect=self.generation) as generate:
            decision70.run(second)
        before = (first.output_dir / "predictions.csv").read_bytes().splitlines(keepends=True)
        after = (second.output_dir / "predictions.csv").read_bytes().splitlines(keepends=True)
        self.assertEqual(len(before), 3)
        self.assertEqual(generate.call_count, 2)
        self.assertEqual(before[0], after[0])
        self.assertEqual([line.rsplit(b",", 1)[1] for line in before[1:]], [b"not_pay\n", b"pay\n"])
        self.assertEqual([line.rsplit(b",", 1)[1] for line in after[1:]], [b"pay\n", b"not_pay\n"])
        for raw, updated in zip(before[1:], after[1:], strict=True):
            self.assertEqual(raw.rsplit(b",", 1)[0], updated.rsplit(b",", 1)[0])

    def reject_before_load(self):
        with patch.object(self.batch, "NativeModel") as model:
            with self.assertRaises((ValueError, OSError)):
                decision70.run(self.args)
        model.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_changed_pdf_rejected(self):
        (self.pdfs / (self.ids[1] + ".pdf")).write_bytes(b"%PDF-1.4\n% different document")
        self.reject_before_load()

    def test_changed_raw_csv_rejected(self):
        self.csv_path.write_bytes(self.csv_path.read_bytes().replace(b"QQ00DEMO", b"QQ00FAKE"))
        self.reject_before_load()

    def test_changed_ledger_bytes_rejected(self):
        with sqlite3.connect(self.ledger) as conn:
            conn.execute("INSERT INTO blacklist VALUES ('another fictional supplier', NULL, NULL)")
        self.reject_before_load()

    def test_changed_accepted_count_rejected(self):
        self.receipt["accepted"] = 1
        self.seal_records()
        self.reject_before_load()

    def test_source_with_another_baseline_rejected(self):
        self.receipt["baseline"] = "different fictional baseline"
        self.seal_records()
        self.reject_before_load()

    def test_hashed_wrong_per_invoice_flags_rejected(self):
        self.records[0]["ledger_sha256"] = self.records[1]["ledger_sha256"]
        self.seal_records()
        self.reject_before_load()

    def test_duplicate_record_rejected(self):
        self.records[1] = self.records[0].copy()
        self.seal_records()
        self.reject_before_load()

    def test_symlink_to_identical_pdf_rejected(self):
        pdf = self.pdfs / (self.ids[0] + ".pdf")
        copy = self.root / "same.pdf"
        pdf.rename(copy)
        pdf.symlink_to(copy)
        self.reject_before_load()

    def test_refuses_tampered_native_source(self):
        altered = self.root / "unverified-source"
        altered.mkdir()
        for name in ("model.py", "decision_inputs.py", "checkpoint.json", "decision_protocol.json"):
            (altered / name).write_bytes((self.source / name).read_bytes())
        (altered / "decision_batch.py").write_text("raise AssertionError('unverified import')\n")
        with self.assertRaises((OSError, ValueError)):
            decision70.load_sources(altered, decision70.LEDGER_MODULE)

    def test_existing_output_is_preserved(self):
        self.output.mkdir()
        (self.output / "predictions.csv").write_bytes(b"already present")
        with patch.object(self.batch, "NativeModel", return_value=SimpleNamespace(tokenizer=Tokenizer())), \
             patch.object(self.batch, "generate_one", side_effect=self.generation):
            with self.assertRaises((ValueError, OSError)):
                decision70.run(self.args)
        self.assertEqual((self.output / "predictions.csv").read_bytes(), b"already present")

    def test_second_generation_failure_publishes_no_output(self):
        def fail_second(native, row, protocol, answers):
            if row["id"] == self.ids[1]:
                raise RuntimeError("fictional interruption")
            return self.generation(native, row, protocol, answers)

        with patch.object(self.batch, "NativeModel", return_value=SimpleNamespace(tokenizer=Tokenizer())), \
             patch.object(self.batch, "generate_one", side_effect=fail_second) as generate:
            with self.assertRaises((ValueError, RuntimeError)):
                decision70.run(self.args)
        self.assertEqual(2, generate.call_count)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
