"""Check the offline trained decision route with two fictional invoices and a substitute forward."""
from contextlib import nullcontext
import csv
from io import StringIO
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import foster_one
from sponsor_batch import score_inputs
from sponsor_io import digest
from test_sponsor_batch import fixture, fixture_predictor


class FosterOneSponsorTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        source = fixture(self.root)
        score_inputs(source, fixture_predictor)
        self.args = SimpleNamespace(
            focused_dir=source.output_dir, pdf_dir=source.pdf_dir, ledger=source.ledger,
            snapshot=source.snapshot, bundle=self.root / "model-bundle",
            source=Path(os.environ.get("FOSTER_TEST_HEAD_SOURCE", "/opt/foster-head-source")),
            output_dir=self.root / "trained",
            focused_receipt_sha256=digest((source.output_dir / "receipt.json").read_bytes()),
        )

    def test_registered_decisions_and_order_on_duplicate_prompts(self):
        # The two IDs have identical printed fields and ledger flags, but require separate forwards.
        forward = Mock(side_effect=[(2.0, -1.0, 11, 0.1), (-2.0, 1.0, 13, 0.1)])
        with patch.object(foster_one, "released_forward", return_value=nullcontext(forward)) as loader:
            receipt = foster_one.run(self.args)
        loader.assert_called_once_with(self.args.bundle, self.args.snapshot)
        self.assertEqual(forward.call_count, 2)
        prompt, duplicate = [call.args[0] for call in forward.call_args_list]
        self.assertEqual(prompt, duplicate)
        header, evidence, ending = prompt.split("\n")
        self.assertEqual(header, "Using the printed invoice fields and available register evidence, choose pay or hold.")
        self.assertEqual(ending, "Decision:")
        self.assertEqual(set(json.loads(evidence)), {"printed", "registry"})

        output = self.args.output_dir
        raw = (output / "predictions.csv").read_bytes()
        before = (self.args.focused_dir / "predictions.csv").read_bytes()
        before_lines = before.splitlines(keepends=True)
        expected = before_lines[0] + b"".join(
            line.rsplit(b",", 1)[0] + b"," + verdict
            for line, verdict in zip(before_lines[1:], (b"not_pay\n", b"pay\n"), strict=True)
        )
        self.assertEqual(raw, expected)
        ids = [row["id"] for row in csv.DictReader(StringIO(raw.decode("utf-8"), newline=""))]
        self.assertEqual(ids, ["doc-000000000002", "doc-000000000001"])
        upstream = [json.loads(line) for line in (self.args.focused_dir / "records.jsonl").read_bytes().splitlines()]
        encoded = (output / "records.jsonl").read_bytes()
        records = [json.loads(line) for line in encoded.splitlines()]
        self.assertEqual([row["id"] for row in records], ids)
        self.assertEqual([(row["raw"], row["adapter"]) for row in records], [("pay", "not_pay"), ("not_pay", "pay")])
        for original, current in zip(upstream, records, strict=True):
            self.assertEqual(current["pdf_sha256"], original["pdf_sha256"])
            self.assertEqual(current["extraction_sha256"], original["extraction_sha256"])
            self.assertEqual(current["flags_sha256"], original["ledger_sha256"])
            self.assertEqual(current["prompt_sha256"], digest(prompt.encode("utf-8")))
        self.assertEqual((receipt["rows"], receipt["native_calls"], receipt["prompt_tokens"]), (2, 2, 24))
        self.assertEqual(receipt["upstream_receipt_sha256"], self.args.focused_receipt_sha256)
        self.assertEqual(receipt["predictions_sha256"], digest(raw))
        self.assertEqual(receipt["records_sha256"], digest(encoded))
        self.assertEqual(json.loads((output / "receipt.json").read_bytes()), receipt)
        self.assertEqual(output.stat().st_mode & 0o777, 0o700)
        self.assertTrue(all(path.stat().st_mode & 0o777 == 0o600 for path in output.iterdir()))

    def test_adjusted_zero_holds_and_changes_original_csv(self):
        forward = Mock(return_value=(1.0, 0.0, 7, 0.1))
        with patch.object(foster_one, "released_forward", return_value=nullcontext(forward)):
            foster_one.run(self.args)
        before = (self.args.focused_dir / "predictions.csv").read_bytes().splitlines(keepends=True)
        after = (self.args.output_dir / "predictions.csv").read_bytes().splitlines(keepends=True)
        self.assertEqual(after[0], before[0])
        self.assertTrue(before[-1].endswith(b",pay\n"))
        self.assertEqual(after[1:], [line.rsplit(b",", 1)[0] + b",not_pay\n" for line in before[1:]])

    def reject_before_forward(self):
        with patch.object(foster_one, "released_forward") as loader, self.assertRaises(ValueError):
            foster_one.run(self.args)
        loader.assert_not_called()
        self.assertFalse(self.args.output_dir.exists())

    def test_requires_independently_bound_receipt(self):
        for invalid in (None, "0" * 64):
            with self.subTest(value=invalid):
                self.args.focused_receipt_sha256 = invalid
                self.reject_before_forward()

    def test_pdf_change_rejected_before_forward(self):
        (self.args.pdf_dir / "doc-000000000001.pdf").write_bytes(b"%PDF-1.4\nchanged fictional fixture\n")
        self.reject_before_forward()

    def test_ledger_change_rejected_before_forward(self):
        with sqlite3.connect(self.args.ledger) as db:
            db.execute("INSERT INTO blacklist VALUES ('Fictional Vendor', NULL, NULL)")
        self.reject_before_forward()

    def test_second_forward_failure_publishes_nothing(self):
        forward = Mock(side_effect=[(0.0, 1.0, 8, 0.0), RuntimeError("fictional interruption")])
        with patch.object(foster_one, "released_forward", return_value=nullcontext(forward)), self.assertRaises(RuntimeError):
            foster_one.run(self.args)
        self.assertEqual(forward.call_count, 2)
        self.assertFalse(self.args.output_dir.exists())

    def test_changed_prompt_source_rejected_before_import(self):
        altered = self.root / "altered-source"
        altered.mkdir()
        (altered / "candidate.py").write_bytes((self.args.source / "candidate.py").read_bytes())
        (altered / "native.py").write_bytes(b"# fictional altered native source\n")
        with patch.object(foster_one, "verified_module") as execute, self.assertRaises(ValueError):
            with foster_one.released_prompt(altered):
                self.fail("Changed prompt source was accepted.")
        execute.assert_not_called()

    def test_changed_hub_loader_rejected_before_import(self):
        self.args.bundle.mkdir()
        (self.args.bundle / "predict.py").write_bytes(b"# fictional altered predictor\n")
        with patch.object(foster_one, "verified_module") as execute, self.assertRaises(ValueError):
            with foster_one.released_forward(self.args.bundle, self.args.snapshot):
                self.fail("Changed Hub loader was accepted.")
        execute.assert_not_called()
