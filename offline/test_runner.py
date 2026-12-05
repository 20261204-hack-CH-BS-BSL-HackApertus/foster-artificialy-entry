"""Exercise the public CLI with invented data and a loopback protocol fixture."""
import csv
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

from adapter import ModelError, validate_extraction
from config import ModelConfig, ServiceError
from ledger import Ledger
from run import COLUMNS, select_docs, snapshot
from test_pages import fixture_pdf


MODEL = "swiss-ai/Apertus-v1.5-8B"
IDS = ("doc-000000000001", "doc-000000000002", "doc-000000000003")
CLI = Path(__file__).parent / "run.py"


def make_ledger(path):
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE vendors(vendor_key INTEGER, name TEXT, uid TEXT, iban TEXT);
            CREATE TABLE blacklist(name TEXT, uid TEXT, iban TEXT);
            CREATE TABLE paid_invoices(vendor_key INTEGER, invoice_number TEXT, paid_on TEXT);
            INSERT INTO vendors VALUES(12, 'Basil Invented Studio', 'CHE-FAKE', 'INVENTED123');
            INSERT INTO paid_invoices VALUES(12, 'already-settled', '2025-06-01');
        """)


@contextmanager
def endpoint(callback):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                request = json.loads(self.rfile.read(int(self.headers["content-length"])))
                assistant = callback(request)
                response = {"model": MODEL, "choices": [{"finish_reason": "stop", "message": {
                    "role": "assistant", "content": json.dumps(assistant)}}]}
                content = json.dumps(response).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
            except Exception:
                self.send_error(500)

        def log_message(self, *_):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
        finally:
            server.shutdown()
            thread.join(5)


def launch(root, url, target="result"):
    return subprocess.run(
        [sys.executable, str(CLI), "--pdf-dir", str(root), "--ids", str(root / "ids.csv"),
         "--ledger", str(root / "ledger.db"), "--output-dir", str(root / target)],
        capture_output=True, text=True, timeout=30,
        env={**os.environ, "FOSTER_APERTUS_ENDPOINT": url, "FOSTER_APERTUS_MODEL": MODEL})


class RunnerTests(unittest.TestCase):
    def test_public_cli_detects_duplicate_and_records_failed_page(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_ledger(root / "ledger.db")
            (root / "ids.csv").write_text("id\n" + "\n".join(IDS) + "\n")
            fixture_pdf(root / f"{IDS[0]}.pdf")
            fixture_pdf(root / f"{IDS[1]}.pdf")
            (root / f"{IDS[2]}.pdf").write_bytes(b"invalid invented document")
            called = []

            def reply(request):
                self.assertEqual(request["model"], MODEL)
                data = json.loads(request["messages"][1]["content"])
                called.append(data)
                if "pages" in data:
                    self.assertIn("BASIL", data["pages"][0]["text"])
                    return {"number": "new" if len(called) == 1 else "already-settled",
                            "currency": "chf", "total": 55.5, "issued_on": "2026-08-01",
                            "issuer": {"uid": "CHE-FAKE MWST", "name": "Basil Invented Studio"},
                            "payment": {"iban": "INVENTED 123"}}
                self.assertTrue(data["ledger"]["printed_iban_matches_vendor"])
                return {"disposition": "not_pay" if data["ledger"]["paid_before_invoice_issue"] else "pay"}

            with endpoint(reply) as url:
                completed = launch(root, url)
                self.assertEqual(completed.returncode, 0, completed.stderr)
                protected_result = launch(root, url)
                self.assertNotEqual(protected_result.returncode, 0)
            summary = json.loads(completed.stdout)
            self.assertEqual(summary, {"rows": 3, "status_counts": {"accepted": 2, "page_read_failure": 1}})
            self.assertEqual(len(called), 4)
            with (root / "result/predictions.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([row["id"] for row in rows], list(IDS))
            self.assertEqual([row["disposition"] for row in rows], ["pay", "not_pay", "not_pay"])
            self.assertEqual(json.loads(rows[0]["extraction"])["payment"]["iban"], "INVENTED 123")
            self.assertIsNone(json.loads(rows[2]["extraction"])["total"])
            audit = [json.loads(line) for line in (root / "result/provenance.jsonl").read_text().splitlines()]
            self.assertTrue(audit[1]["lookup"]["paid_before_invoice_issue"])
            self.assertEqual(audit[0]["pages"], [{"page": 1, "source": "ocr"}])
            self.assertNotIn("BASIL", (root / "result/provenance.jsonl").read_text())

    def test_ledger_uses_only_prior_payments_and_preserves_uncertainty(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "ledger.sqlite"
            make_ledger(db)
            ledger = Ledger(db)
            value = {"issuer": {"uid": "CHE-FAKE"}, "number": "already-settled"}
            for issued, expected in (("2025-07-01", True), ("2025-05-01", False),
                                     ("2025-06-01", None), (None, None)):
                extraction = validate_extraction({**value, "issued_on": issued})
                self.assertIs(ledger.flags(extraction)["paid_before_invoice_issue"], expected)
            unknown = validate_extraction({"number": "already-settled", "issued_on": "2025-07-01"})
            self.assertIsNone(ledger.flags(unknown)["paid_before_invoice_issue"])

    def test_snapshot_hash_identifies_consumed_bytes_after_original_replaced(self):
        with tempfile.TemporaryDirectory() as tmp:
            original = Path(tmp) / "source"
            copied = Path(tmp) / "captured"
            original.write_bytes(b"first invented input")
            fingerprint = snapshot(original, copied, 1024)
            original.write_bytes(b"different later input")
            self.assertEqual(copied.read_bytes(), b"first invented input")
            self.assertEqual(hashlib.sha256(copied.read_bytes()).hexdigest(), fingerprint)
            with self.assertRaises(ValueError):
                snapshot(original, Path(tmp) / "too-large", 2)

    def test_template_rejects_missing_id_labeled_cells_or_wrong_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ids = [f"doc-{idx:012x}" for idx in range(200)]
            for doc in ids:
                (root / f"{doc}.pdf").touch()
            manifest = root / "submission.csv"

            def write(rows):
                with manifest.open("w", newline="") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(COLUMNS)
                    writer.writerows(rows)

            write([(i, "", "") for i in ids])
            self.assertEqual(len(select_docs(manifest, root, test=True)), 200)
            write([(i, "", "") for i in ids[:-1]])
            with self.assertRaises(ValueError):
                select_docs(manifest, root, test=True)
            write([(i, "", "pay") for i in ids])
            with self.assertRaises(ValueError):
                select_docs(manifest, root, test=True)
            with self.assertRaises(ValueError):
                select_docs(manifest, root, test=False)
            write([(i, "", "") for i in ids])
            (root / f"{ids[0]}.pdf").unlink()
            with self.assertRaises(ValueError):
                select_docs(manifest, root, test=True)

    def test_unavailable_model_is_fatal_and_discards_partial_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_ledger(root / "ledger.db")
            fixture_pdf(root / f"{IDS[0]}.pdf")
            (root / "ids.csv").write_text(f"id\n{IDS[0]}\n")

            def unavailable(_):
                raise RuntimeError("provider fixture unavailable")

            with endpoint(unavailable) as url:
                result = launch(root, url)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse((root / "result").exists())

    def test_endpoint_and_schema_boundaries(self):
        for url in ("https://example.org/v1/chat/completions", "http://192.0.2.1:8080/v1/chat/completions",
                    "http://127.0.0.1:8080/v1/chat/completions?token=invalid"):
            with patch.dict(os.environ, {"FOSTER_APERTUS_MODEL": MODEL, "FOSTER_APERTUS_ENDPOINT": url}):
                with self.assertRaises(ServiceError):
                    ModelConfig.from_env()
        for obj in ({"extra": True}, {"currency": "XYZ"}, {"issued_on": "2026-02-30"}, {"total": True}):
            with self.assertRaises(ModelError):
                validate_extraction(obj)
