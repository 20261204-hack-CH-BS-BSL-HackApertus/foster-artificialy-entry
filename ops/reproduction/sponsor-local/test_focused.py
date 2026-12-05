"""Exercise the local PDF path in the Linux runtime with a fictional model and invoice."""
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import focused


class FictionalNative:
    def __init__(self, snapshot, *, already_verified):
        if already_verified or list(snapshot.iterdir()):
            raise ValueError("The fixture requires an empty mount with verification enabled.")
        self.metadata = {**focused.PROFILE, "calls": 0, "prompt_tokens": 0, "generated_tokens": 0,
                         "eos_stops": 0, "length_stops": 0, "generation_s": 0.0}
        self.decisions = 0

    def account(self, tokens, *, constrained=False):
        self.metadata["calls"] += 1
        self.metadata["prompt_tokens"] += 45
        self.metadata["generated_tokens"] += tokens
        self.metadata["length_stops" if constrained else "eos_stops"] += 1
        self.metadata["generation_s"] += 0.01

    def generate(self, messages, max_tokens):
        payload = json.loads(messages[-1]["content"])
        if max_tokens == 1024:
            if not any("BASIL" in page["text"].upper() for page in payload["pages"]):
                raise ValueError("The extraction request lost the printed invoice.")
            answer = {"issuer": {"name": "Basil Invented Studio"}, "number": "LOCAL-22", "currency": "CHF"}
        else:
            if (max_tokens != 48 or payload["printed"]["number"] != "LOCAL-22"
                    or payload["ledger"]["vendor_match_count"] != 1):
                raise ValueError("The decision request lost the printed or ledger evidence.")
            self.decisions += 1
            answer = {"disposition": "not_pay" if self.decisions == 1 else "pay"}
        self.account(9)
        return json.dumps(answer), "stop", 45, 9


def choose_absent(native, question, payload, count):
    options = list(payload["options"].values())
    if len(options) != count or payload["scope"] != "field":
        raise ValueError("Unexpected focused fixture options.")
    native.account(1, constrained=True)
    return next(i for i, item in enumerate(options) if item["verdict"] == "absent")


class SponsorFocusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline = focused.load_pipeline()

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.work = Path(self.folder.name)
        self.weights = self.work / "snapshot"
        self.weights.mkdir()
        self.pdf = self.work / "input.pdf"
        from test_pages import fixture_pdf
        fixture_pdf(self.pdf)
        self.pdf_sha = sha256(self.pdf.read_bytes()).hexdigest()
        self.scratch = self.work / "scratch"
        self.scratch.mkdir()
        self.db = self.work / "sponsor.sqlite"
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.executescript("""
                CREATE TABLE vendors(vendor_key INTEGER,name TEXT,uid TEXT,iban TEXT);
                CREATE TABLE blacklist(name TEXT,uid TEXT,iban TEXT);
                CREATE TABLE paid_invoices(vendor_key INTEGER,invoice_number TEXT,paid_on TEXT);
                INSERT INTO vendors VALUES(7,'Basil Invented Studio',NULL,NULL);
            """)
        self.production = self.pipeline[0]
        self.ledger = self.production.Ledger(self.db)
        self.enterContext(patch.object(focused, "load_pipeline", return_value=self.pipeline))
        self.enterContext(patch.object(self.production, "NativeModel", FictionalNative))
        self.enterContext(patch("adjudicate.decide", choose_absent))

    def predict(self, pdf_hash):
        with focused.open_predictor(self.weights) as predict:
            return predict("doc-a00000000001", self.pdf, pdf_hash, self.ledger, self.scratch)

    def test_fresh_ocr_both_focused_fields_and_fresh_disposition(self):
        result = self.predict(self.pdf_sha)
        self.assertEqual(result["status"], "accepted")
        base = result["focused"]["baseline"]
        row = result["focused"]["result"]
        self.assertEqual(base["pages"], [{"page": 1, "source": "ocr"}])
        self.assertEqual(base["generation"]["calls"], 2)
        self.assertEqual((base["disposition"], result["disposition"]), ("not_pay", "pay"))
        self.assertEqual(row["generation"]["calls"], 3)
        for field in self.production.FIELDS:
            self.assertEqual(row["field_review"][field]["status"], "abstained")
            self.assertEqual(row["field_review"][field]["model_calls"], 1)
        self.assertEqual(result["extraction"], base["extraction"])
        self.assertEqual(result["ledger"], self.ledger.flags(result["extraction"]))
        self.assertEqual(result["baseline_extraction_sha256"],
                         self.production.digest(self.production.canonical(base["extraction"])))

    def test_pdf_mismatch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "wrong_rendered_pdf"):
            self.predict("0" * 64)

    def test_crop_confirmed_identifier_changes_only_the_intended_field(self):
        uid = "CHE-123.456.789"
        text = "Supplier UID " + uid
        cell = {"text": text, "crop_text": text, "crop_box": [10, 10, 290, 30],
                "x": 12, "y": 12, "w": 280, "h": 24, "roles": ["supplier", "uid"]}
        lines = [{"page": 1, "line": 1, "segments": [cell]}]
        capture = {"version": 1, "pdf_sha256": self.pdf_sha, "page_count": 1,
                   "pages": [{"page": 1, "width": 320, "height": 100,
                              "modes": {"6": lines, "11": lines}}]}

        def select(native, question, payload, count):
            choices = list(payload["options"].values())
            self.assertEqual(len(choices), count)
            native.account(1, constrained=True)
            for expected in ("confirm", "supported", "absent"):
                for index, choice in enumerate(choices):
                    if choice["verdict"] == expected:
                        return index
            self.fail("No offered fictional choice")

        with patch("render_export.render_evidence", return_value=capture), patch("adjudicate.decide", select):
            result = self.predict(self.pdf_sha)
        row = result["focused"]["result"]
        self.assertEqual(row["field_review"]["issuer.uid"]["status"], "selected")
        self.assertEqual(row["field_review"]["issuer.uid"]["model_calls"], 2)
        self.assertEqual(row["field_review"]["payment.iban"]["status"], "abstained")
        self.assertEqual(result["extraction"]["issuer"]["uid"], uid)
        base = result["focused"]["baseline"]["extraction"]
        self.assertIsNone(base["issuer"]["uid"])
        self.assertEqual(result["extraction"], {**base, "issuer": {**base["issuer"], "uid": uid}})

    def test_rejected_baseline_cannot_be_exported_as_a_hold(self):
        original, _, selector = self.pipeline
        def rejected(*args):
            return None, "not_pay", "extraction_failure", [], None, None
        with patch.object(focused, "load_pipeline", return_value=(original, rejected, selector)):
            with self.assertRaisesRegex(ValueError, "did not complete"):
                self.predict(self.pdf_sha)

    def test_conflicting_native_profile_is_rejected(self):
        class OtherDevice(FictionalNative):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.metadata["device"] = "other"
        with patch.object(self.production, "NativeModel", OtherDevice):
            with self.assertRaisesRegex(ValueError, "T4 profile"):
                self.predict(self.pdf_sha)

    def test_symlink_in_snapshot_is_rejected_before_loading(self):
        (self.weights / "redirect").symlink_to(self.pdf)
        with self.assertRaisesRegex(ValueError, "regular files"):
            self.predict(self.pdf_sha)
