"""Exercise Kaggle's submission protocol using invented invoices and an in-memory transport."""

import csv
import hashlib
import io
import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import patch
from urllib import error

import submit_once as app


COMPETITION = "hackapertus-artificialy"
API = "https://api.kaggle.com/v1/competitions.CompetitionApiService/"
STORAGE = "https://storage.googleapis.com/synthetic-bucket/fictional-upload"
JSON_ENDPOINT = "https://www.googleapis.com/upload/storage/v1/b/fictional-test-bucket/o"
JSON_SESSION = JSON_ENDPOINT + "?uploadType=resumable&upload_id=fictional-session-id"
DUMMY_TOKEN = "noncredential-for-offline-tests"
REFERENCE = 37


class Response(io.BytesIO):
    def __init__(self, document=None, status=200):
        super().__init__(json.dumps(document or {}).encode())
        self.status = status


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        state = self.root / "state"
        state.mkdir(mode=0o700)
        self.options = SimpleNamespace(
            csv=self.root / "submission.csv",
            audit=self.root / "audit.json",
            template=self.root / "template.csv",
            state_dir=state,
            status_only=False,
        )
        self.journal = state / "submission-receipt.json"
        self.rows = [[f"doc-{i:012x}", '{"number":"example"}', "pay"] for i in range(200)]
        self.write_csv(self.options.csv, self.rows)
        self.write_csv(self.options.template, [[row[0], "", ""] for row in self.rows])
        self.audit = {
            "model": "swiss-ai/Apertus-v1.5-8B",
            "revision": "1519de0ae7f3d114879291810a58259966f64c99",
            "accepted": {"test": 200, "train": 8},
            "expected": {"test": 200, "train": 8},
            "failures": {"test": {}, "train": {}},
            "train_controls": {
                "class_counts": {"pay": 4, "not_pay": 4},
                "weighted_extraction": 0.5,
                "balanced_accuracy": 0.5,
                "product": 0.25,
            },
        }
        self.update_audit()
        self.calls = []
        self.histories = {}
        self.quota = 10
        self.status = "PENDING"
        self.score = "0.00000"
        self.row = None
        self.publish_history = True
        self.storage_url = STORAGE
        self.create_result = {"message": "fixture accepted", "ref": REFERENCE}
        self.fail_after_create = False
        self.rpc_error = None
        self.enterContext(patch.dict(os.environ, {"KAGGLE_API_TOKEN": DUMMY_TOKEN}))
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("unexpected network call")))
        self.enterContext(patch("socket.getaddrinfo", side_effect=AssertionError("unexpected DNS lookup")))
        self.enterContext(patch.object(app.request, "build_opener", side_effect=self.opener))

    @staticmethod
    def write_csv(path, rows):
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["id", "extraction", "disposition"])
            writer.writerows(rows)

    def update_audit(self):
        self.audit["submission_sha256"] = hashlib.sha256(self.options.csv.read_bytes()).hexdigest()
        self.options.audit.write_text(json.dumps(self.audit), encoding="utf-8")

    def opener(self, handler):
        self.assertIsNone(handler.redirect_request(None, None, 307, "", {}, "https://example.invalid/"))
        return self

    def metadata(self, description):
        return {
            "ref": REFERENCE,
            "teamName": "Foster",
            "fileName": "submission.csv",
            "description": description,
            "totalBytes": self.options.csv.stat().st_size,
            "status": self.status,
        }

    def open(self, req, timeout):
        self.assertGreater(timeout, 0)
        if req.full_url in {STORAGE, JSON_SESSION}:
            self.assertEqual(req.get_method(), "PUT")
            self.assertIsNone(req.get_header("Authorization"))
            self.assertIsNone(req.get_header("Cookie"))
            self.assertEqual(req.data, self.options.csv.read_bytes())
            self.assertEqual(int(req.get_header("Content-length")), len(req.data))
            self.calls.append("PUT")
            return Response(status=201)

        self.assertTrue(req.full_url.startswith(API), "unexpected Kaggle RPC origin")
        method = req.full_url[len(API):]
        self.calls.append(method)
        self.assertEqual(req.get_method(), "POST")
        self.assertEqual(req.get_header("Authorization"), "Bearer " + DUMMY_TOKEN)
        self.assertEqual(req.get_header("Content-type"), "application/json")
        body = json.loads(req.data)
        if self.rpc_error and self.rpc_error[0] == method:
            status, document = self.rpc_error[1:]
            if status >= 400:
                raise error.HTTPError(req.full_url, status, "fixture API error", {}, Response(document))
            return Response(document)
        if method == "GetSubmission":
            self.assertEqual(body, {"ref": REFERENCE})
            score = {"publicScore": self.score} if self.status == "COMPLETE" else {}
            return Response({**self.row, **score, "status": self.status})
        self.assertEqual(body["competitionName"], COMPETITION)
        if method == "ListSubmissions":
            if self.histories:
                return Response(self.histories[body.get("pageToken", "")])
            return Response({"submissions": [self.row] if self.row and self.publish_history else []})
        if method == "GetSubmissionLimits":
            return Response({"numAllowedNow": self.quota})
        if method == "StartSubmissionUpload":
            self.assertEqual(body, {
                "competitionName": COMPETITION,
                "fileName": "submission.csv",
                "contentLength": self.options.csv.stat().st_size,
                "lastModifiedEpochSeconds": int(self.options.csv.stat().st_mtime),
            })
            return Response({"token": "fictional-file-reference", "createUrl": self.storage_url})
        if method == "CreateSubmission":
            self.assertIn("PUT", self.calls)
            self.assertEqual(body["blobFileTokens"], "fictional-file-reference")
            self.assertIn(self.audit["submission_sha256"][:16], body["submissionDescription"])
            self.assertEqual(json.loads(self.journal.read_bytes())["phase"], "creating")
            self.row = self.metadata(body["submissionDescription"])
            if self.fail_after_create:
                raise error.URLError("fixture disconnected after accepting request")
            return Response(self.create_result)
        self.fail(f"unexpected Kaggle method {method}")

    def test_completed_zero_score_and_120_pending_polls_create_once(self):
        self.assertEqual(app.submit(self.options)["ref"], REFERENCE)
        self.assertEqual(self.calls, ["ListSubmissions", "GetSubmissionLimits", "StartSubmissionUpload",
                                     "PUT", "CreateSubmission"])
        self.options.status_only = True
        for _ in range(120):
            self.assertEqual(app.submit(self.options)["receipt"]["status"], "PENDING")
        self.status = "COMPLETE"
        receipt = app.submit(self.options)["receipt"]
        self.assertEqual(receipt["teamName"], "Foster")
        self.assertEqual(receipt["ref"], REFERENCE)
        self.assertEqual(receipt["publicScore"], self.score)
        self.assertEqual(self.calls.count("GetSubmission"), 121)
        self.assertEqual(self.calls.count("CreateSubmission"), 1)
        self.assertEqual(self.calls.count("PUT"), 1)

    def test_timeout_after_accepted_post_and_delayed_history_do_not_duplicate(self):
        self.fail_after_create = True
        self.publish_history = False
        with self.assertRaises(error.URLError):
            app.submit(self.options)
        for _ in range(5):
            self.assertEqual(app.submit(self.options)["phase"], "creating")
        self.publish_history = True
        self.assertEqual(app.submit(self.options)["ref"], REFERENCE)
        self.assertEqual(self.calls.count("CreateSubmission"), 1)
        self.assertEqual(self.calls.count("PUT"), 1)

    def test_accepted_reply_without_reference_reconciles_history(self):
        self.create_result = {"message": "fixture accepted"}
        with self.assertRaises(ValueError):
            app.submit(self.options)
        self.assertEqual(app.submit(self.options)["ref"], REFERENCE)
        self.assertEqual(self.calls.count("CreateSubmission"), 1)

    def test_preexisting_same_description_on_second_history_page(self):
        self.options.status_only = True
        description = "Foster — Apertus v1.5 8B invoice extraction " + self.audit["submission_sha256"][:16]
        self.histories = {
            "": {"submissions": [], "nextPageToken": "older"},
            "older": {"submissions": [self.metadata(description)]},
        }
        self.assertEqual(app.submit(self.options)["ref"], REFERENCE)
        self.assertEqual(self.calls, ["ListSubmissions", "ListSubmissions"])

    def test_other_team_size_filename_do_not_claim_receipt(self):
        description = "Foster — Apertus v1.5 8B invoice extraction " + self.audit["submission_sha256"][:16]
        for key, value in [("teamName", "Another team"), ("totalBytes", 1), ("fileName", "another.csv")]:
            with self.subTest(key=key):
                self.row = {**self.metadata(description), key: value}
                with self.assertRaises(ValueError):
                    app.submit(self.options)
                self.assertFalse(self.journal.exists())
        self.assertNotIn("PUT", self.calls)

    def test_all_kaggle_api_error_forms_stop_before_upload(self):
        cases = [(403, {"code": 403, "message": "not admitted"}),
                 (200, {"code": 429, "message": "try later"}),
                 (200, {"error": {"code": 403, "message": "not admitted"}}),
                 (200, {"hasError": True, "message": "try later"})]
        for status, document in cases:
            with self.subTest(status=status, document=document):
                self.rpc_error = ("GetSubmissionLimits", status, document)
                with self.assertRaises((ValueError, error.HTTPError)):
                    app.submit(self.options)
                self.assertFalse(self.journal.exists())
        self.assertNotIn("StartSubmissionUpload", self.calls)
        self.assertNotIn("PUT", self.calls)

    def test_google_storage_json_session_uploads_without_the_kaggle_credential(self):
        self.storage_url = JSON_SESSION
        self.assertEqual(app.submit(self.options)["ref"], REFERENCE)
        self.assertEqual(self.calls.count("PUT"), 1)
        self.assertEqual(self.calls.count("CreateSubmission"), 1)

    def test_google_json_origin_only_accepts_the_resumable_upload_route(self):
        query = "?uploadType=resumable&upload_id=fictional-session-id"
        invalid_urls = [
            "https://www.googleapis.com/storage/v1/b/fictional-test-bucket/o" + query,
            "https://www.googleapis.com/upload/storage/v1/b//o" + query,
            JSON_ENDPOINT + "/extra" + query,
            JSON_ENDPOINT + "?uploadType=media&upload_id=fictional-session-id",
            JSON_ENDPOINT + "?uploadType=resumable",
            JSON_ENDPOINT + "?uploadType=resumable&upload_id=",
            JSON_SESSION + "&another=unrequested",
            JSON_SESSION + "&upload_id=other-session-id",
            JSON_SESSION + "#unrequested",
            JSON_SESSION.replace("https://", "https://fixture@"),
            JSON_SESSION.replace(".com/", ".com:444/"),
            JSON_SESSION.replace("www.googleapis.com", "api.example.invalid"),
        ]
        for url in invalid_urls:
            with self.subTest(url=url):
                self.storage_url = url
                with self.assertRaises(ValueError):
                    app.submit(self.options)
        self.assertNotIn("PUT", self.calls)
        self.assertNotIn("CreateSubmission", self.calls)

    def test_untrusted_signed_destination_cannot_receive_any_bytes(self):
        for url in ["http://storage.googleapis.com/plaintext", "https://example.invalid/upload",
                    "https://storage.googleapis.com.example.invalid/upload",
                    "https://user@storage.googleapis.com/forbidden", "https://storage.googleapis.com:444/forbidden"]:
            with self.subTest(url=url):
                self.storage_url = url
                with self.assertRaises(ValueError):
                    app.submit(self.options)
        self.assertNotIn("PUT", self.calls)
        self.assertNotIn("CreateSubmission", self.calls)

    def test_zero_quota_status_only_and_failed_scoring_preserve_quota(self):
        self.options.status_only = True
        self.assertEqual(app.submit(self.options)["phase"], "new")
        self.assertEqual(self.calls, ["ListSubmissions"])
        self.options.status_only = False
        self.quota = 0
        with self.assertRaises(ValueError):
            app.submit(self.options)
        self.assertNotIn("PUT", self.calls)
        self.quota = 10
        app.submit(self.options)
        self.status = "ERROR"
        self.assertEqual(app.submit(self.options)["receipt"]["status"], "ERROR")
        self.assertEqual(self.calls.count("CreateSubmission"), 1)

    def test_audited_bytes_must_be_the_bytes_uploaded(self):
        self.options.csv.write_bytes(self.options.csv.read_bytes() + b"\n")
        with self.assertRaises(ValueError):
            app.submit(self.options)
        self.assertEqual(self.calls, [])

    def test_oversized_candidate_with_matching_digest_stays_local(self):
        self.options.csv.write_bytes(b"X" * (10 * 1024 * 1024 + 1))
        self.update_audit()
        with self.assertRaises(ValueError):
            app.submit(self.options)
        self.assertEqual(self.calls, [])

    def test_a_different_validated_candidate_cannot_replace_the_first(self):
        app.submit(self.options)
        self.rows[0][2] = "not_pay"
        self.write_csv(self.options.csv, self.rows)
        self.update_audit()
        touched = len(self.calls)
        with self.assertRaises(ValueError):
            app.submit(self.options)
        self.assertEqual(len(self.calls), touched)

    def test_concurrent_invocations_using_same_state_submit_once(self):
        ready = Barrier(2)

        def run():
            ready.wait(timeout=5)
            return app.submit(self.options)["ref"]

        with ThreadPoolExecutor(max_workers=2) as workers:
            results = [workers.submit(run) for _ in range(2)]
            self.assertEqual([result.result(timeout=5) for result in results], [REFERENCE, REFERENCE])
        self.assertEqual(self.calls.count("CreateSubmission"), 1)
        self.assertEqual(self.calls.count("PUT"), 1)

    def test_cli_status_only_uses_explicit_files_and_private_state_directory(self):
        args = ["submit_once.py", str(self.options.csv), str(self.options.audit),
                "--template", str(self.options.template), "--state-dir", str(self.options.state_dir),
                "--status-only"]
        buffer = io.StringIO()
        with patch("sys.argv", args), redirect_stdout(buffer):
            self.assertEqual(app.main(), 0)
        self.assertEqual(json.loads(buffer.getvalue())["phase"], "new")
        self.assertEqual(self.calls, ["ListSubmissions"])

    def test_readable_by_others_state_directory_is_rejected(self):
        self.options.state_dir.chmod(0o755)
        with self.assertRaises(ValueError):
            app.submit(self.options)
        self.assertEqual(self.calls, [])

    def test_incomplete_controls_block_submission(self):
        self.audit["accepted"]["train"] = 7
        self.update_audit()
        with self.assertRaises(ValueError):
            app.submit(self.options)
        self.assertEqual(self.calls, [])

    def test_reordered_output_ids_do_not_match_template(self):
        self.rows[0], self.rows[1] = self.rows[1], self.rows[0]
        self.write_csv(self.options.csv, self.rows)
        self.update_audit()
        with self.assertRaises(ValueError):
            app.submit(self.options)
        self.assertEqual(self.calls, [])


if __name__ == "__main__":
    unittest.main()
