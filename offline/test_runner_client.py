"""Exercise native recovery over the runner's numeric loopback HTTP connection."""
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
import unittest
from unittest.mock import patch

from adapter import MAX_REQUEST, MAX_RESPONSE, ModelError, validate_extraction
from config import CHAT_PATH, ServiceError
from pages import Page
from runner_client import RunnerApertus


MODEL = "swiss-ai/Apertus-v1.5-8B"
RECOVERY = "/v1/foster/recovery"
FLAGS = {"vendor_match_count": 1, "blacklist_match": False, "paid_before_invoice_issue": None,
         "printed_uid_matches_vendor": None, "printed_name_matches_vendor": True,
         "printed_iban_matches_vendor": None}


def chat(content):
    return 200, {"model": MODEL, "choices": [{"finish_reason": "stop", "message": {
        "role": "assistant", "content": content}}]}


class RunnerClientTests(unittest.TestCase):
    def setUp(self):
        self.requests = []
        self.responses = []
        requests, responses = self.requests, self.responses

        class Handler(BaseHTTPRequestHandler):
            timeout = 2

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append((self.path, self.headers["Host"], self.headers["Content-Type"], body))
                status, value = responses.pop(0) if responses else (503, {})
                data = value if isinstance(value, bytes) else json.dumps(value).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *_):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        self.addCleanup(server.server_close)
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)
        self.host = f"127.0.0.1:{server.server_port}"
        with patch.dict(os.environ, {"FOSTER_APERTUS_MODEL": MODEL,
                                     "FOSTER_APERTUS_ENDPOINT": f"http://{self.host}{CHAT_PATH}"}):
            self.client = RunnerApertus.from_env()
        self.pages = [Page(1, "Invented supplier Álamo", "ocr"), Page(2, "CHF 34.00", "ocr")]
        self.extraction = validate_extraction({"number": "X-0001", "currency": "CHF", "total": 34.0})

    def assert_paths(self, paths):
        self.assertEqual([call[0] for call in self.requests], paths)
        for _, host, media_type, _ in self.requests:
            self.assertEqual((host, media_type), (self.host, "application/json"))
        self.assertEqual(self.responses, [])

    def test_valid_primary_answers_need_no_recovery(self):
        self.responses.extend([chat(json.dumps(self.extraction)), chat('{"disposition":"pay"}')])
        self.assertEqual(self.client.extract(self.pages), self.extraction)
        self.assertEqual(self.client.decide(self.extraction, FLAGS), "pay")
        self.assert_paths([CHAT_PATH, CHAT_PATH])

    def test_recovery_sends_original_evidence_and_returns_validated_answers(self):
        self.responses.extend([chat("invalid JSON"), (200, {"model": MODEL, "result": self.extraction}),
                               chat('{"disposition":"unknown"}'), (200, {"model": MODEL, "result": "not_pay"})])
        self.assertEqual(self.client.extract(self.pages), self.extraction)
        self.assertEqual(self.client.decide(self.extraction, FLAGS), "not_pay")
        self.assert_paths([CHAT_PATH, RECOVERY, CHAT_PATH, RECOVERY])
        self.assertEqual(self.requests[1][3], {"model": MODEL, "operation": "extract", "pages": [
            {"page": page.number, "method": page.method, "text": page.text} for page in self.pages]})
        self.assertEqual(self.requests[3][3], {"model": MODEL, "operation": "decide",
                                                "extraction": self.extraction, "flags": FLAGS})

    def test_unavailable_or_unusable_recovery_keeps_original_model_error(self):
        for fallback in [(404, {}), (405, {}), (413, {}), (422, {"error": {"code": "recovery_unusable"}}),
                         (400, {"error": {"code": "context_length_exceeded"}})]:
            with self.subTest(status=fallback[0]):
                self.requests.clear()
                self.responses.extend([chat("{"), fallback])
                with self.assertRaisesRegex(ModelError, "Model output is invalid JSON"):
                    self.client.extract(self.pages)
                self.assert_paths([CHAT_PATH, RECOVERY])

    def test_primary_service_error_is_fatal_without_recovery(self):
        self.responses.append((503, {}))
        with self.assertRaises(ServiceError):
            self.client.decide(self.extraction, FLAGS)
        self.assert_paths([CHAT_PATH])

    def test_bad_recovery_response_is_a_service_error_and_is_not_retried(self):
        for fallback in [(500, {}), (200, b"{"), (200, {"model": "another-model", "result": "pay"}),
                         (200, {"model": MODEL}), (200, {"model": MODEL, "result": "unknown"}),
                         (200, b"x" * (MAX_RESPONSE + 1))]:
            with self.subTest(status=fallback[0], response_type=type(fallback[1]).__name__):
                self.requests.clear()
                self.responses.extend([chat("{}"), fallback])
                with self.assertRaises(ServiceError):
                    self.client.decide(self.extraction, FLAGS)
                self.assert_paths([CHAT_PATH, RECOVERY])

    def test_partial_extraction_cannot_be_promoted_to_an_accepted_prediction(self):
        self.responses.extend([chat("{"), (200, {"model": MODEL, "result": {"number": "X-0001"}})])
        with self.assertRaises(ServiceError):
            self.client.extract(self.pages)
        self.assert_paths([CHAT_PATH, RECOVERY])

    def test_blank_and_oversize_documents_make_no_requests(self):
        for text in ["  ", "z" * (MAX_REQUEST + 1)]:
            with self.subTest(characters=len(text)), self.assertRaises(ModelError):
                self.client.extract([Page(1, text, "ocr")])
        self.assert_paths([])


if __name__ == "__main__":
    unittest.main()
