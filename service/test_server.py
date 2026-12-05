"""Exercise the invoice client's loopback HTTP contract without loading weights."""

import json
import unittest
from http.client import HTTPConnection
from threading import Thread

from model import ContextLimit, MODEL_ID
from server import make_server


class StubModel:
    def __init__(self):
        self.calls = []
        self.failure = None
        self.reply = ('{"disposition":"not_pay"}', "stop", 24, 9)

    def generate(self, messages, max_tokens):
        self.calls.append((messages, max_tokens))
        if self.failure is not None:
            raise self.failure
        return self.reply


class LoopbackTests(unittest.TestCase):
    def setUp(self):
        self.backend = StubModel()
        self.server = make_server(self.backend, port=0)
        self.addCleanup(self.server.server_close)
        self.thread = Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        self.thread.start()
        self.addCleanup(self.thread.join, 2)
        self.addCleanup(self.server.shutdown)

    @staticmethod
    def request_data():
        return {
            "model": MODEL_ID, "temperature": 0, "stream": False, "max_tokens": 48,
            "messages": [
                {"role": "system", "content": "Return the disposition as JSON."},
                {"role": "user", "content": '{"printed":{"currency":"CHF"}}'},
            ],
        }

    def post(self, data, headers=None, path="/v1/chat/completions"):
        body = data if isinstance(data, bytes) else json.dumps(data).encode("utf-8")
        connection = HTTPConnection(*self.server.server_address, timeout=5)
        try:
            connection.request("POST", path, body, {"Content-Type": "application/json", **(headers or {})})
            response = connection.getresponse()
            return response.status, response.read()
        finally:
            connection.close()

    def test_runner_can_consume_the_completion(self):
        request = self.request_data()
        self.assertEqual(self.server.server_address[0], "127.0.0.1")
        status, body = self.post(request)
        self.assertEqual(status, 200)
        payload = json.loads(body)
        self.assertEqual(payload["model"], MODEL_ID)
        self.assertEqual(len(payload["choices"]), 1)
        choice = payload["choices"][0]
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertEqual(choice["message"], {"role": "assistant", "content": self.backend.reply[0]})
        self.assertEqual(self.backend.calls, [(request["messages"], 48)])

    def test_completion_budget_is_reported(self):
        self.backend.reply = ('{"disposition":', "length", 25, 48)
        status, body = self.post(self.request_data())
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["choices"][0]["finish_reason"], "length")

    def test_invalid_controls_are_rejected_before_inference(self):
        for key, value in (
            ("model", "unrelated-model"), ("temperature", 0.5), ("stream", True),
            ("max_tokens", 0), ("max_tokens", 1025), ("max_tokens", True),
            ("messages", [{"role": "assistant", "content": "only an assistant"}]),
        ):
            with self.subTest(key=key, value=value):
                data = self.request_data()
                data[key] = value
                status, _ = self.post(data)
                self.assertTrue(400 <= status < 500)
        self.assertEqual(self.backend.calls, [])

    def test_oversize_body_is_rejected_before_decoding(self):
        status, _ = self.post(b"x" * (96 * 1024 + 1))
        self.assertEqual(status, 413)
        self.assertEqual(self.backend.calls, [])

    def test_untrusted_http_origins_and_hosts_are_rejected(self):
        for headers in ({"Origin": "https://example.invalid"}, {"Host": "example.invalid"}):
            with self.subTest(headers=headers):
                status, _ = self.post(self.request_data(), headers)
                self.assertTrue(400 <= status < 500)
        self.assertEqual(self.backend.calls, [])

    def test_context_limit_is_an_invoice_level_error(self):
        self.backend.failure = ContextLimit("synthetic-sensitive-marker")
        status, body = self.post(self.request_data())
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(body)["error"]["code"], "context_length_exceeded")
        self.assertNotIn(b"synthetic-sensitive-marker", body)

    def test_model_errors_keep_private_messages_out_of_the_response(self):
        self.backend.failure = RuntimeError("synthetic-sensitive-marker")
        status, body = self.post(self.request_data())
        self.assertTrue(500 <= status < 600)
        self.assertNotIn(b"synthetic-sensitive-marker", body)


if __name__ == "__main__":
    unittest.main()
