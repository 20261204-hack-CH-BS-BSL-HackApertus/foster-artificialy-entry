"""Check loopback transport and per-invoice native accounting using an event-gated fake model."""
from concurrent.futures import ThreadPoolExecutor
import json
from threading import Event, Thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from adapter import ModelError, validate_extraction
from batch_transport import (
    BatchApertus, BatchTransportError, RequestGate, generation_delta, make_batch_server, record_generation,
)
from model import ContextLimit, MODEL_ID


KEYS = ("calls", "eos_stops", "length_stops", "prompt_tokens", "generated_tokens", "generation_s")


class CountingNative:
    def __init__(self):
        self.metadata = dict.fromkeys(KEYS, 0)
        self.entered, self.release, self.finished = Event(), Event(), Event()
        self.error = None
        self.answer, self.reason = {"number": "00017"}, "stop"
        self.begun = 0

    def generate(self, messages, _max_tokens):
        self.begun += 1
        if self.error is not None:
            raise self.error
        slow = json.loads(messages[1]["content"]).get("slow", False)
        if slow:
            self.entered.set()
            if not self.release.wait(timeout=5):
                raise RuntimeError("Synthetic control timed out waiting for release.")
        prompt, output = (41, 9) if slow else (13, 4)
        self.metadata["calls"] += 1
        self.metadata["eos_stops" if self.reason == "stop" else "length_stops"] += 1
        self.metadata["prompt_tokens"] += prompt
        self.metadata["generated_tokens"] += output
        self.metadata["generation_s"] += 0.25
        if slow:
            self.finished.set()
        return json.dumps(self.answer), self.reason, prompt, output


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.native = CountingNative()
        self.server = make_batch_server(self.native, port=0)
        self.thread = Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        self.thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.thread.join, 3)
        self.addCleanup(self.server.shutdown)
        self.addCleanup(self.native.release.set)

    def client(self, *, request=2, drain=2):
        return BatchApertus(self.server, MODEL_ID, request_timeout=request, drain_timeout=drain)

    def test_timed_out_request_owns_its_late_generation_and_the_next_invoice_starts_clean(self):
        client = self.client(request=0.25, drain=2)
        before_a = self.native.metadata.copy()
        draining = Event()
        original_settle = RequestGate.settle

        def observe_drain(gate, ticket, timeout):
            if gate is self.server.request_gate and ticket.started and not ticket.done.is_set():
                draining.set()
            return original_settle(gate, ticket, timeout)

        with patch.object(RequestGate, "settle", observe_drain), ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(client._chat, "Read the synthetic invoice.", {"slow": True}, 32)
            try:
                self.assertTrue(self.native.entered.wait(2))
                self.assertTrue(draining.wait(2))
                self.assertFalse(first.done())
                self.assertEqual(self.native.metadata, before_a)
            finally:
                self.native.release.set()
            with self.assertRaises(BatchTransportError) as caught:
                first.result(timeout=3)
        self.assertEqual(caught.exception.phase, "response_headers")
        self.assertIs(caught.exception.settled, True)
        self.assertFalse(self.server.request_gate.poisoned)
        after_a = self.native.metadata.copy()
        self.assertEqual(generation_delta(before_a, after_a, KEYS, settled=True),
                         dict(zip(KEYS, (1, 1, 0, 41, 9, 0.25))))
        self.assertEqual(client._chat("Read the next invoice.", {"slow": False}, 32), self.native.answer)
        self.assertEqual(generation_delta(after_a, self.native.metadata, KEYS, settled=True),
                         dict(zip(KEYS, (1, 1, 0, 13, 4, 0.25))))

    def test_expired_drain_blocks_another_invoice_even_after_late_native_completion(self):
        client = self.client(request=0.25, drain=0.1)
        before = self.native.metadata.copy()
        try:
            with self.assertRaises(BatchTransportError) as caught:
                client._chat("Read the synthetic invoice.", {"slow": True}, 32)
            self.assertTrue(self.native.entered.is_set())
            self.assertEqual(caught.exception.phase, "response_headers")
            self.assertIs(caught.exception.settled, False)
            self.assertTrue(self.server.request_gate.poisoned)
            self.assertEqual(generation_delta(before, self.native.metadata, KEYS, settled=False), {})
            with self.assertRaises(BatchTransportError):
                client._chat("Next invoice.", {"slow": False}, 32)
        finally:
            self.native.release.set()
        self.assertTrue(self.native.finished.wait(2))
        with self.assertRaises(BatchTransportError):
            client._chat("Try the next invoice again.", {"slow": False}, 32)
        self.assertEqual(generation_delta(before, self.native.metadata, KEYS, settled=False), {})
        self.assertEqual((self.native.begun, self.native.metadata["calls"]), (1, 1))
        replacement = CountingNative()
        with make_batch_server(replacement, port=0) as restarted:
            server_thread = Thread(target=restarted.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
            server_thread.start()
            try:
                retried = BatchApertus(restarted, MODEL_ID, request_timeout=2, drain_timeout=2)
                self.assertEqual(retried._chat("Retry the invoice.", {"slow": False}, 32), replacement.answer)
            finally:
                restarted.shutdown()
                server_thread.join(2)
        self.assertEqual((replacement.begun, replacement.metadata["calls"]), (1, 1))
        self.assertTrue(self.server.request_gate.poisoned)

    def test_retired_unclaimed_ticket_cannot_start_a_late_request(self):
        gate = RequestGate()
        first = gate.issue()
        self.assertIsNone(gate.claim("unrecognized"))
        self.assertTrue(gate.settle(first, 0.01))
        second = gate.issue()
        self.assertIsNone(gate.claim(first.token))
        self.assertIs(gate.claim(second.token), second)
        self.assertIsNone(gate.claim(second.token))
        second.done.set()
        self.assertTrue(gate.settle(second, 0.01))
        self.assertFalse(gate.poisoned)

    def test_generation_delta_rejects_malformed_or_nonmonotone_native_counts(self):
        before = dict(zip(KEYS, (3, 2, 1, 30, 9, 1.0)))
        after = dict(zip(KEYS, (4, 3, 1, 41, 12, 1.25)))
        corrupt = (("calls", True), ("eos_stops", 2), ("prompt_tokens", 29),
                   ("generated_tokens", 12.5), ("generation_s", float("inf")),
                   ("generation_s", float("nan")), ("generation_s", 0.1))
        for key, invalid in corrupt:
            with self.subTest(counter=key, invalid=invalid):
                with self.assertRaises(ValueError):
                    generation_delta(before, {**after, key: invalid}, KEYS, settled=True)
        self.assertEqual(generation_delta(before, after, KEYS, settled=True),
                         dict(zip(KEYS, (1, 1, 0, 11, 3, 0.25))))

    def test_checkpoint_acceptance_requires_two_settled_consistent_native_calls(self):
        before = dict(zip(KEYS, (3, 2, 1, 30, 9, 1.0)))
        valid = dict(zip(KEYS, (5, 4, 1, 66, 21, 1.5)))
        single = dict(zip(KEYS, (4, 3, 1, 46, 15, 1.25)))
        extraction = validate_extraction({"number": "00017"})
        cases = ((True, valid, "accepted", "settled"),
                 (True, single, "incomplete_inference", "settled"),
                 (False, valid, "incomplete_inference", "unresolved"),
                 (True, {**valid, "eos_stops": 3}, "inference_failure", "unresolved"))
        for settled, after, status, accounting in cases:
            row = {"status": "accepted", "extraction": extraction, "disposition": "not_pay"}
            with self.subTest(settled=settled, status=status):
                record_generation(row, before, after, KEYS, settled=settled)
                self.assertEqual((row["status"], row["generation_accounting"]), (status, accounting))
                if status == "accepted":
                    self.assertEqual((row["extraction"], row["disposition"]), (extraction, "not_pay"))
                    self.assertEqual(row["generation"], dict(zip(KEYS, (2, 2, 0, 36, 12, 0.5))))
                else:
                    self.assertIsNone(row["extraction"])
                    self.assertIsNone(row["disposition"])
                    self.assertEqual(row["generation"], dict(zip(KEYS, (1, 1, 0, 16, 6, 0.25)))
                                     if accounting == "settled" else {})
                if status == "inference_failure":
                    self.assertEqual(row["error_class"], "GenerationAccountingError")

    def test_typed_extraction_disposition_and_recoverable_model_failures_are_preserved(self):
        client = self.client()
        pages = [SimpleNamespace(number=1, method="ocr", text="Synthetic invoice number 00017.")]
        extraction = client.extract(pages)
        self.assertEqual(extraction, validate_extraction({"number": "00017"}))
        self.native.answer = {"disposition": "not_pay"}
        self.assertEqual(client.decide(extraction, {}), "not_pay")
        self.native.reason = "length"
        with self.assertRaisesRegex(ModelError, "completion budget"):
            client.decide(extraction, {})
        self.native.error = ContextLimit("Synthetic private marker.")
        with self.assertRaisesRegex(ModelError, "context window") as caught:
            client.extract(pages)
        self.assertNotIn("Synthetic private marker", str(caught.exception))
        self.assertFalse(self.server.request_gate.poisoned)

    def test_loopback_http_413_is_a_document_error_and_precedes_generation(self):
        client = self.client()
        with patch("server.MAX_REQUEST_BYTES", 8):
            with self.assertRaisesRegex(ModelError, "size of this document"):
                client._chat("Extract synthetic fields.", {"value": "readable text"}, 8)
        self.assertEqual(self.native.begun, 0)
        self.assertFalse(self.server.request_gate.poisoned)

    def test_client_pins_loopback_port_model_and_finite_deadlines(self):
        address = self.server.server_address
        self.assertEqual(address[0], "127.0.0.1")
        gate = self.server.request_gate
        for host, port in (("localhost", address[1]), ("192.0.2.1", address[1]), ("127.0.0.1", 0)):
            with self.subTest(host=host, port=port), self.assertRaises(ValueError):
                BatchApertus(SimpleNamespace(server_address=(host, port), request_gate=gate), MODEL_ID)
        with self.assertRaises(ValueError):
            BatchApertus(self.server, "other-model")
        for request, drain in ((451, 1), (1, 61), (0, 1), (float("nan"), 1), (True, 1)):
            with self.subTest(request=request, drain=drain), self.assertRaises(ValueError):
                self.client(request=request, drain=drain)
        client = self.client(request=450, drain=60)
        self.assertEqual((client._config.host, client._config.port), address)


if __name__ == "__main__":
    unittest.main()
