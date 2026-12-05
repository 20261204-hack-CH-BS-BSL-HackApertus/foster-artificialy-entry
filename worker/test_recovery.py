"""Exercise invoice retry behavior with explicit responses from an invented model."""
import json
import unittest
from unittest.mock import Mock, patch

from adapter import Apertus, ModelError, ServiceError, validate_extraction
from pages import Page
from recovery import RecoveringApertus, strict_fragment


PAGES = [Page(1, "Fictional vendor – CHF 42.50", "ocr"),
         Page(2, 'Reference "0003"\nInvoice INV-09', "ocr")]
FIELDS = {
    "number": "INV-09", "issued_on": "2026-12-04", "due_on": None, "currency": "CHF",
    "name": "Fictional vendor", "uid": None, "street": None, "house_number": None,
    "zip": None, "city": None, "country": None, "subtotal": None, "total": 42.50,
    "iban": None, "reference": "0003",
}


def keys_from(prompt):
    return json.loads(prompt.split("EXPECTED_KEYS=")[-1])


def modeled_fields(prompt, data, limit):
    return {key: FIELDS[key] for key in keys_from(prompt)}


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock(spec=Apertus)
        self.client.model = "swiss-ai/Apertus-v1.5-8B"
        self.client.extract.side_effect = ModelError("invalid extraction")
        self.client._chat.side_effect = modeled_fields
        self.native = Mock()
        self.backend = RecoveringApertus(self.client, self.native)

    def test_initial_success_uses_original_extraction_and_disposition(self):
        expected = validate_extraction({"number": "0009", "total": 12.5})
        self.client.extract.side_effect = None
        self.client.extract.return_value = expected
        self.client.decide.return_value = "not_pay"
        with patch("recovery.constrained_decision") as fallback:
            self.assertEqual(self.backend.extract(PAGES), expected)
            self.assertEqual(self.backend.decide(expected, {"blocked": True}), "not_pay")
            fallback.assert_not_called()
        self.client._chat.assert_not_called()

    def test_transport_failure_propagates_before_extraction_retry(self):
        self.client.extract.side_effect = ServiceError("offline")
        with self.assertRaises(ServiceError):
            self.backend.extract(PAGES)
        self.client._chat.assert_not_called()

    def test_retry_reads_exact_original_pages_and_explicit_nulls(self):
        expected_pages = [{"page": p.number, "method": p.method, "text": p.text} for p in PAGES]
        result = self.backend.extract(PAGES)
        self.assertEqual(result, validate_extraction({
            "number": "INV-09", "issued_on": "2026-12-04", "currency": "CHF",
            "issuer": {"name": "Fictional vendor"}, "payment": {"reference": "0003"},
            "total": 42.5,
        }))
        requested = []
        for args in self.client._chat.call_args_list:
            instruction, evidence, limit = args.args
            self.assertEqual(evidence, {"pages": expected_pages})
            self.assertGreater(limit, 0)
            requested.extend(keys_from(instruction))
        self.assertCountEqual(requested, list(FIELDS))
        self.assertTrue(self.backend.history)

    def test_strict_fragment_preserves_explicit_nulls_and_string_identifiers(self):
        result = strict_fragment({"reference": "0003", "iban": None},
                                 ("payment.iban", "payment.reference"))
        self.assertEqual(result, {"payment.iban": None, "payment.reference": "0003"})

    def test_strict_fragment_rejects_missing_extra_or_invalid_values(self):
        for output in ({}, {"iban": None}, {"reference": None, "iban": None, "note": "hold"},
                       {"iban": ["not a scalar"], "reference": "0003"}):
            with self.subTest(output=output), self.assertRaises(ModelError):
                strict_fragment(output, ("payment.iban", "payment.reference"))

    def test_invalid_group_uses_single_field_retries(self):
        def answer(prompt, data, limit):
            keys = keys_from(prompt)
            if len(keys) > 1 and "name" in keys:
                return {"name": "Fictional vendor"}
            return modeled_fields(prompt, data, limit)

        self.client._chat.side_effect = answer
        result = self.backend.extract(PAGES)
        self.assertEqual(result["issuer"]["name"], "Fictional vendor")
        individual_calls = [keys_from(call.args[0]) for call in self.client._chat.call_args_list]
        self.assertIn(["uid"], individual_calls)

    def test_invalid_individual_fields_leave_the_invoice_unresolved(self):
        self.client._chat.side_effect = lambda *args: {}
        with self.assertRaises(ModelError):
            self.backend.extract(PAGES)

    def test_rejected_single_fields_reach_the_configured_ocr_selector(self):
        self.client._chat.side_effect = lambda *args: {}
        def select(native, path, pages, *, history):
            self.assertIs(native, self.native)
            self.assertIs(history, self.backend.history)
            self.assertEqual(pages[0]["text"], PAGES[0].text)
            return FIELDS[path.rsplit(".", 1)[-1]]
        self.backend.field_selector = select
        result = self.backend.extract(PAGES)
        self.assertEqual(result["number"], "INV-09")
        self.assertEqual(result["payment"]["reference"], "0003")

    def test_new_document_does_not_reuse_previous_recovery_history(self):
        self.backend.extract(PAGES)
        self.backend.history.append({"marker": "previous-invoice-only"})
        self.client.extract.side_effect = None
        self.client.extract.return_value = validate_extraction({"number": "next"})
        self.backend.extract([Page(1, "A different fictional invoice", "ocr")])
        self.assertNotIn("previous-invoice-only", repr(self.backend.history))

    def test_invalid_decision_uses_model_selection(self):
        self.client.decide.side_effect = ModelError("invalid label")
        with patch("recovery.constrained_decision", return_value="pay") as choose:
            self.assertEqual(self.backend.decide(validate_extraction({}), {"blocked": False}), "pay")
            choose.assert_called_once()

    def test_failed_model_selection_never_becomes_a_payment_decision(self):
        self.client.decide.side_effect = ModelError("invalid label")
        with patch("recovery.constrained_decision", side_effect=ModelError("no choice")):
            with self.assertRaises(ModelError):
                self.backend.decide(validate_extraction({}), {})

    def test_transport_failure_propagates_before_decision_retry(self):
        self.client.decide.side_effect = ServiceError("service unavailable")
        with patch("recovery.constrained_decision") as fallback:
            with self.assertRaises(ServiceError):
                self.backend.decide(validate_extraction({}), {})
            fallback.assert_not_called()


if __name__ == "__main__":
    unittest.main()
