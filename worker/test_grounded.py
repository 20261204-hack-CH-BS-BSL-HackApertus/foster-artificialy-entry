"""Invented OCR controls for the last-resort, model-selected field reader."""

import json
import unittest
from unittest.mock import Mock, patch

from adapter import ModelError, _scalar
from grounded import GROUNDING_MISS, candidates, select_field


def printed(text):
    return [{"page": 1, "method": "ocr", "text": text}]


def values(path, text):
    return [candidate.value for candidate in candidates(path, printed(text))]


class GroundedFieldsTests(unittest.TestCase):
    def test_identifiers_keep_their_leading_zeros(self):
        self.assertIn("INV-000091", values("number", "Invoice number: INV-000091"))
        self.assertIn("000123456789", values("payment.reference", "Payment reference: 000123456789"))

    def test_visible_amount_is_normalized_to_a_finite_number(self):
        path = "total"
        choices = values(path, "Invoice total: CHF 1'250.40")
        self.assertIn(1250.40, choices)
        self.assertTrue(all(type(value) in (int, float) and value == _scalar(path, value)
                            for value in choices))

    def test_city_currency_and_account_prefix_do_not_supply_a_country(self):
        text = "4051 Basel\nAmount: CHF 7.90\nIBAN: CH42 0000 0000 0000 0000 0"
        self.assertEqual(values("issuer.address.country", text), [])

    def test_invalid_and_ambiguous_dates_are_excluded(self):
        self.assertEqual(values("issued_on", "Issued on: 03/04/2026"), [])
        self.assertEqual(values("due_on", "Due on: 2026-02-30"), [])
        self.assertIn("2026-11-24", values("issued_on", "Issued on: 2026-11-24"))

    def test_candidates_are_unique_bounded_and_stable(self):
        text = "\n".join(f"Invoice number: REF-{i:08d}" for i in range(30))
        first = candidates("number", printed(text))
        self.assertGreater(len(first), 0)
        self.assertLessEqual(len(first), 12)
        self.assertEqual(len(first), len({item.value for item in first}))
        self.assertEqual(first, candidates("number", printed(text)))
        self.assertTrue(all(item.page == 1 for item in first))

    def test_selection_can_keep_or_decline_printed_currency(self):
        pages = printed("Amount due: CHF 12.60")
        with patch("grounded.native_choice", side_effect=(1, 0)) as predict:
            self.assertEqual(select_field(object(), "currency", pages), "CHF")
            self.assertIsNone(select_field(object(), "currency", pages))
        self.assertEqual(predict.call_count, 2)

    def test_missing_value_still_receives_model_review(self):
        with patch("grounded.native_choice", return_value=0) as predict:
            answer = select_field(object(), "currency", printed("No payment details printed."))
        self.assertIsNone(answer)
        predict.assert_called_once()

    def test_fabricated_value_from_selected_line_is_rejected(self):
        native = Mock()
        native.generate.return_value = ('{"quote":"CHF"}', "stop", 50, 8)
        with patch("grounded.native_choice", side_effect=(1, 1)) as predict:
            with self.assertRaises(ModelError):
                select_field(native, "currency", printed("No payment details printed."))
        self.assertEqual(predict.call_count, 2)
        native.generate.assert_called_once()

    def test_model_can_quote_an_unlisted_literal_invoice_identifier(self):
        native = Mock()
        native.generate.return_value = ('{"quote":"SABLE"}', "stop", 50, 8)
        pages = printed("Invoice number: SABLE\nPurchase order: PO-402")
        seen = []

        def choose(_native, _field, options, _evidence, *, locate=False):
            seen.append(options)
            self.assertEqual(locate, len(seen) == 2)
            if len(seen) == 1:
                self.assertIs(options[-1], GROUNDING_MISS)
                return len(options) - 1
            self.assertIn("SABLE", options[1].value)
            return 1

        with patch("grounded.native_choice", side_effect=choose):
            self.assertEqual(select_field(native, "number", pages), "SABLE")
        self.assertEqual(len(seen), 2)
        native.generate.assert_called_once()
        messages, token_budget = native.generate.call_args.args
        self.assertIn("SABLE", json.dumps(messages))
        self.assertEqual(token_budget, 96)

    def test_second_model_choice_can_establish_absence(self):
        native = Mock()
        with patch("grounded.native_choice", side_effect=(1, 0)) as predict:
            self.assertIsNone(select_field(native, "currency", printed("No price is visible.")))
        self.assertEqual(predict.call_count, 2)
        native.generate.assert_not_called()

    def test_history_does_not_record_raw_evidence_or_extracted_identifiers(self):
        history = []
        invoice = "INV-000091"
        pages = printed(f"Invoice number: {invoice}\nExample Canary Vendor")
        with patch("grounded.native_choice", return_value=0):
            self.assertIsNone(select_field(object(), "number", pages, history=history))
        self.assertTrue(history)
        public_fields = json.dumps(history)
        self.assertNotIn(invoice, public_fields)
        self.assertNotIn("Example Canary Vendor", public_fields)


if __name__ == "__main__":
    unittest.main()
