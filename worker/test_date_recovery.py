"""Synthetic checks for the native, evidence-bound date retry."""
import json
import unittest
from unittest.mock import Mock, patch

from adapter import ModelError
from date_recovery import select_field_r3


def ocr(*page_texts):
    return [{"page": page, "method": "ocr", "text": text}
            for page, text in enumerate(page_texts, start=1)]


class DateRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.native = Mock()
        self.native.metadata = {"context_tokens": 4096}

    def test_original_success_and_original_explicit_null_are_final(self):
        with patch("date_recovery.select_field", side_effect=("2024-08-31", None)) as original, \
             patch("date_recovery.choose_option") as choose:
            for expected in ("2024-08-31", None):
                self.assertEqual(select_field_r3(self.native, "issued_on", ocr("31 août 2024")), expected)
        self.assertEqual(original.call_count, 2)
        choose.assert_not_called()

    def test_unrelated_failures_propagate(self):
        for field, error in (("total", ModelError("unresolved money")), ("due_on", OSError("unavailable"))):
            with self.subTest(field=field), patch("date_recovery.select_field", side_effect=error), \
                 patch("date_recovery.choose_option") as choose:
                with self.assertRaises(type(error)) as raised:
                    select_field_r3(self.native, field, ocr("16 September 2024"))
                self.assertIs(raised.exception, error)
                choose.assert_not_called()

    def test_model_can_select_either_interpretation_of_same_printed_slash_date(self):
        pages = ocr("Dates on the sample invoice", "Due on 03/04/2024")
        for answer in ("2024-03-04", "2024-04-03"):
            def choose(_native, path, options, _evidence, *, locate=False):
                self.assertEqual(path, "due_on")
                self.assertIsNone(options[0])
                choices = {item.value: index for index, item in enumerate(options) if item is not None}
                self.assertIn("2024-03-04", choices)
                self.assertIn("2024-04-03", choices)
                self.assertEqual(options[choices[answer]].page, 2)
                return choices[answer]

            with self.subTest(answer=answer), patch("date_recovery.select_field", side_effect=ModelError()), \
                 patch("date_recovery.choose_option", side_effect=choose) as selector:
                self.assertEqual(select_field_r3(self.native, "due_on", pages), answer)
                self.assertTrue(selector.called)

    def test_candidate_dates_can_be_explicitly_declined(self):
        pages = ocr("Delivery date 20 ottobre 2024")
        with patch("date_recovery.select_field", side_effect=ModelError()), \
             patch("date_recovery.choose_option", return_value=0) as selector:
            self.assertIsNone(select_field_r3(self.native, "issued_on", pages))
        self.assertTrue(selector.called)

    def test_explicit_absence_reviews_every_usable_line(self):
        markers = [f"River text word {i:03d}." for i in range(37)]
        pages = ocr("\n".join(markers[:19]), "\n".join(markers[19:]))
        reviewed = []

        def decline(_native, _path, options, evidence, *, locate=False):
            self.assertIsNone(options[0])
            reviewed.append(json.dumps([getattr(item, "value", None) for item in options], default=str))
            reviewed.append(json.dumps(evidence, default=str))
            return 0

        with patch("date_recovery.select_field", side_effect=ModelError()), \
             patch("date_recovery.choose_option", side_effect=decline) as selector:
            self.assertIsNone(select_field_r3(self.native, "issued_on", pages))
        self.assertGreaterEqual(selector.call_count, 2)
        for marker in markers:
            self.assertIn(marker, " ".join(reviewed))

    def test_invalid_native_indices_are_rejected(self):
        for invalid in (-1, 54321, True):
            with self.subTest(invalid=invalid), patch("date_recovery.select_field", side_effect=ModelError()), \
                 patch("date_recovery.choose_option", return_value=invalid):
                with self.assertRaises(ModelError):
                    select_field_r3(self.native, "due_on", ocr("Due on 15 novembre 2024"))

    def test_missing_calendar_evidence_cannot_be_replaced_with_an_invented_date(self):
        self.native.generate.return_value = ('{"quote":"2024-12-24"}', "stop", 30, 8)
        with patch("date_recovery.select_field", side_effect=ModelError()), \
             patch("date_recovery.choose_option", return_value=1) as selector:
            with self.assertRaises(ModelError):
                select_field_r3(self.native, "due_on", ocr("Due date was smudged in transit."))
        self.assertTrue(selector.called)


if __name__ == "__main__":
    unittest.main()
