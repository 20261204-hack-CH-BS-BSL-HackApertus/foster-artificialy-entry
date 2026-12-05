"""Invented invoice controls for the bounded date review after a grounded read failed."""
import json
import unittest
from unittest.mock import Mock, patch

from adapter import ModelError
from date_review import select_field_r4


UNVERIFIED = "The model reported a date without verifiable OCR components."


def ocr(*pages):
    return [{"page": number, "method": "ocr", "text": text} for number, text in enumerate(pages, 1)]


class DateReviewTests(unittest.TestCase):
    def setUp(self):
        self.native = Mock()
        self.native.metadata = {"context_tokens": 4096}

    def test_prior_valid_answer_or_explicit_null_completes_the_field(self):
        pages = ocr("Invoice date: 2025-02-17")
        with patch("date_review.select_field_r3", side_effect=("2025-02-17", None)) as prior, \
             patch("date_review.native_letter") as classify:
            self.assertEqual(select_field_r4(self.native, "issued_on", pages), "2025-02-17")
            self.assertIsNone(select_field_r4(self.native, "issued_on", pages))
        self.assertEqual(prior.call_count, 2)
        classify.assert_not_called()
        self.native.generate.assert_not_called()

    def test_trigger_is_specific_to_a_date_with_unverified_ocr_components(self):
        for field, error in (("total", ModelError(UNVERIFIED)),
                             ("issued_on", ModelError("Invalid date review alphabet.")),
                             ("due_on", OSError("Inference transport unavailable"))):
            with self.subTest(field=field, error=type(error)), \
                 patch("date_review.select_field_r3", side_effect=error), \
                 patch("date_review.native_letter") as classify:
                with self.assertRaises(type(error)) as failure:
                    select_field_r4(self.native, field, ocr("Payment terms printed separately"))
                self.assertIs(failure.exception, error)
                classify.assert_not_called()

    def test_redacted_date_can_be_explicitly_declined_by_the_native_specialist(self):
        pages = ocr("Invoice date: ▮▮/▮▮/▮▮▮▮\nNumber of units: 12", "Delivery note supplied separately.")
        with patch("date_review.select_field_r3", side_effect=ModelError(UNVERIFIED)), \
             patch("date_review.native_letter", return_value="A") as classify:
            self.assertIsNone(select_field_r4(self.native, "issued_on", pages))
        self.assertTrue(classify.called)

    def test_native_letter_outside_the_allowed_set_is_rejected(self):
        with patch("date_review.select_field_r3", side_effect=ModelError(UNVERIFIED)), \
             patch("date_review.native_letter", return_value="!") as classify:
            with self.assertRaises(ModelError):
                select_field_r4(self.native, "due_on", ocr("Payment due date: illegible"))
        self.assertTrue(classify.called)

    def test_malformed_quote_needs_a_new_explicit_model_abstention(self):
        history = []
        pages = ocr("Invoice date: ▮▮/▮▮/▮▮▮▮")
        self.native.generate.return_value = ("{invalid", "length", 8, 2)
        with patch("date_review.select_field_r3", side_effect=ModelError(UNVERIFIED)), \
             patch("date_review.native_letter", side_effect=("B", "B", "A")) as classify:
            self.assertIsNone(select_field_r4(self.native, "issued_on", pages, history=history))
        self.assertEqual(classify.call_count, 3)
        self.native.generate.assert_called_once()
        self.assertNotIn("Invoice date:", json.dumps(history, ensure_ascii=False))

    def test_invented_date_and_claim_of_legibility_do_not_complete_the_invoice(self):
        self.native.generate.return_value = ('{"quote":"17 September 2024"}', "stop", 8, 6)
        with patch("date_review.select_field_r3", side_effect=ModelError(UNVERIFIED)), \
             patch("date_review.native_letter", side_effect=("B", "B", "B")) as classify:
            with self.assertRaises(ModelError):
                select_field_r4(self.native, "due_on", ocr("Due date: ▮▮/▮▮/▮▮▮▮"))
        self.assertEqual(classify.call_count, 3)
        self.native.generate.assert_called_once()

    def test_short_date_can_be_selected_with_an_independent_printed_full_year(self):
        pages = ocr("Fiscal year: 2026", "Payment due: 23/04/26")
        with patch("date_review.select_field_r3", side_effect=ModelError(UNVERIFIED)), \
             patch("date_review.native_letter", return_value="B") as classify:
            self.assertEqual(select_field_r4(self.native, "due_on", pages), "2026-04-23")
        self.assertTrue(classify.called)
        self.native.generate.assert_not_called()

    def test_unanchored_short_year_offers_two_centuries_for_native_interpretation(self):
        pages = ocr("Date of issue: 23/04/26")
        for expected in ("1926-04-23", "2026-04-23"):
            def select(_native, _instruction, evidence, labels):
                options = evidence["options"]
                self.assertIsNone(options["A"])
                by_date = {value["date"]: (letter, value) for letter, value in options.items() if value}
                self.assertEqual(set(by_date), {"1926-04-23", "2026-04-23"})
                for letter, value in by_date.values():
                    self.assertIn(letter, labels)
                    self.assertIn("23/04/26", value["printed_evidence"])
                    self.assertEqual(value["year_basis"], "century_interpretation")
                return by_date[expected][0]

            history = []
            with self.subTest(expected=expected), patch("date_review.select_field_r3", side_effect=ModelError(UNVERIFIED)), \
                 patch("date_review.native_letter", side_effect=select) as classify:
                self.assertEqual(select_field_r4(self.native, "issued_on", pages, history=history), expected)
            self.assertTrue(classify.called)
            self.assertEqual(history[-1]["selection"], "interpreted_date")
            self.assertEqual(history[-1]["year_basis"], "century_interpretation")

    def test_declining_both_centuries_requires_native_review_of_each_page(self):
        lines = ("Date of issue: 23/04/26", "Separate shipping details unavailable.")
        pages = ocr(*lines)
        reviewed = []
        readings = set()

        def decline(_native, _instruction, evidence, labels):
            self.assertIn("A", labels)
            if "lines" in evidence:
                reviewed.append(json.dumps(evidence["lines"], ensure_ascii=False, default=str))
            for option in evidence.get("options", {}).values():
                if isinstance(option, dict) and "date" in option:
                    readings.add(option["date"])
            return "A"

        history = []
        with patch("date_review.select_field_r3", side_effect=ModelError(UNVERIFIED)), \
             patch("date_review.native_letter", side_effect=decline):
            self.assertIsNone(select_field_r4(self.native, "issued_on", pages, history=history))
        self.assertEqual(readings, {"1926-04-23", "2026-04-23"})
        for line in lines:
            self.assertIn(line, " ".join(reviewed))
        self.assertEqual(history[-1]["selection"], "explicit_null")

    def test_due_label_does_not_force_a_date_into_the_issue_field(self):
        pages = ocr("Payment due: 23/04/26", "Invoice date: ▮▮▮▮")
        viewed = []

        def decline(_native, _instruction, evidence, _labels):
            viewed.append(json.dumps(evidence, ensure_ascii=False, default=str))
            return "A"

        with patch("date_review.select_field_r3", side_effect=ModelError(UNVERIFIED)), \
             patch("date_review.native_letter", side_effect=decline) as classify:
            self.assertIsNone(select_field_r4(self.native, "issued_on", pages))
        self.assertTrue(classify.called)
        self.assertIn("Payment due: 23/04/26", " ".join(viewed))
        self.assertIn("Invoice date: ▮▮▮▮", " ".join(viewed))

    def test_second_read_can_select_a_short_date_from_a_localized_issue_line(self):
        printed = "Invoice issued: 23.04.26"
        stages = []

        def choose(_native, _instruction, evidence, labels):
            options = evidence.get("options", {})
            dates = {row["date"]: letter for letter, row in options.items()
                     if isinstance(row, dict) and "date" in row}
            if dates:
                self.assertEqual(set(dates), {"1926-04-23", "2026-04-23"})
                if "localized_ocr" in evidence:
                    self.assertIn(printed, evidence["localized_ocr"])
                    stages.append("localized comparison")
                    return dates["2026-04-23"]
                stages.append("first comparison")
                return "A"
            self.assertIn("B", labels)
            if options:
                self.assertIn(printed, options["B"])
                stages.append("select printed line")
            else:
                self.assertIn(printed, json.dumps(evidence["lines"]))
                stages.append("inspect legibility")
            return "B"

        history = []
        with patch("date_review.select_field_r3", side_effect=ModelError(UNVERIFIED)), \
             patch("date_review.native_letter", side_effect=choose):
            answer = select_field_r4(self.native, "issued_on", ocr(printed), history=history)
        self.assertEqual(stages, ["first comparison", "inspect legibility", "select printed line", "localized comparison"])
        self.assertEqual(answer, "2026-04-23")
        self.assertEqual(history[-1]["selection"], "interpreted_date")
        self.assertEqual(history[-1]["year_basis"], "century_interpretation")
        self.native.generate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
