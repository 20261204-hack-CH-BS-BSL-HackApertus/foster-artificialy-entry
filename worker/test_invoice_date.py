"""Synthetic controls for invoice-level adjudication of disputed date fields."""
import json
import unittest
from unittest.mock import Mock, patch

from adapter import ModelError
from invoice_date import select_field_r7


RESIDUAL = "The native model retained an unsupported date after checking its components."


def ocr(*texts):
    return [{"page": number, "method": "ocr", "text": text}
            for number, text in enumerate(texts, start=1)]


def option(payload, count, verdict, value=None):
    options = list(payload["options"].values())
    if len(options) != count:
        raise AssertionError("The model's alphabet must match the offered answers.")
    for index, row in enumerate(options):
        if row["verdict"] == verdict and (value is None or row.get("value") == value):
            return index
    raise AssertionError(f"Missing controlled choice {verdict!r}, {value!r}.")


def previous_dispute(_native, path, _pages, *, history=None):
    if history is not None:
        history.append({"method": "native_date_legibility", "path": path,
                        "century_interpretations": 12, "reviewed_batches": 3, "status": "failed"})
    raise ModelError(RESIDUAL)


class InvoiceDateTests(unittest.TestCase):
    def setUp(self):
        self.native = Mock()
        self.native.metadata = {"context_tokens": 4096}

    def test_accepted_r6_date_and_explicit_null_bypass_final_review(self):
        with patch("invoice_date.select_field_r6", side_effect=("2025-03-27", None)) as previous, \
             patch("invoice_date.decide") as choose:
            for expected in ("2025-03-27", None):
                self.assertEqual(select_field_r7(self.native, "issued_on", ocr("Printed 27 March 2025")),
                                 expected)
        self.assertEqual(previous.call_count, 2)
        choose.assert_not_called()

    def test_unrelated_failures_and_transport_propagate_untouched(self):
        cases = (("currency", ModelError(RESIDUAL)), ("due_on", ModelError("Invalid OCR line selection.")),
                 ("issued_on", OSError("Native inference disconnected.")))
        for field, error in cases:
            with self.subTest(field=field, error=type(error)), \
                 patch("invoice_date.select_field_r6", side_effect=error), \
                 patch("invoice_date.decide") as choose:
                with self.assertRaises(type(error)) as caught:
                    select_field_r7(self.native, field, ocr("Invoice issued 2025-03-27."))
                self.assertIs(caught.exception, error)
                choose.assert_not_called()

    def test_all_twelve_short_date_readings_reach_the_native_invoice_choice(self):
        pages = ocr("Issued on: 03/07/26", "Due date: 04/08/26", "Delivery date: 05/09/26")
        expected_values = {f"{year}-{month:02}-{day:02}" for year in (1926, 2026)
                           for month, day in ((3, 7), (7, 3), (4, 8), (8, 4), (5, 9), (9, 5))}
        for expected in ("1926-08-04", "2026-08-04", None):
            history, scopes = [], []

            def decide(_native, _question, payload, count):
                scopes.append(payload["scope"])
                if payload["scope"] == "role":
                    self.assertEqual(count, 2)
                    return 0
                self.assertEqual(payload["scope"], "invoice")
                options = list(payload["options"].values())
                supported = [row for row in options if row["verdict"] == "supported"]
                self.assertEqual({row["value"] for row in supported}, expected_values)
                self.assertEqual({row["year_basis"] for row in supported}, {"century_interpretation"})
                self.assertNotIn("readable", {row["verdict"] for row in options})
                return option(payload, count, "supported" if expected else "ambiguous", expected)

            with self.subTest(expected=expected), \
                 patch("invoice_date.select_field_r6", side_effect=previous_dispute), \
                 patch("invoice_date.decide", side_effect=decide):
                self.assertEqual(select_field_r7(self.native, "due_on", pages, history=history), expected)
            self.assertIn("role", scopes)
            self.assertEqual(scopes.count("invoice"), 1)
            self.assertEqual(history[-1]["typed_date_count"], 12)
            self.assertEqual(history[-1]["invoice_comparisons"], 1)
            self.assertEqual(history[-1]["selection"], "interpreted_date" if expected else "explicit_null")
            if expected:
                self.assertEqual(history[-1]["year_basis"], "century_interpretation")
            self.assertNotIn("04/08/26", json.dumps(history))
            self.assertNotIn("Due date:", json.dumps(history))

    def test_printed_issue_and_due_dates_can_be_selected_independently(self):
        pages = ocr("Date of issue: 2025-03-27", "Payment due date: 2025-04-26")
        for path, expected in (("issued_on", "2025-03-27"), ("due_on", "2025-04-26")):
            history = []

            def decide(_native, _question, payload, count):
                if payload["scope"] == "role":
                    return 0
                self.assertEqual(payload["scope"], "invoice")
                values = {row["value"] for row in payload["options"].values() if row["verdict"] == "supported"}
                self.assertEqual(values, {"2025-03-27", "2025-04-26"})
                return option(payload, count, "supported", expected)

            with self.subTest(path=path), \
                 patch("invoice_date.select_field_r6", side_effect=ModelError(RESIDUAL)), \
                 patch("invoice_date.decide", side_effect=decide):
                self.assertEqual(select_field_r7(self.native, path, pages, history=history), expected)
            self.assertEqual(history[-1]["selection"], "printed_date")
            self.assertEqual(history[-1]["typed_date_count"], 2)
            self.assertEqual(history[-1]["year_basis"], "printed_full_date")

    def test_five_printed_occurrences_survive_role_declines_and_relative_terms(self):
        early_term, late_term = "Returns within 9 days.", "Discount within 7 days."
        pages = ocr(f"Issued on: 17/02/26\nService date: 19/03/26\n{early_term}",
                    f"Delivery date: 21/04/26\nOrder date: 23/05/26\nPayment due: 04/09/26\n{late_term}",
                    "Attachment with general instructions only.")
        readings = {f"{year}-{month:02}-{day:02}" for year in (1926, 2026)
                    for month, day in ((2, 17), (3, 19), (4, 21), (5, 23), (9, 4), (4, 9))}
        history, scopes = [], []

        def decide(_native, _question, payload, count):
            scopes.append(payload["scope"])
            if payload["scope"] == "role":
                return 1
            self.assertEqual(payload["scope"], "invoice")
            supported = [row for row in payload["options"].values() if row["verdict"] == "supported"]
            self.assertEqual({row["value"] for row in supported}, readings)
            self.assertEqual({row["role_vote"] for row in payload["lines"]}, {"no"})
            self.assertEqual({row["literal"] for row in payload["lines"]},
                             {"17/02/26", "19/03/26", "21/04/26", "23/05/26", "04/09/26"})
            due = next(row for row in supported if row["value"] == "2026-09-04")
            self.assertIn("Payment due: 04/09/26", payload["lines"][due["source"]]["nearby_text"])
            context = json.dumps(payload["other_invoice_lines"])
            for term in (early_term, late_term):
                self.assertIn(term, context)
            return option(payload, count, "supported", "2026-09-04")

        with patch("invoice_date.select_field_r6", side_effect=previous_dispute), \
             patch("invoice_date.decide", side_effect=decide):
            self.assertEqual(select_field_r7(self.native, "due_on", pages, history=history), "2026-09-04")
        self.assertEqual(scopes, ["role"] * 5 + ["invoice"])
        self.assertEqual((history[-1]["typed_date_count"], history[-1]["printed_occurrences"]), (12, 5))
        self.assertEqual((history[-1]["selection"], history[-1]["page"], history[-1]["line"]),
                         ("interpreted_date", 2, 3))

    def test_tournament_preserves_every_reading_for_ranking_and_its_selected_winners(self):
        pairs = ((1, 7), (2, 8), (3, 9), (4, 10), (5, 11))
        pages = ocr("\n".join(f"Date: {day:02}/{month:02}/26" for day, month in pairs))
        expected = {f"{year}-{m:02}-{d:02}" for year in (1926, 2026)
                    for day, month in pairs for m, d in ((month, day), (day, month))}
        target, ranked, winners, history = "2026-11-05", [], [], []

        def decide(_native, _question, payload, count):
            if payload["scope"] == "role":
                return 1
            values = [row["value"] for row in payload["options"].values() if row["verdict"] == "supported"]
            if payload["scope"] == "rank":
                self.assertEqual(len(values), count)
                self.assertLessEqual(count, 8)
                ranked.extend(values)
                best = target if target in values else values[0]
                winners.append(best)
                return option(payload, count, "supported", best)
            self.assertEqual(payload["scope"], "invoice")
            self.assertCountEqual(values, winners)
            return option(payload, count, "supported", target)

        with patch("invoice_date.select_field_r6", side_effect=ModelError(RESIDUAL)), \
             patch("invoice_date.decide", side_effect=decide):
            self.assertEqual(select_field_r7(self.native, "due_on", pages, history=history), target)
        self.assertCountEqual(ranked, expected)
        self.assertEqual((history[-1]["ranking_comparisons"], history[-1]["invoice_comparisons"]), (3, 1))

    def test_payment_terms_can_be_declined_without_deriving_a_due_date(self):
        pages = ocr("Invoice date: 2025-03-27\nPayment terms: within 30 days of issue.")
        history, final = [], []

        def terms(_native, _question, payload, count):
            if payload["scope"] == "role":
                return 1
            self.assertEqual(payload["scope"], "invoice")
            offered = {row["value"] for row in payload["options"].values() if row["verdict"] == "supported"}
            self.assertEqual(offered, {"2025-03-27"})
            final.append("terms_only")
            return option(payload, count, "terms_only")

        with patch("invoice_date.select_field_r6", side_effect=ModelError(RESIDUAL)), \
             patch("invoice_date.decide", side_effect=terms):
            self.assertIsNone(select_field_r7(self.native, "due_on", pages, history=history))
        self.assertEqual(final, ["terms_only"])
        self.assertEqual(history[-1]["selection"], "explicit_null")

    def test_no_date_requires_native_localization_of_each_page_then_a_final_decision(self):
        lines = ("Invoice date unreadable in sample.", "Additional sample page without a date.")
        for verdict in ("absent", "unverified"):
            scopes, seen, history = [], [], []

            def decide(_native, _question, payload, count):
                scopes.append(payload["scope"])
                if payload["scope"] == "localize":
                    window = json.dumps(payload["lines"])
                    seen.append(window)
                    if verdict == "unverified" and lines[0] in window:
                        return option(payload, count, "locate")
                    return option(payload, count, "absent")
                if payload["scope"] == "localized":
                    self.assertIn(lines[0], json.dumps(payload["lines"]))
                    return option(payload, count, "unverified")
                self.assertEqual(payload["scope"], "invoice")
                self.assertFalse(any(row["verdict"] == "supported" for row in payload["options"].values()))
                return option(payload, count, verdict)

            with self.subTest(verdict=verdict), \
                 patch("invoice_date.select_field_r6", side_effect=ModelError(RESIDUAL)), \
                 patch("invoice_date.decide", side_effect=decide):
                if verdict == "unverified":
                    with self.assertRaises(ModelError):
                        select_field_r7(self.native, "issued_on", ocr(*lines), history=history)
                else:
                    self.assertIsNone(select_field_r7(self.native, "issued_on", ocr(*lines), history=history))
            self.assertIn("localize", scopes)
            self.assertEqual(scopes.count("localized"), int(verdict == "unverified"))
            self.assertEqual(scopes[-1], "invoice")
            for line in lines:
                self.assertIn(line, " ".join(seen))
                self.assertNotIn(line, json.dumps(history))
            self.assertEqual(history[-1].get("selection") == "explicit_null", verdict == "absent")

    def test_invalid_native_decision_cannot_complete_a_date(self):
        for invalid in (-1, 999, True, "A"):
            with self.subTest(invalid=invalid), \
                 patch("invoice_date.select_field_r6", side_effect=ModelError(RESIDUAL)), \
                 patch("invoice_date.decide", return_value=invalid) as choose:
                with self.assertRaises(ModelError):
                    select_field_r7(self.native, "issued_on", ocr("Invoice date: 2025-03-27"))
                self.assertTrue(choose.called)

    def test_empty_ocr_cannot_support_a_date_or_an_abstention(self):
        with patch("invoice_date.select_field_r6", side_effect=ModelError(RESIDUAL)), \
             patch("invoice_date.decide") as choose:
            with self.assertRaises(ModelError):
                select_field_r7(self.native, "due_on", ocr("  \n  "))
            choose.assert_not_called()


if __name__ == "__main__":
    unittest.main()
