"""Invented OCR controls for the native, schema-limited currency review."""
import json
import unittest
from unittest.mock import Mock, patch

from adapter import ModelError
from currency_review import select_field_r5


UNVERIFIED = "The localized quote is absent from the selected OCR line."


def ocr(*pages):
    return [{"page": number, "method": "ocr", "text": text} for number, text in enumerate(pages, 1)]


def selection(evidence, count, verdict, code=None):
    options = list(evidence["options"].values())
    if len(options) != count:
        raise AssertionError("Controlled options do not match the offered alphabet.")
    for index, option in enumerate(options):
        if option["verdict"] == verdict and (code is None or option.get("code") == code):
            return index
    return None


class CurrencyReviewTests(unittest.TestCase):
    def setUp(self):
        self.native = Mock()
        self.native.metadata = {"context_tokens": 4096}

    def test_prior_currency_and_explicit_null_are_preserved(self):
        with patch("currency_review.select_field_r4", side_effect=("CHF", None)) as prior, \
             patch("currency_review.decide") as choose:
            for expected in ("CHF", None):
                self.assertEqual(select_field_r5(self.native, "currency", ocr("Sum: CHF 42.50")), expected)
        self.assertEqual(prior.call_count, 2)
        choose.assert_not_called()

    def test_unrelated_failures_propagate_before_specialist_review(self):
        for field, error in (("number", ModelError(UNVERIFIED)),
                             ("currency", ModelError("Invalid native OCR line selection.")),
                             ("currency", OSError("Inference service unavailable"))):
            with self.subTest(field=field, kind=type(error)), \
                 patch("currency_review.select_field_r4", side_effect=error), \
                 patch("currency_review.decide") as choose:
                with self.assertRaises(type(error)) as failure:
                    select_field_r5(self.native, field, ocr("Amount due: 54.80"))
                self.assertIs(failure.exception, error)
                choose.assert_not_called()

    def test_only_printed_supported_currency_can_be_chosen(self):
        for printed, code in (("CHF", "CHF"), ("EUR", "EUR")):
            def decide(_native, _question, evidence, count):
                offered = {value["code"] for value in evidence["options"].values()
                           if value["verdict"] == "supported"}
                self.assertEqual(offered, {code})
                index = selection(evidence, count, "supported", code)
                self.assertIsNotNone(index)
                return index

            history = []
            pages = ocr(f"Canary sample supplier\nInvoice total: {printed} 8.75")
            with self.subTest(currency=code), \
                 patch("currency_review.select_field_r4", side_effect=ModelError(UNVERIFIED)), \
                 patch("currency_review.decide", side_effect=decide) as choose:
                self.assertEqual(select_field_r5(self.native, "currency", pages, history=history), code)
            self.assertTrue(choose.called)
            self.assertTrue(history)
            self.assertNotIn("Canary sample supplier", json.dumps(history, ensure_ascii=False))
            self.assertNotIn("8.75", json.dumps(history, ensure_ascii=False))

    def test_native_can_abstain_for_absent_ambiguous_and_unsupported_currency(self):
        for verdict, line in (("absent", "Total amount 8.75"),
                              ("ambiguous", "Account supports CHF and EUR; invoice denomination obscured."),
                              ("unsupported", "Amount payable USD 8.75")):
            reviewed, selected = [], []

            def decline(_native, _question, evidence, count):
                reviewed.append(json.dumps(evidence.get("lines", []), ensure_ascii=False, default=str))
                index = selection(evidence, count, verdict)
                if index is not None:
                    selected.append(verdict)
                    return index
                index = selection(evidence, count, "absent")
                self.assertIsNotNone(index)
                return index

            second_page = "Separate sample dispatch note."
            with self.subTest(verdict=verdict), \
                 patch("currency_review.select_field_r4", side_effect=ModelError(UNVERIFIED)), \
                 patch("currency_review.decide", side_effect=decline) as choose:
                self.assertIsNone(select_field_r5(self.native, "currency", ocr(line, second_page)))
            self.assertTrue(choose.called)
            self.assertIn(verdict, selected)
            for raw in (line, second_page):
                self.assertIn(raw, " ".join(reviewed))

    def test_second_read_can_resolve_a_native_readability_claim(self):
        verdicts = iter(("readable", "supported"))

        def decide(_native, _question, evidence, count):
            verdict = next(verdicts)
            index = selection(evidence, count, verdict, "EUR" if verdict == "supported" else None)
            self.assertIsNotNone(index)
            return index

        with patch("currency_review.select_field_r4", side_effect=ModelError(UNVERIFIED)), \
             patch("currency_review.decide", side_effect=decide) as choose:
            self.assertEqual(select_field_r5(self.native, "currency", ocr("Invoice total EUR 97.30")), "EUR")
        self.assertEqual(choose.call_count, 2)

    def test_repeated_legibility_claim_without_supported_evidence_remains_unresolved(self):
        def insist(_native, _question, evidence, count):
            self.assertFalse(any(option["verdict"] == "supported" for option in evidence["options"].values()))
            index = selection(evidence, count, "readable")
            self.assertIsNotNone(index)
            return index

        with patch("currency_review.select_field_r4", side_effect=ModelError(UNVERIFIED)), \
             patch("currency_review.decide", side_effect=insist) as choose:
            with self.assertRaises(ModelError):
                select_field_r5(self.native, "currency", ocr("Invoice total: xx 20.00"))
        self.assertEqual(choose.call_count, 2)

    def test_invoice_level_review_distinguishes_conversion_from_payable_currency(self):
        conversion = "Indicative conversion equivalent: EUR 90.00"
        payable = "Invoice total payable: CHF 85.00"
        window_choices, comparisons = [], []

        def compare(_native, _question, evidence, count):
            options = evidence["options"]
            offered = {row["code"] for row in options.values() if row["verdict"] == "supported"}
            context = json.dumps(evidence["lines"], ensure_ascii=False, default=str)
            if evidence.get("scope") == "invoice":
                self.assertEqual(offered, {"CHF", "EUR"})
                self.assertIn(conversion, context)
                self.assertIn(payable, context)
                comparisons.append(context)
                code = "CHF"
            else:
                self.assertEqual(len(offered), 1)
                code = next(iter(offered))
                self.assertIn(conversion if code == "EUR" else payable, context)
                window_choices.append(code)
            index = selection(evidence, count, "supported", code)
            self.assertIsNotNone(index)
            return index

        with patch("currency_review.select_field_r4", side_effect=ModelError(UNVERIFIED)), \
             patch("currency_review.decide", side_effect=compare):
            self.assertEqual(select_field_r5(self.native, "currency", ocr(conversion, payable)), "CHF")
        self.assertCountEqual(window_choices, ["CHF", "EUR"])
        self.assertEqual(len(comparisons), 1)

    def test_invalid_native_decision_indices_are_rejected(self):
        for value in (-1, 1000, True, "A"):
            with self.subTest(value=value), \
                 patch("currency_review.select_field_r4", side_effect=ModelError(UNVERIFIED)), \
                 patch("currency_review.decide", return_value=value) as choose:
                with self.assertRaises(ModelError):
                    select_field_r5(self.native, "currency", ocr("Gross amount CHF 45.00"))
                self.assertTrue(choose.called)

    def test_monetary_franc_abbreviation_can_be_interpreted_or_declined(self):
        source = "Total payable: Fr. 12.50"
        for verdict, expected in (("supported", "CHF"), ("ambiguous", None)):
            history = []

            def decide(_native, _question, evidence, count):
                self.assertIn(source, json.dumps(evidence["lines"], ensure_ascii=False))
                supported = [row for row in evidence["options"].values() if row["verdict"] == "supported"]
                self.assertEqual([(row["code"], row["basis"]) for row in supported],
                                 [("CHF", "franc_interpretation")])
                index = selection(evidence, count, verdict, expected)
                self.assertIsNotNone(index)
                return index

            with self.subTest(verdict=verdict), \
                 patch("currency_review.select_field_r4", side_effect=ModelError(UNVERIFIED)), \
                 patch("currency_review.decide", side_effect=decide) as choose:
                answer = select_field_r5(self.native, "currency", ocr(source), history=history)
            self.assertTrue(choose.called)
            self.assertEqual(answer, expected)
            if expected is not None:
                self.assertEqual(history[-1]["selection"], "interpreted_currency")
                self.assertEqual(history[-1]["currency_basis"], "franc_interpretation")
            else:
                self.assertEqual(history[-1]["selection"], "explicit_null")

    def test_foreign_franc_address_and_nondiagnostic_markers_do_not_offer_chf(self):
        for source, verdict in (("Total payable: 12.50 francs CFA", "unsupported"),
                                ("Office address: 8000 Zürich, Switzerland", "absent"),
                                ("Header abbreviation: Fr.", "ambiguous"),
                                ("Total payable: USD 12.50", "unsupported")):
            def decline(_native, _question, evidence, count):
                self.assertFalse(any(row["verdict"] == "supported" and row.get("code") == "CHF"
                                     for row in evidence["options"].values()))
                index = selection(evidence, count, verdict)
                self.assertIsNotNone(index)
                return index

            with self.subTest(source=source), \
                 patch("currency_review.select_field_r4", side_effect=ModelError(UNVERIFIED)), \
                 patch("currency_review.decide", side_effect=decline) as choose:
                self.assertIsNone(select_field_r5(self.native, "currency", ocr(source)))
                self.assertTrue(choose.called)


if __name__ == "__main__":
    unittest.main()
