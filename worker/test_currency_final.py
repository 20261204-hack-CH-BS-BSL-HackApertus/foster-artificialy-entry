"""Synthetic controls for the final, native decision on invoice currency."""
import json
import unittest
from unittest.mock import Mock, patch

from adapter import ModelError
from currency_final import select_field_r6


RESIDUAL = "The native currency selection lacks a verified printed marker."


def ocr(*pages):
    return [{"page": number, "method": "ocr", "text": text}
            for number, text in enumerate(pages, start=1)]


def failed_review(counts):
    def previous(_native, _path, _pages, *, history=None):
        if history is not None:
            history.append({"method": "native_currency_review", "path": "currency",
                            "reviewed_windows": sum(counts.values()), "second_reads": counts["readable"],
                            "invoice_comparisons": 0, "window_verdicts": dict(counts), "status": "failed"})
        raise ModelError(RESIDUAL)
    return previous


def decision(payload, count, verdict, code=None):
    options = list(payload["options"].values())
    if len(options) != count:
        raise AssertionError("Native decision and offered options disagree.")
    for index, option in enumerate(options):
        if option["verdict"] == verdict and (code is None or option.get("code") == code):
            return index
    raise AssertionError(f"Required controlled choice was missing: {verdict} {code}.")


class FinalCurrencyTests(unittest.TestCase):
    def setUp(self):
        self.native = Mock()
        self.native.metadata = {"context_tokens": 4096}

    def test_accepted_prior_currency_and_explicit_null_bypass_the_review(self):
        with patch("currency_final.select_field_r5", side_effect=("EUR", None)) as prior, \
             patch("currency_final.decide") as native_choice:
            for expected in ("EUR", None):
                self.assertEqual(select_field_r6(self.native, "currency", ocr("Payable EUR 8.60")), expected)
        self.assertEqual(prior.call_count, 2)
        native_choice.assert_not_called()

    def test_unrelated_failures_preserve_the_original_exception(self):
        cases = (("number", ModelError(RESIDUAL)), ("currency", ModelError("Wrong response shape.")),
                 ("currency", OSError("Inference service unavailable")))
        for field, error in cases:
            with self.subTest(field=field, error=type(error)), \
                 patch("currency_final.select_field_r5", side_effect=error), \
                 patch("currency_final.decide") as native_choice:
                with self.assertRaises(type(error)) as caught:
                    select_field_r6(self.native, field, ocr("Total payable EUR 8.60"))
                self.assertIs(caught.exception, error)
                native_choice.assert_not_called()

    def test_new_invoice_choice_uses_original_markers_after_untyped_prior_votes(self):
        conversion = "Indicative equivalent: EUR 16.80"
        cases = (({"absent": 2, "ambiguous": 1, "readable": 1},
                  "Invoice total payable: CHF 15.00", "printed_currency", "printed_marker"),
                 ({"absent": 3, "readable": 1},
                  "Invoice total payable: Fr. 15.00", "interpreted_currency", "franc_interpretation"))
        for counts, payable, selection, basis in cases:
            history, payable_evidence, invoice_choices = [], [], []
            pages = ocr("Dispatch note for the synthetic invoice.", conversion, "Payment terms attached.", payable)

            def decide(_native, _question, payload, count):
                if payload["scope"] == "payable":
                    self.assertEqual(count, 2)
                    payable_evidence.append(json.dumps(payload["lines"], ensure_ascii=False))
                    return 0
                if payload["scope"] == "localize":
                    return decision(payload, count, "absent")
                self.assertEqual(payload["scope"], "invoice")
                options = list(payload["options"].values())
                self.assertNotIn("readable", {option["verdict"] for option in options})
                offered = {option["code"] for option in options if option["verdict"] == "supported"}
                self.assertEqual(offered, {"CHF", "EUR"})
                index = decision(payload, count, "supported", "CHF")
                self.assertEqual(options[index]["basis"], basis)
                invoice_choices.append("CHF")
                return index

            with self.subTest(counts=counts, basis=basis), \
                 patch("currency_final.select_field_r5", side_effect=failed_review(counts)), \
                 patch("currency_final.decide", side_effect=decide):
                self.assertEqual(select_field_r6(self.native, "currency", pages, history=history), "CHF")
            self.assertEqual(invoice_choices, ["CHF"])
            self.assertIn(conversion, " ".join(payable_evidence))
            self.assertIn(payable, " ".join(payable_evidence))
            self.assertEqual(history[0]["window_verdicts"], counts)
            self.assertEqual(history[-1]["selection"], selection)
            self.assertEqual(history[-1]["currency_basis"], basis)
            self.assertNotIn("15.00", json.dumps(history))

    def test_null_requires_native_review_of_each_window_and_a_final_invoice_decision(self):
        for verdict, marker in (("absent", "Amount payable 9.95"),
                                ("unsupported", "Amount payable USD 9.95")):
            footer = "Packing note on separate sample page."
            history, localized, finals = [], [], []

            def decide(_native, _question, payload, count):
                context = json.dumps(payload["lines"], ensure_ascii=False)
                if payload["scope"] == "localize":
                    localized.append(context)
                    return decision(payload, count, verdict if marker in context else "absent")
                self.assertEqual(payload["scope"], "invoice")
                kinds = {option["verdict"] for option in payload["options"].values()}
                self.assertNotIn("readable", kinds)
                self.assertNotIn("supported", kinds)
                finals.append(verdict)
                return decision(payload, count, verdict)

            with self.subTest(verdict=verdict), \
                 patch("currency_final.select_field_r5", side_effect=ModelError(RESIDUAL)), \
                 patch("currency_final.decide", side_effect=decide):
                self.assertIsNone(select_field_r6(self.native, "currency", ocr(marker, footer), history=history))
            self.assertIn(marker, " ".join(localized))
            self.assertIn(footer, " ".join(localized))
            self.assertEqual(finals, [verdict])
            self.assertEqual(history[-1]["selection"], "explicit_null")
            self.assertNotIn(footer, json.dumps(history))

    def test_typed_marker_can_still_be_genuinely_declined_at_invoice_scope(self):
        scopes = []

        def decline(_native, _question, payload, count):
            scopes.append(payload["scope"])
            if payload["scope"] == "payable":
                return 0
            if payload["scope"] == "localize":
                return decision(payload, count, "absent")
            self.assertEqual(payload["scope"], "invoice")
            self.assertTrue(any(option.get("code") == "CHF" for option in payload["options"].values()))
            return decision(payload, count, "ambiguous")

        with patch("currency_final.select_field_r5", side_effect=ModelError(RESIDUAL)), \
             patch("currency_final.decide", side_effect=decline):
            history = []
            self.assertIsNone(select_field_r6(self.native, "currency", ocr("Invoice total Fr. 24.50"),
                                              history=history))
        self.assertIn("payable", scopes)
        self.assertEqual(scopes[-1], "invoice")
        self.assertEqual(history[-1]["selection"], "explicit_null")

    def test_localized_unverified_claim_can_still_fail_at_invoice_scope(self):
        line = "Total payable: ~~ 11.30"
        scopes, history = [], []

        def insist(_native, _question, payload, count):
            scope = payload["scope"]
            scopes.append(scope)
            self.assertFalse(any(option.get("code") for option in payload["options"].values()))
            if scope in ("localize", "localized"):
                self.assertIn(line, json.dumps(payload["lines"]))
            return decision(payload, count, "locate" if scope == "localize" else "unverified")

        with patch("currency_final.select_field_r5", side_effect=ModelError(RESIDUAL)), \
             patch("currency_final.decide", side_effect=insist):
            with self.assertRaises(ModelError):
                select_field_r6(self.native, "currency", ocr(line), history=history)
        self.assertEqual(scopes, ["localize", "localized", "invoice"])
        self.assertNotEqual(history[-1].get("selection"), "explicit_null")
        self.assertNotIn(line, json.dumps(history))

    def test_invalid_native_choice_and_transport_do_not_become_null(self):
        for value in (-1, 100, True, "A"):
            with self.subTest(value=value), \
                 patch("currency_final.select_field_r5", side_effect=ModelError(RESIDUAL)), \
                 patch("currency_final.decide", return_value=value) as native_choice:
                with self.assertRaises(ModelError):
                    select_field_r6(self.native, "currency", ocr("Invoice total CHF 22.00"))
                self.assertTrue(native_choice.called)
        error = OSError("Native inference disconnected.")
        with patch("currency_final.select_field_r5", side_effect=ModelError(RESIDUAL)), \
             patch("currency_final.decide", side_effect=error):
            with self.assertRaises(OSError) as caught:
                select_field_r6(self.native, "currency", ocr("Invoice total CHF 22.00"))
        self.assertIs(caught.exception, error)

    def test_empty_ocr_cannot_support_a_value_or_an_abstention(self):
        with patch("currency_final.select_field_r5", side_effect=ModelError(RESIDUAL)), \
             patch("currency_final.decide") as native_choice:
            with self.assertRaises(ModelError):
                select_field_r6(self.native, "currency", ocr("  \n  "))
            native_choice.assert_not_called()


if __name__ == "__main__":
    unittest.main()
