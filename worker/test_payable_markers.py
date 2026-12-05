"""Synthetic controls for the R5 evidence adapter used by the final currency choice."""
import unittest

from payable_markers import markers_for_quote, payable_markers


def pages(*texts):
    return [{"page": n, "method": "ocr", "text": text} for n, text in enumerate(texts, 1)]


class PayableMarkerTests(unittest.TestCase):
    def test_direct_franc_total_is_an_interpretation(self):
        markers = payable_markers(pages("Total: Fr. 25.40"))
        self.assertTrue(any((m.code, m.basis, m.marker) == ("CHF", "franc_interpretation", "Fr.")
                            for m in markers))
        self.assertFalse(any(m.basis == "printed_marker" for m in markers))

    def test_only_the_window_with_direct_currency_supplies_an_interpretation(self):
        documents = pages("Description: meter service", "Payment reference: QR-Fr.-0004",
                          "Receipt copy\nTotal: Fr. 25.40", "Thank you for your order")
        matches = [m for m in payable_markers(documents) if m.basis == "franc_interpretation"]
        self.assertTrue(matches)
        self.assertEqual({(m.page, m.line, m.marker, m.code) for m in matches}, {(3, 2, "Fr.", "CHF")})

    def test_bare_amount_and_country_supply_no_currency(self):
        markers = payable_markers(pages("Supplier country: Switzerland\nAmount payable: 25.40"))
        self.assertFalse(any(m.code in {"CHF", "EUR"} for m in markers))

    def test_printed_supported_and_foreign_markers_keep_their_evidence_basis(self):
        for token in ("CHF", "EUR"):
            with self.subTest(token=token):
                markers = payable_markers(pages(f"Total: {token} 25.40"))
                self.assertTrue(any((m.marker, m.code, m.basis) == (token, token, "printed_marker")
                                    for m in markers))
        for token in ("USD", "Belgian francs"):
            with self.subTest(token=token):
                markers = payable_markers(pages(f"Total: 25.40 {token}"))
                self.assertTrue(any(m.basis == "unsupported" and m.code is None for m in markers))
                self.assertFalse(any(m.basis == "franc_interpretation" for m in markers))

    def test_localized_quote_requires_matching_source_even_after_space_and_case_normalization(self):
        document = pages("Receipt cover", "Section header\nTotal: Fr.   25.40")
        markers = payable_markers(document)
        args = dict(page=2, line=2)
        for quote in ("Fr.", "  fR. ", "Ｆｒ．"):
            with self.subTest(quote=quote):
                selected = list(markers_for_quote(markers, **args, quote=quote))
                self.assertTrue(selected)
                self.assertTrue(all((m.marker, m.page, m.line) == ("Fr.", 2, 2) for m in selected))
        for page, line, quote in ((1, 2, "Fr."), (2, 1, "Fr."), (2, 2, "Fr. 25.40 overdue"),
                                  (2, 2, "Total: Fr.   25.40"), (2, 2, "25.40"), (2, 2, "CHF")):
            with self.subTest(page=page, line=line, quote=quote):
                self.assertEqual(list(markers_for_quote(markers, page=page, line=line, quote=quote)), [])

    def test_normalized_multiword_marker_retains_original_spelling_and_location(self):
        markers = payable_markers(pages("Total: 10.00 Swiss francs", "Total: 25.40 Swiss francs"))
        matches = list(markers_for_quote(markers, page=2, line=1, quote="  SWISS   FRANCS  "))
        self.assertTrue(matches)
        self.assertEqual({(m.marker, m.page, m.line, m.basis) for m in matches},
                         {("Swiss francs", 2, 1, "printed_marker")})


if __name__ == "__main__":
    unittest.main()
