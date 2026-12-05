"""Currency evidence tests using invented OCR fragments and source locations."""
import unittest

from currency_evidence import evidence


def pages(*texts):
    return [{"page": n, "method": "ocr", "text": text} for n, text in enumerate(texts, 1)]


class CurrencyEvidenceTests(unittest.TestCase):
    def test_swiss_abbreviations_require_payment_context_and_an_explicit_qualifier(self):
        for marker in ("SFr.", "Fr. suisses"):
            self.assertTrue(any(r.code == "CHF" and r.marker == marker
                                for r in evidence(pages("Amount due: " + marker + " 17.50"))))
        hits = evidence(pages("Supplier in Switzerland\nAmount: Fr. 17.50"))
        self.assertTrue(any(r.kind == "ambiguous" for r in hits))
        self.assertFalse(any(r.code == "CHF" for r in hits))

    def test_foreign_symbols_and_iso_currency_pairs_remain_evidence(self):
        hits = evidence(pages("Exchange currencies: EUR/CHF\nAmount due USD 12.50 or £10.00"))
        self.assertEqual({r.code for r in hits if r.kind == "supported"}, {"CHF", "EUR"})
        self.assertEqual({r.marker for r in hits if r.kind == "unsupported"}, {"USD", "£"})

    def test_iso_codes_words_and_euro_sign_keep_the_printed_marker(self):
        for marker, code in (("CHF", "CHF"), ("EUR", "EUR"), ("euros", "EUR"), ("€", "EUR")):
            with self.subTest(marker=marker):
                text = f"Total: 81.20 {marker}"
                records = evidence(pages(text))
                self.assertTrue(any(r.marker == marker and (r.kind, r.code) == ("supported", code)
                                    for r in records))

    def test_explicit_swiss_franc_names_in_four_languages(self):
        for marker in ("Swiss francs", "francs suisses", "Schweizer Franken", "franchi svizzeri"):
            with self.subTest(marker=marker):
                text = f"Total: 18.50 {marker}"
                self.assertTrue(any(r.kind == "supported" and r.code == "CHF" and r.marker in text
                                    for r in evidence(pages(text))))

    def test_unqualified_franc_abbreviation_is_ambiguous_near_an_amount(self):
        records = evidence(pages("Amount due: Fr. 19.90"))
        self.assertTrue(any(r.kind == "ambiguous" and r.code is None and r.marker == "Fr."
                            for r in records))
        self.assertFalse(any(r.code == "CHF" for r in records))

    def test_printed_franc_with_amount_can_be_offered_as_an_interpretation(self):
        for text in ("Amount due: Fr. 420.00", "Total (Fr.)\n420.00"):
            with self.subTest(text=text):
                interpretable = [r for r in evidence(pages(text)) if r.can_interpret_franc]
                self.assertTrue(interpretable)
                self.assertTrue(all((r.kind, r.code, r.marker) == ("ambiguous", None, "Fr.")
                                    for r in interpretable))
        self.assertFalse(any(r.can_interpret_franc for r in evidence(pages("Total: CHF 420.00"))))

    def test_conflicting_currency_on_the_same_line_blocks_franc_interpretation(self):
        for text in ("Total: Fr. 420.00 USD", "Total: US dollars, Fr. 420.00",
                     "Total: Fr. 420.00 (£)"):
            with self.subTest(text=text):
                self.assertFalse(any(r.can_interpret_franc for r in evidence(pages(text))))

    def test_location_identifier_fx_and_language_do_not_support_franc_interpretation(self):
        for text in ("Country: FR", "Address: Fr. 4051 Basel", "Reference: Fr. 420.00",
                     "Total (Fr.)", "Exchange rate: Fr. 1.25 per unit",
                     "Document language: fr.", "See the Fr. translation in section 4.20."):
            with self.subTest(text=text):
                self.assertFalse(any(r.can_interpret_franc for r in evidence(pages(text))))

    def test_unsupported_francs_cannot_be_interpreted_as_swiss(self):
        for marker in ("CFA francs", "francs CFP", "Belgian francs"):
            with self.subTest(marker=marker):
                text = f"Total: 75.00 {marker}"
                records = evidence(pages(text))
                self.assertTrue(any(r.kind == "unsupported" and r.code is None for r in records))
                self.assertFalse(any(r.code == "CHF" for r in records))

    def test_spaced_currency_letters_require_financial_context(self):
        for marker, code in (("C H F", "CHF"), ("E U R", "EUR")):
            with self.subTest(marker=marker):
                records = evidence(pages(f"Amount due: 42.00 {marker}"))
                self.assertTrue(any(r.kind == "supported" and r.code == code and r.marker == marker
                                    for r in records))
                self.assertFalse(any(r.code == code for r in evidence(pages(f"Alphabet exercise: {marker}"))))

    def test_language_identifiers_and_ocr_word_fragments_supply_no_currency(self):
        for text in ("Document language: fr.", "Payment reference: QR-CHF-000",
                     "IBAN: CH42 0000 EUR0 0000 0000 0", "Reference: INV-EUR-0007",
                     "OCR transcription: C H Fable and E U Rope"):
            with self.subTest(text=text):
                self.assertEqual(evidence(pages(text)), [])

    def test_adjoining_amount_provides_context_and_locations_are_reproducible(self):
        documents = pages("Page de couverture", "Header\nE U R\nAmount due: 42.00")
        records = evidence(documents)
        self.assertEqual(records, evidence(documents))
        hits = [r for r in records if r.kind == "supported" and r.code == "EUR" and r.marker == "E U R"]
        self.assertTrue(hits)
        for record in hits:
            self.assertEqual((record.page, record.line), (2, 2))
            self.assertIsInstance(record.excerpt, str)
            self.assertIn(record.marker, record.excerpt)
            raw_line = documents[record.page - 1]["text"].splitlines()[record.line - 1]
            self.assertIn(record.marker, raw_line)


if __name__ == "__main__":
    unittest.main()
