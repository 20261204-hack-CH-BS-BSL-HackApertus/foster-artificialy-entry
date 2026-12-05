"""Synthetic controls for printed anchors and alternative readings of two-digit years."""
import unittest

from short_years import short_readings


def pages(*texts):
    return [{"page": page, "method": "ocr", "text": text}
            for page, text in enumerate(texts, start=1)]


class ShortYearTests(unittest.TestCase):
    def test_repeated_literals_on_one_line_keep_original_character_offsets(self):
        text = "📄 Due: ０３.０４.２６; other date: ０３.０４.２６"
        literal = "０３.０４.２６"
        records = short_readings(pages(text), include_century_choices=True)
        for offset in (text.index(literal), text.rindex(literal)):
            options = {r.value for r in records if (r.page, r.line, r.source_start) == (1, 1, offset)}
            self.assertEqual(options, {"1926-04-03", "1926-03-04", "2026-04-03", "2026-03-04"})

    def test_full_date_on_another_page_anchors_both_printed_slash_readings(self):
        records = short_readings(pages("Header\nIssued: 19 January 2026",
                                       "Payment terms\nDue: 03/04/26"))
        self.assertEqual([r.value for r in records], ["2026-04-03", "2026-03-04"])
        for row in records:
            self.assertEqual((row.page, row.line, row.anchor_page, row.anchor_line), (2, 2, 1, 2))
            self.assertIn("03/04/26", row.evidence)

    def test_fiscal_year_anchors_a_spelled_date_with_zero_padded_day(self):
        records = short_readings(pages("Fiscal year: 2026\nDue: 01 février 26"))
        self.assertEqual([r.value for r in records], ["2026-02-01"])
        self.assertIn("01 février 26", records[0].evidence)
        self.assertEqual((records[0].line, records[0].anchor_line), (2, 1))

    def test_only_matching_year_suffix_may_anchor_the_short_literal(self):
        self.assertEqual(short_readings(pages("Issued: 12 January 2025\nDue: 23/04/26")), [])
        rows = short_readings(pages("Fiscal year: 1926\nDue: 23/04/26"))
        self.assertEqual([row.value for row in rows], ["1926-04-23"])

    def test_conflicting_visible_centuries_preclude_expansion(self):
        records = short_readings(pages("Issued: 12 January 1926\nFiscal year: 2026\nDue: 23/04/26"))
        self.assertEqual(records, [])

    def test_identifiers_amounts_postcodes_and_masked_anchors_do_not_set_the_century(self):
        for apparent_anchor in ("Invoice number: 2026", "Invoice number: 2026-06-01",
                                "Ref: INV-2026-06-01", "Amount: CHF 2026", "Postcode: 2026",
                                "Fiscal year: 20██", "Issued: 19 January 20XX"):
            with self.subTest(apparent_anchor=apparent_anchor):
                self.assertEqual(short_readings(pages(apparent_anchor + "\nDue: 23/04/26")), [])

    def test_invalid_and_masked_short_literals_produce_no_candidates(self):
        for literal in ("31/04/26", "29 février 26", "23/04/2█", "23/04/xx"):
            with self.subTest(literal=literal):
                self.assertEqual(short_readings(pages("Fiscal year: 2026\nDue: " + literal)), [])

    def test_unanchored_centuries_and_date_orders_are_explicit_choices(self):
        for literal in ("03.04.26", "03/04/26"):
            with self.subTest(literal=literal):
                documents = pages(f"Due: {literal}")
                self.assertEqual(short_readings(documents), [])
                records = short_readings(documents, include_century_choices=True)
                self.assertEqual(len(records), 4)
                for year in ("1926", "2026"):
                    self.assertEqual([r.value for r in records if r.value.startswith(year)],
                                     [f"{year}-04-03", f"{year}-03-04"])
                for row in records:
                    self.assertEqual(row.year_basis, "century_interpretation")
                    self.assertEqual((row.anchor_page, row.anchor_line), (None, None))
                    self.assertIn(literal, row.evidence)

    def test_optional_mode_uses_the_actual_printed_years(self):
        one = short_readings(pages("Fiscal year: 1926\nDue: 19/04/26"), include_century_choices=True)
        self.assertEqual([(r.value, r.year_basis, r.anchor_page, r.anchor_line) for r in one],
                         [("1926-04-19", "printed_anchor", 1, 1)])
        competing = short_readings(pages("Issued: 20 January 1826\nFiscal year: 2026\nDue: 19/04/26"),
                                   include_century_choices=True)
        self.assertCountEqual([(r.value, r.year_basis) for r in competing],
                              [("1826-04-19", "competing_anchors"), ("2026-04-19", "competing_anchors")])

    def test_unrelated_context_year_cannot_be_used_as_a_literal_anchor(self):
        records = short_readings(pages("Issued: 12 January 2025\nDue: 23/04/26"),
                                 include_century_choices=True)
        self.assertCountEqual([r.value for r in records], ["1926-04-23", "2026-04-23"])
        self.assertTrue(all(r.year_basis == "century_interpretation"
                            and r.anchor_page is None and r.anchor_line is None for r in records))

    def test_leap_year_validity_is_checked_separately_for_each_century(self):
        rows = short_readings(pages("Due: 29/02/00"), include_century_choices=True)
        self.assertEqual([(r.value, r.year_basis) for r in rows], [("2000-02-29", "century_interpretation")])

    def test_distinct_short_dates_are_kept_with_their_source_lines(self):
        document = "\n".join(f"Due: {day}.05.26" for day in range(15, 20))
        rows = short_readings(pages(document), include_century_choices=True)
        expected = [(f"{year}-05-{day}", 1, line) for line, day in enumerate(range(15, 20), start=1)
                    for year in (1926, 2026)]
        self.assertCountEqual([(r.value, r.page, r.line) for r in rows], expected)

    def test_optional_mode_still_excludes_reference_and_masked_literals(self):
        records = short_readings(pages("Payment reference: 03.04.26\nDue: ██.04.26"),
                                 include_century_choices=True)
        self.assertEqual(records, [])


if __name__ == "__main__":
    unittest.main()
