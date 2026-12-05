"""Synthetic OCR date literals, tested against offsets in the unmodified source."""
import unittest

from dates import date_spans


class PrintedDateTests(unittest.TestCase):
    def assert_literal(self, literal, *expected):
        prefix = "📄 Date: "
        source = prefix + literal + " ;"
        spans = list(date_spans(source))
        self.assertEqual(spans, [(len(prefix), len(prefix) + len(literal), iso) for iso in expected])
        for start, end, _ in spans:
            self.assertEqual(source[start:end], literal)

    def test_month_names_and_ordinals(self):
        cases = [
            ("February 21st, 2026", "2026-02-21"),
            ("1er février 2024", "2024-02-01"),
            ("24. März 2026", "2026-03-24"),
            ("1º maggio 2026", "2026-05-01"),
            ("1° ottobre 2026", "2026-10-01"),
        ]
        for literal, expected in cases:
            with self.subTest(literal=literal):
                self.assert_literal(literal, expected)

    def test_original_offsets_survive_decomposed_month_and_narrow_spaces(self):
        self.assert_literal("29\u202ffévr.\u00a02024".replace("é", "e\u0301"), "2024-02-29")

    def test_unicode_digits_and_separators(self):
        self.assert_literal("２０２６－０８－０９", "2026-08-09")
        self.assert_literal("٢٨‑٠٢‑٢٠٢٦", "2026-02-28")

    def test_order_and_duplicate_elimination_for_ambiguous_slashes(self):
        self.assert_literal("03/04/2026", "2026-04-03", "2026-03-04")
        self.assert_literal("07/07/2026", "2026-07-07")
        self.assert_literal("22/04/2026", "2026-04-22")
        self.assert_literal("04/22/2026", "2026-04-22")

    def test_dotted_and_dashed_day_first_and_year_first_dates(self):
        self.assert_literal("03.04.2026", "2026-04-03")
        self.assert_literal("03-04-2026", "2026-04-03")
        self.assert_literal("2026/03/04", "2026-03-04")

    def test_calendar_validity_and_explicit_year(self):
        for literal in ("31.04.2026", "29 February 2025", "2026-02-30", "00/03/2026",
                        "1er avril 26", "March 3", "30/04/0000", "20260-02-14", "01/02/20260"):
            with self.subTest(literal=literal):
                self.assertEqual(list(date_spans(literal)), [])
        self.assert_literal("31/12/9999", "9999-12-31")

    def test_embedded_identifiers_have_no_partial_date(self):
        for literal in ("INV-2026-02-14", "2026-02-14-X", "Ref2026-02-14",
                        "ORD/27/02/2026/rev", "2026-02-141", "12301/12/2026"):
            with self.subTest(literal=literal):
                self.assertEqual(list(date_spans(literal)), [])

    def test_adjacent_lines_can_form_one_literal(self):
        self.assert_literal("24 décembre\n2026", "2026-12-24")
        self.assertEqual(list(date_spans("24 décembre\n\n2026")), [])
        self.assertEqual(list(date_spans("24 décembre\nOther invoice field\n2026")), [])

    def test_distinct_literals_in_source_order(self):
        first, second = "25 novembre 2026", "2026-12-02"
        text = f"Issue: {first}\nDue: {second}."
        expected = [(text.index(first), text.index(first) + len(first), "2026-11-25"),
                    (text.index(second), text.index(second) + len(second), "2026-12-02")]
        self.assertEqual(list(date_spans(text)), expected)


if __name__ == "__main__":
    unittest.main()
