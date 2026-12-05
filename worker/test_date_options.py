"""Physical OCR occurrences and their independently admissible calendar readings."""
import unittest

from date_options import date_options


def pages(*texts):
    return [{"page": number, "method": "ocr", "text": text}
            for number, text in enumerate(texts, start=1)]


class DateOptionTests(unittest.TestCase):
    def test_three_unanchored_short_dates_preserve_all_twelve_readings(self):
        literals = ("03/04/26", "05.06.26", "07/08/26")
        text = "\n".join(f"Date: {literal}" for literal in literals)
        rows = list(date_options(pages(text)))
        self.assertEqual(len(rows), 12)
        for line, (literal, month, day) in enumerate(zip(literals, (4, 6, 8), (3, 5, 7)), 1):
            selected = [r for r in rows if r.literal == literal]
            expected = {f"{year}-{m:02d}-{d:02d}" for year in (1926, 2026)
                        for m, d in ((month, day), (day, month))}
            self.assertEqual({r.value for r in selected}, expected)
            self.assertEqual({(r.page, r.line, r.source_start) for r in selected}, {(1, line, text.index(literal))})
            self.assertTrue(all(r.year_basis == "century_interpretation" and r.anchor_page is None
                                and r.anchor_line is None and r.anchor_excerpt is None for r in selected))

    def test_identical_literals_on_one_line_have_separate_source_positions(self):
        literal = "03/04/26"
        text = f"Issued: {literal}; due: {literal}"
        rows = list(date_options(pages(text)))
        starts = {text.index(literal), text.rindex(literal)}
        self.assertEqual({r.source_start for r in rows}, starts)
        for start in starts:
            self.assertEqual(len([r for r in rows if r.source_start == start and r.literal == literal]), 4)

    def test_four_digit_slash_is_ambiguous_in_day_and_month_only(self):
        rows = list(date_options(pages("Date: 02/11/2026")))
        self.assertCountEqual([r.value for r in rows], ["2026-11-02", "2026-02-11"])
        self.assertTrue(all(r.literal == "02/11/2026" and r.year_basis == "printed_full_date" for r in rows))

    def test_named_dates_retain_raw_unicode_offsets_and_issue_due_context(self):
        issued, due = "1er\u202ffévrier 2024", "29 fe\u0301vrier 2024"
        text = f"📄 Statement\r\nIssued: {issued}\r\nDue: {due}"
        rows = list(date_options(pages("Receipt cover", text)))
        for literal, line, value, label in ((issued, 2, "2024-02-01", "Issued"),
                                             (due, 3, "2024-02-29", "Due")):
            found = [r for r in rows if r.literal == literal and r.value == value]
            self.assertEqual(len(found), 1)
            row = found[0]
            self.assertEqual((row.page, row.line, row.source_start, row.year_basis),
                             (2, line, text.index(literal), "printed_full_date"))
            self.assertIn(label.casefold(), row.excerpt.casefold())
            self.assertEqual(text[row.source_start:row.source_start + len(row.literal)], row.literal)

    def test_matching_single_and_competing_anchors_keep_their_locations(self):
        literal = "19/04/26"
        single = [r for r in date_options(pages("Fiscal year: 1926", f"Due: {literal}")) if r.literal == literal]
        self.assertEqual([(r.value, r.year_basis, r.anchor_page, r.anchor_line) for r in single],
                         [("1926-04-19", "printed_anchor", 1, 1)])
        self.assertIn("Fiscal year: 1926", single[0].anchor_excerpt)
        both = pages("Fiscal year: 1926", f"Fiscal year: 2026\nDue: {literal}")
        readings = [r for r in date_options(both) if r.literal == literal]
        self.assertCountEqual([(r.value, r.year_basis, r.anchor_page, r.anchor_line) for r in readings],
                              [("1926-04-19", "competing_anchors", 1, 1),
                               ("2026-04-19", "competing_anchors", 2, 1)])
        for row in readings:
            year = row.value[:4]
            self.assertIn(f"Fiscal year: {year}", row.anchor_excerpt)
            self.assertNotIn("2026" if year == "1926" else "1926", row.anchor_excerpt)

    def test_relative_terms_without_printed_calendar_date_supply_no_option(self):
        self.assertEqual(list(date_options(pages("Payment terms: net 30 days after receipt."))), [])


if __name__ == "__main__":
    unittest.main()
