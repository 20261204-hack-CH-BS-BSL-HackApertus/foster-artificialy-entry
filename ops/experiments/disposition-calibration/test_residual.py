import unittest

import residual


def fixture():
    return {"printed_status": {f: "present" for f in residual.CORE}, "as_of_issue_registry": {
        "blacklist_match": False, "paid_before_invoice_issue": None, "printed_iban_matches_vendor": True,
        "printed_name_matches_vendor": None, "printed_uid_matches_vendor": True, "vendor_match_count": 1},
            "amounts_dates_currency": {"subtotal": 64, "total": 80, "issued_on": "2026-01-04",
                                       "due_on": "2026-01-14", "currency": "CHF"},
            "creditor_iban_checksum_valid": True}


class ResidualTests(unittest.TestCase):
    def test_unknown_is_not_conflict(self):
        value = fixture()
        value["printed_status"]["number"] = "ocr_missed"
        out = residual.project("a", "fit", "supplier", 0.0, value, True, False)
        self.assertAlmostEqual(out["features"]["missing_core"], 1 / 6)
        self.assertEqual(out["features"]["corroboration"], 1)
        self.assertFalse(out["explicit_conflict"])

    def test_recognizes_observed_conflicts(self):
        value = fixture()
        value["as_of_issue_registry"]["paid_before_invoice_issue"] = True
        value["printed_status"]["issuer.name"] = "conflicting"
        value["amounts_dates_currency"]["subtotal"] = 100
        out = residual.project("a", "pdf", None, 4, value, False, True)
        self.assertTrue(out["explicit_conflict"])
        self.assertEqual(out["conflict_reasons"], ["paid_before_invoice_issue", "conflicting_printed_supplier"])
        self.assertTrue(out["features"]["numeric_or_date_conflict"])
        self.assertEqual(out["features"]["missing_core"], 0)

    def test_l1_bounding(self):
        self.assertEqual(residual.project_l1([2.,-3.]), [2.,-3.])
        self.assertEqual(residual.project_l1([10.,-10.,1.]), [6.,-6.,0.])
        self.assertEqual(residual.project_l1([100.,-1.,-1.]), [12.,0.,0.])

    def test_fixed_native_margin_is_present(self):
        a = residual.project("a", "fit", "x", 0., fixture(), True, True)
        b = residual.project("b", "fit", "y", 0., fixture(), True, True)
        balanced = residual.fit_model([a, b], {"a": 0, "b": 1})
        self.assertTrue(all(v == 0.0 for v in balanced))
        for r in (a, b):
            r["margin"] = 5.
        correction = residual.fit_model([a, b], {"a": 0, "b": 1})
        offset = residual.dot(correction, residual.vector(a))
        self.assertLess(offset, -1.)
        self.assertLess(sum(map(abs, correction)), residual.BUDGET + 1.e-9)
        self.assertAlmostEqual((2. + offset) - (1. + offset), 1.)
        with self.assertRaises(ValueError):
            residual.fit_model([a, b], {"a": 0, "b": 1, "outside": 1})

    def test_missing_membership_fails(self):
        with self.assertRaises(ValueError):
            residual.forecast([], {})

    def test_grouped_fit_ignores_own_held_label(self):
        from unittest.mock import patch
        rows = []
        labels = {}
        groups = (("fit", 64, 48), ("history", 32, 14), ("pdf", 8, 8))
        for name, size, suppliers in groups:
            for i in range(size):
                key = "history"+str(i) if name == "pdf" and i < 4 else name+str(i)
                supplier = name+str(i % suppliers) if name != "pdf" else None
                row = residual.project(key, name, supplier, 0., fixture(), True, True)
                rows.append(row)
                if name == "fit":
                    labels[key] = i % 2
        calls = []
        def record_fit(training, targets):
            self.assertEqual({r["case_id"] for r in training}, set(targets))
            calls.append({r["supplier"] for r in training})
            return [len(set(targets)) / 100, 0, 0, 0, 0, 0]
        with patch.object(residual, "fit_model", side_effect=record_fit):
            out = residual.forecast(rows, labels)
        self.assertEqual(len(calls), 49)
        self.assertTrue(all(len(s) == 47 for s in calls[1:]))
        self.assertEqual(len(out["rows"]), 104)
        self.assertEqual(out["rows"][-1]["calibrated_margin"], .64)
        self.assertLess(out["rows"][0]["calibrated_margin"], .64)
