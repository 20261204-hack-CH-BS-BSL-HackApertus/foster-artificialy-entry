import copy
import unittest

import calibration_score as score


def fixture():
    rows, labels = [], {}
    for cohort, (count, supplier_count) in score.SUPPORT.items():
        for index in range(count):
            case_id = f"{cohort}-{index}"
            if cohort == "pdf" and index < 4:
                case_id = f"history-{index}"
            truth = index % 2
            rows.append({
                "case_id": case_id, "cohort": cohort,
                "supplier": None if cohort == "pdf" else f"{cohort}-group-{index % supplier_count}",
                "margin": 4.0 if truth else 0.0,
                "calibrated_margin": 1.0 if truth else -1.0,
                "soft_eligible": True, "strict_eligible": True,
                "explicit_conflict": False, "conflict_reasons": [], "missing_core": True,
                "features": dict.fromkeys(score.FEATURES, 1.0),
            })
            labels[cohort, case_id] = truth
    return rows, labels


class CalibrationScoreTests(unittest.TestCase):
    def setUp(self):
        self.rows, self.truth = fixture()

    def test_threshold_ties_hold_and_strict_rule_stays_disabled(self):
        row = dict(self.rows[0], margin=4.0, calibrated_margin=0.0)
        votes = score.decisions(row)
        self.assertTrue(votes["raw_native"])
        for name in ("calibrated", "scalar_plus4", "relaxed_plus4", "historical_disabled_strict", "all_hold"):
            self.assertFalse(votes[name])
        row.update(margin=4.000001, soft_eligible=False)
        votes = score.decisions(row)
        self.assertTrue(votes["scalar_plus4"])
        self.assertFalse(votes["relaxed_plus4"])
        self.assertFalse(votes["historical_disabled_strict"])
        self.assertFalse(score.decisions(dict(row, margin=0.0))["raw_native"])

    def test_fixed_support_grouping_and_sponsor_product(self):
        result = score.evaluate(self.rows, self.truth)
        fit, history, pdf = (result["cohorts"][k] for k in score.SUPPORT)
        self.assertEqual((fit["suppliers"], history["suppliers"], pdf["suppliers"]), (48, 14, 8))
        self.assertEqual(result["historical_pdf_same_invoice_different_view"], 4)
        self.assertIn("row_removal_sensitivity", pdf["group_basis"])
        self.assertTrue(result["warrants_independent_testing"])
        self.assertEqual(pdf["methods"]["calibrated"]["product"], .6625)
        self.assertEqual(pdf["methods"]["relaxed_plus4"]["product"], .33125)
        self.assertNotIn("product", history["methods"]["calibrated"])
        self.assertNotIn("weighted_extraction", fit["methods"]["raw_native"])

    def test_paired_errors_and_single_supplier_influence(self):
        payable = self.rows[-1]
        hold = self.rows[-2]
        payable["calibrated_margin"] = 0
        hold["calibrated_margin"] = 1
        pdf = score.evaluate(self.rows, self.truth)["cohorts"]["pdf"]
        counts = pdf["methods"]["calibrated"]
        self.assertEqual([counts[k] for k in ("true_approvals", "false_holds", "false_approvals", "true_holds")],
                         [3, 1, 1, 3])
        self.assertEqual(counts["balanced_accuracy"], .75)
        paired = pdf["calibrated_versus"]["all_hold"]
        self.assertEqual((paired["corrected_false_holds"], paired["new_false_approvals"]), (3, 1))
        self.assertEqual(paired["leave_one_supplier_out"]["valid"], 8)
        self.assertEqual(paired["improved_suppliers"], 3)
        self.assertEqual(paired["regressed_suppliers"], 1)
        self.assertAlmostEqual(paired["leave_one_supplier_out"]["minimum"], 5 / 24)

    def test_explicit_double_conflict_is_one_blocked_approval(self):
        row = self.rows[-2]
        row.update(calibrated_margin=1, explicit_conflict=True,
                   conflict_reasons=["blacklist_match", "paid_before_invoice_issue"])
        result = score.evaluate(self.rows, self.truth)
        flags = result["cohorts"]["pdf"]["flag_audit"]
        for flag in ("explicit_conflict", "blacklist_match", "paid_before_invoice_issue",
                     "blocked_paid_prior_or_confirmed_iban_mismatch"):
            self.assertEqual(flags[flag]["methods"]["calibrated"]["false_approvals"], 1)
        self.assertEqual(flags["blocked_paid_prior_or_confirmed_iban_mismatch"]["new_approvals_versus_raw"], 1)
        self.assertFalse(result["development_checks"]["pdf_zero_payments_with_core_conflicts"])
        self.assertFalse(result["warrants_independent_testing"])

    def test_unguarded_candidate_can_expose_other_conflicts(self):
        self.rows[-1].update(explicit_conflict=True, conflict_reasons=["multiple_vendor_matches"])
        result = score.evaluate(self.rows, self.truth)
        flags = result["cohorts"]["pdf"]["flag_audit"]
        self.assertEqual(flags["multiple_vendor_matches"]["methods"]["calibrated"]["approved"], 1)
        self.assertTrue(result["development_checks"]["pdf_zero_payments_with_core_conflicts"])

    def test_view_joins_reject_duplicates_and_exposure_changes(self):
        self.assertRaises(ValueError, score.evaluate, self.rows + [self.rows[0]], self.truth)
        extra = dict(self.truth)
        extra["pdf", "outside"] = 0
        self.assertRaises(ValueError, score.evaluate, self.rows, extra)
        # Preserve each class total; swap two labels only on the second view.
        extra = dict(self.truth)
        extra["pdf", "history-0"], extra["pdf", "history-1"] = 1, 0
        self.assertRaisesRegex(ValueError, "view_overlap", score.evaluate, self.rows, extra)

    def test_inconsistent_or_non_finite_evidence_rejected(self):
        for edits in ({"margin": float("nan")}, {"soft_eligible": 1}, {"explicit_conflict": True},
                      {"conflict_reasons": ["arbitrary text"]}, {"missing_core": False},
                      {"features": {"merchant": "forbidden"}}):
            with self.subTest(edits=edits):
                rows = copy.deepcopy(self.rows)
                rows[-1].update(edits)
                self.assertRaises(ValueError, score.evaluate, rows, self.truth)

    def test_group_leakage_or_partial_tags_rejected(self):
        hist = [row for row in self.rows if row["cohort"] == "history"]
        original = hist[0]["supplier"]
        for row in hist:
            if row["supplier"] == original:
                row["supplier"] = self.rows[0]["supplier"]
        self.assertRaisesRegex(ValueError, "fit_history_supplier_overlap", score.evaluate, self.rows, self.truth)
        self.rows, self.truth = fixture()
        self.rows[-1]["supplier"] = "mixed-known"
        self.assertRaisesRegex(ValueError, "partial_supplier_membership", score.evaluate, self.rows, self.truth)


if __name__ == "__main__":
    unittest.main()
