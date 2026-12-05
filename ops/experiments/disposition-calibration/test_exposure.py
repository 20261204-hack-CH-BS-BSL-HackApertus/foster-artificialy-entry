import unittest

import exposure
from test_calibration_score import fixture


class ExposureTests(unittest.TestCase):
    def setUp(self):
        self.rows, self.labels = fixture()
        pdf = [r for r in self.rows if r["cohort"] == "pdf"]
        self.segments = dict(zip((r["case_id"] for r in pdf),
                                 ["prior_eval_invoice"] * 4 + ["fit_issuer"] * 2 + ["unseen_issuer"] * 2,
                                 strict=True))

    def test_two_descriptive_subsets_use_own_labels_and_exclude_pdf_product(self):
        result = exposure.exposure_sensitivity(self.rows, self.labels, self.segments)
        six, two = result["subsets"].values()
        for size, group in ((6, six), (2, two)):
            self.assertEqual(group["rows"], size)
            self.assertEqual(group["payable"], size // 2)
            self.assertEqual(group["methods"]["calibrated"]["balanced_accuracy"], 1.0)
            self.assertEqual(group["methods"]["all_hold"]["balanced_accuracy"], .5)
            self.assertNotIn("product", group["methods"]["calibrated"])
            self.assertNotIn("weighted_extraction", group["methods"]["calibrated"])

    def test_unsupported_unseen_group_reports_counts_only(self):
        self.segments["pdf-4"], self.segments["pdf-7"] = self.segments["pdf-7"], self.segments["pdf-4"]
        groups = exposure.exposure_sensitivity(self.rows, self.labels, self.segments)["subsets"]
        self.assertEqual(groups["suppliers_absent_from_fit_and_history"],
                         {"rows": 2, "payable": 0, "required_hold": 2, "evaluation": "class_support_only"})

    def test_membership_and_four_exact_views_are_required(self):
        wrong = dict(self.segments)
        wrong["outside"] = wrong.pop("history-0")
        self.assertRaisesRegex(ValueError, "exposure_membership", exposure.exposure_sensitivity,
                               self.rows, self.labels, wrong)
        wrong = dict(self.segments)
        wrong["history-0"], wrong["pdf-4"] = wrong["pdf-4"], wrong["history-0"]
        self.assertRaisesRegex(ValueError, "exposure_binding", exposure.exposure_sensitivity,
                               self.rows, self.labels, wrong)

    def test_unrecognized_or_incomplete_exposure_is_rejected(self):
        for new in ("other_supplier", "unseen_issuer"):
            with self.subTest(new=new):
                wrong = {**self.segments, "pdf-4": new}
                self.assertRaisesRegex(ValueError, "exposure_support", exposure.exposure_sensitivity,
                                       self.rows, self.labels, wrong)


if __name__ == "__main__":
    unittest.main()
