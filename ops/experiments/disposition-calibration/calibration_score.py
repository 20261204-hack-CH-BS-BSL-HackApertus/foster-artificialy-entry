"""Aggregate development scores for a frozen, fitted Apertus logit correction."""

from collections import Counter
from math import isfinite
from statistics import mean


SUPPORT = {"fit": (64, 48), "history": (32, 14), "pdf": (8, 8)}
PDF_EXTRACTION = 0.6625
METHODS = ("calibrated", "raw_native", "scalar_plus4", "relaxed_plus4",
           "historical_disabled_strict", "all_hold")
PRIOR_STRICT_SCORE = "94ab41b7d8473e700d14d1733b7ede7aa1bd65070c845acfd18d4d347684d1a9"
HARD_REASONS = ("blacklist_match", "paid_before_invoice_issue", "creditor_account_mismatch",
                "multiple_vendor_matches", "printed_supplier_mismatch", "conflicting_printed_supplier",
                "conflicting_printed_creditor_account")
PAYMENT_CONFLICTS = HARD_REASONS[:3]
FEATURES = ("block_or_prior", "attribution_conflict", "corroboration", "missing_core",
            "numeric_or_date_conflict")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def decisions(row):
    """The previous strict rule disabled every training fold and the full fit."""
    return {
        "calibrated": row["calibrated_margin"] > 0,
        "raw_native": row["margin"] > 0,
        "scalar_plus4": row["margin"] > 4,
        "relaxed_plus4": row["soft_eligible"] and row["margin"] > 4,
        "historical_disabled_strict": False,
        "all_hold": False,
    }


def binary_counts(rows, method):
    counts = Counter((row["truth"], row["votes"][method]) for row in rows)
    tp, fn = counts[1, True], counts[1, False]
    fp, tn = counts[0, True], counts[0, False]
    require(tp + fn and fp + tn, "both_true_classes_required")
    pay_recall, hold_recall = tp / (tp + fn), tn / (fp + tn)
    return {"true_approvals": tp, "false_holds": fn, "false_approvals": fp, "true_holds": tn,
            "pay_recall": pay_recall, "hold_recall": hold_recall,
            "false_hold_rate": fn / (tp + fn), "false_approval_rate": fp / (fp + tn),
            "balanced_accuracy": (pay_recall + hold_recall) / 2}


def group_support(rows):
    return len({row["group"] for row in rows})


def metrics(rows, method, cohort):
    result = binary_counts(rows, method)
    macro_recalls = []
    for truth, label in ((1, "payable"), (0, "required_hold")):
        members = [row for row in rows if row["truth"] == truth]
        groups = {row["group"] for row in members}
        recalls = [mean(row["votes"][method] == truth for row in members if row["group"] == group)
                   for group in groups]
        macro_recalls.append(mean(recalls))
        result[label + "_suppliers"] = len(groups)
    result["supplier_weighted_balanced_accuracy"] = mean(macro_recalls)
    for name, truth, vote in (("false_approval", 0, True), ("false_hold", 1, False)):
        result[name + "_suppliers"] = group_support(row for row in rows
                                                  if row["truth"] == truth and row["votes"][method] == vote)
    if cohort == "pdf":
        result["weighted_extraction"] = PDF_EXTRACTION
        result["product"] = result["balanced_accuracy"] * PDF_EXTRACTION
    return result


def comparison(rows, reference, cohort):
    gains = [r for r in rows if r["votes"]["calibrated"] == r["truth"] != r["votes"][reference]]
    losses = [r for r in rows if r["votes"][reference] == r["truth"] != r["votes"]["calibrated"]]
    candidate = binary_counts(rows, "calibrated")["balanced_accuracy"]
    baseline = binary_counts(rows, reference)["balanced_accuracy"]
    deltas = []
    groups = {row["group"] for row in rows}
    for group in groups:
        retained = [row for row in rows if row["group"] != group]
        if len({r["truth"] for r in retained}) == 2:
            deltas.append(binary_counts(retained, "calibrated")["balanced_accuracy"]
                          - binary_counts(retained, reference)["balanced_accuracy"])
    result = {
        "balanced_accuracy_delta": candidate - baseline,
        "corrected_false_holds": sum(r["truth"] for r in gains),
        "corrected_false_approvals": sum(1 - r["truth"] for r in gains),
        "new_false_holds": sum(r["truth"] for r in losses),
        "new_false_approvals": sum(1 - r["truth"] for r in losses),
        "new_false_approval_suppliers": group_support(r for r in losses if r["truth"] == 0),
        "improved_suppliers": group_support(gains), "regressed_suppliers": group_support(losses),
        "unchanged_forecasts": len(rows) - len(gains) - len(losses),
        "leave_one_supplier_out": {"valid": len(deltas), "missing_class": len(groups) - len(deltas),
                                   "minimum": min(deltas) if deltas else None,
                                   "maximum": max(deltas) if deltas else None},
    }
    if cohort == "pdf":
        result["product_delta"] = PDF_EXTRACTION * (candidate - baseline)
    return result


def flag_audit(rows, field):
    """Count overlaps as separate flags; the headline conflict count is a union."""
    members = [r for r in rows if r[field]]
    methods = {}
    for method in METHODS:
        approved = [r for r in members if r["votes"][method]]
        wrong = [r for r in approved if r["truth"] == 0]
        methods[method] = {"approved": len(approved), "false_approvals": len(wrong),
                           "false_approval_suppliers": group_support(wrong)}
    return {"rows": len(members), "payable": sum(r["truth"] for r in members),
            "required_hold": sum(1 - r["truth"] for r in members), "methods": methods}


def summarize(rows, cohort):
    eligible = {field: sum(r[field] for r in rows) for field in ("soft_eligible", "strict_eligible")}
    flags = {field: flag_audit(rows, field) for field in ("explicit_conflict", "missing_core")}
    for reason in HARD_REASONS:
        subset = [r for r in rows if reason in r["conflict_reasons"]]
        flags[reason] = flag_audit(subset, "explicit_conflict")
    payment_conflicts = [r for r in rows if set(PAYMENT_CONFLICTS).intersection(r["conflict_reasons"])]
    flags["blocked_paid_prior_or_confirmed_iban_mismatch"] = flag_audit(payment_conflicts, "explicit_conflict")
    flags["blocked_paid_prior_or_confirmed_iban_mismatch"]["new_approvals_versus_raw"] = sum(
        r["votes"]["calibrated"] and not r["votes"]["raw_native"] for r in payment_conflicts)
    residuals = [row["calibrated_margin"] - row["margin"] for row in rows]
    return {
        "rows": len(rows), "suppliers": group_support(rows),
        "group_basis": ("distinct_supplier_per_rendered_control_attested; row_removal_sensitivity"
                        if rows[0]["supplier"] is None else "source_supplier_membership"),
        "eligibility_coverage": eligible, "flag_audit": flags,
        "features": {name: {"positive_rows": sum(r["features"][name] > 0 for r in rows),
                            "mean": mean(r["features"][name] for r in rows)}
                     for name in FEATURES},
        "model_offset": {"minimum": min(residuals), "mean": mean(residuals),
                         "maximum": max(residuals)},
        "methods": {name: metrics(rows, name, cohort) for name in METHODS},
        "calibrated_versus": {name: comparison(rows, name, cohort) for name in METHODS[1:]},
    }


def evaluate(forecasts, labels):
    """Join already-sealed per-view forecasts to truth inside the restricted scorer."""
    groups = {name: [] for name in SUPPORT}
    seen = set()
    require(isinstance(labels, dict) and isinstance(forecasts, list), "invalid_packet_types")
    for row in forecasts:
        require(isinstance(row, dict) and row.get("cohort") in groups
                and isinstance(row.get("case_id"), str) and row["case_id"], "invalid_case_identity")
        cohort, case_id = row["cohort"], row["case_id"]
        key = (cohort, case_id)
        require(key not in seen and key in labels and type(labels[key]) is int and labels[key] in (0, 1),
                "duplicate_view_missing_or_invalid_truth")
        seen.add(key)
        require(all(type(row.get(k)) is bool for k in ("soft_eligible", "strict_eligible", "explicit_conflict")),
                "invalid_eligibility_or_conflict_flags")
        require(all(type(row.get(k)) in (int, float) and isfinite(row[k]) for k in
                    ("margin", "calibrated_margin")), "nonfinite_native_or_calibrated_margin")
        issuer = row.get("supplier")
        require((type(issuer) is str and issuer) or (cohort == "pdf" and issuer is None),
                "invalid_supplier")
        features = row.get("features")
        require(type(features) is dict and features.keys() == set(FEATURES)
                and all(type(v) in (bool, int, float) and isfinite(v) and 0 <= v <= 1
                        for v in features.values()), "invalid_calibration_features")
        require(type(row.get("missing_core")) is bool and row["missing_core"] == (features["missing_core"] > 0),
                "invalid_missing_evidence_flag")
        reasons = row.get("conflict_reasons")
        require(isinstance(reasons, (list, tuple)) and all(type(x) is str for x in reasons)
                and len(set(reasons)) == len(reasons)
                and set(reasons) <= set(HARD_REASONS) and bool(reasons) == row["explicit_conflict"],
                "invalid_conflict_reason_flags")
        groups[cohort].append({**row, "supplier": issuer, "group": issuer if issuer is not None else case_id,
                               "votes": decisions(row), "truth": labels[key]})
    require(seen == labels.keys(), "unexpected_extra_truth")
    for name, rows in groups.items():
        count, suppliers = SUPPORT[name]
        require(len(rows) == count and group_support(rows) == suppliers
                and sum(r["truth"] for r in rows) == count // 2, "wrong_registered_cohort_support")
        require(all((r["supplier"] is None) == (rows[0]["supplier"] is None) for r in rows),
                "partial_supplier_membership")
    ids = {name: {r["case_id"] for r in rows} for name, rows in groups.items()}
    overlap = ids["history"] & ids["pdf"]
    require(not (ids["fit"] & (ids["history"] | ids["pdf"])) and len(overlap) == 4
            and all(labels["history", k] == labels["pdf", k] for k in overlap),
            "wrong_exposure_view_overlap_or_disagreement")
    fit_suppliers = {r["supplier"] for r in groups["fit"]}
    require(not any(r["supplier"] in fit_suppliers for r in groups["history"]), "fit_history_supplier_overlap")
    results = {name: summarize(rows, name) for name, rows in groups.items()}
    fit, history, pdf = (results[name]["methods"] for name in SUPPORT)
    checks = {
        "fit_supplier_loso_above_hold": fit["calibrated"]["balanced_accuracy"] > 0.5,
        "history_above_hold": history["calibrated"]["balanced_accuracy"] > 0.5,
        "history_at_least_raw": history["calibrated"]["balanced_accuracy"] >= history["raw_native"]["balanced_accuracy"],
        "pdf_above_hold": pdf["calibrated"]["balanced_accuracy"] > 0.5,
        "pdf_true_approvals_exceed_false_approvals": pdf["calibrated"]["true_approvals"] > pdf["calibrated"]["false_approvals"],
    }
    for name in ("history", "pdf"):
        hard = results[name]["flag_audit"]["blocked_paid_prior_or_confirmed_iban_mismatch"]
        checks[name + "_zero_payments_with_core_conflicts"] = hard["methods"]["calibrated"]["approved"] == 0
    return {"format": "foster-calibrated-native-development-v1",
            "historical_strict_score_sha256": PRIOR_STRICT_SCORE,
            "historical_strict_calibration": "disabled_all_48_folds_and_full_fit",
            "historical_pdf_same_invoice_different_view": len(overlap),
            "fit_summary": "supplier_held_out_forecasts", "history_pdf_summary": "full_64_fit",
            "cohorts": results, "development_checks": checks,
            "warrants_independent_testing": all(checks.values())}
