"""Descriptive PDF disposition sensitivity using the original private exposure plan."""
from collections import Counter

import calibration_score as scoring


PLAN_SHA256 = "9288ecdb60d371ff86691de6734625247712dc7e29adca2df37d533fab74d2f0"
SEGMENTS = {"prior_eval_invoice": 4, "fit_issuer": 2, "unseen_issuer": 2}


def describe(rows):
    payable = sum(r["truth"] for r in rows)
    result = {"rows": len(rows), "payable": payable, "required_hold": len(rows) - payable}
    if payable == 0 or payable == len(rows):
        result["evaluation"] = "class_support_only"
        return result
    result["evaluation"] = "decision_only"
    result["methods"] = {name: scoring.binary_counts(rows, name) for name in scoring.METHODS}
    return result


def exposure_sensitivity(forecasts, labels, segments):
    """Caller binds the plan and its PDF/checkpoint identities before passing its exposure enums."""
    scoring.evaluate(forecasts, labels)
    scoring.require(type(segments) is dict and all(type(v) is str for v in segments.values())
                    and Counter(segments.values()) == SEGMENTS, "incorrect_pdf_exposure_support")
    pdf = {r["case_id"]: r for r in forecasts if r["cohort"] == "pdf"}
    history = {r["case_id"] for r in forecasts if r["cohort"] == "history"}
    scoring.require(segments.keys() == pdf.keys(), "incorrect_pdf_exposure_membership")
    historical_views = {key for key, name in segments.items() if name == "prior_eval_invoice"}
    scoring.require(historical_views == history.intersection(pdf), "incorrect_historical_exposure_binding")
    subsets = {"suppliers_absent_from_fit": [], "suppliers_absent_from_fit_and_history": []}
    for key, row in pdf.items():
        segment = segments[key]
        if segment == "fit_issuer":
            continue
        selected = {"truth": labels["pdf", key], "votes": scoring.decisions(row)}
        subsets["suppliers_absent_from_fit"].append(selected)
        if segment == "unseen_issuer":
            subsets["suppliers_absent_from_fit_and_history"].append(selected)
    return {"format": "foster-residual-development-pdf-exposure-v1", "source_plan_sha256": PLAN_SHA256,
            "source_segments": dict(SEGMENTS),
            "subsets": {name: describe(rows) for name, rows in subsets.items()}}
