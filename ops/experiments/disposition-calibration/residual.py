"""Fixed regularized correction to a frozen Apertus next-token pay/hold margin."""

from collections import Counter
from math import exp, isfinite

FEATURES = ("block_or_prior", "attribution_conflict", "corroboration", "missing_core", "numeric_or_date_conflict")
CORE = ("issuer.name", "payment.iban", "number", "issued_on", "currency", "total")
REASONS = ("blacklist_match", "paid_before_invoice_issue", "creditor_account_mismatch", "multiple_vendor_matches",
           "printed_supplier_mismatch", "conflicting_printed_supplier", "conflicting_printed_creditor_account")
RIDGE = 0.01
BUDGET = 12.0
STEPS = 768
STEP_SIZE = 0.55


def require(test, message):
    if not test:
        raise ValueError(message)


def project(case_id, cohort, supplier, margin, payload, strict_eligible, soft_eligible):
    """The carrier verifies and parses the exact typed source prompt for each receipt."""
    require(cohort in {"fit", "history", "pdf"} and type(case_id) is str and bool(case_id)
            and (type(supplier) is str and bool(supplier) or supplier is None and cohort == "pdf"),
            "wrong_development_identity")
    require(type(margin) in (int, float) and isfinite(margin)
            and type(strict_eligible) is type(soft_eligible) is bool, "invalid_native_measurement")
    registry = payload["as_of_issue_registry"]
    printed = payload["printed_status"]
    amounts = payload["amounts_dates_currency"]
    flags = (registry["blacklist_match"] is True, registry["paid_before_invoice_issue"] is True,
             registry["printed_iban_matches_vendor"] is False, registry["vendor_match_count"] > 1,
             registry["printed_name_matches_vendor"] is False, printed["issuer.name"] == "conflicting",
             printed["payment.iban"] == "conflicting")
    reasons = [name for name, state in zip(REASONS, flags, strict=True) if state]
    observed = (registry["vendor_match_count"] == 1,
                registry["printed_iban_matches_vendor"] is True and payload["creditor_iban_checksum_valid"],
                registry["printed_name_matches_vendor"] is True or registry["printed_uid_matches_vendor"] is True)
    missing = sum(printed[field] in {"unknown", "explicitly_absent", "ocr_missed"} for field in CORE) / len(CORE)
    subtotal, total = amounts["subtotal"], amounts["total"]
    issued, due = amounts["issued_on"], amounts["due_on"]
    numeric_conflict = (total is not None and total <= 0 or subtotal is not None and subtotal < 0
                        or subtotal is not None and total is not None and subtotal > total
                        or issued is not None and due is not None and due < issued)
    features = dict(zip(FEATURES, (any(flags[:2]), any(flags[2:]) or registry["printed_uid_matches_vendor"] is False,
                                   sum(observed) / len(observed), missing, numeric_conflict), strict=True))
    return {"case_id": case_id, "cohort": cohort, "supplier": supplier, "margin": margin, "features": features,
            "missing_core": missing > 0, "explicit_conflict": bool(reasons), "conflict_reasons": reasons,
            "strict_eligible": strict_eligible, "soft_eligible": soft_eligible}


def vector(row):
    values = row["features"]
    require(set(values) == set(FEATURES) and all(type(v) in (bool, float, int) and isfinite(v)
            and 0 <= v <= 1 for v in values.values()), "invalid_feature_vector")
    return (1.0, *(float(values[name]) for name in FEATURES))


def dot(weights, inputs):
    return sum(w * x for w, x in zip(weights, inputs, strict=True))


def project_l1(weights):
    """Euclidean projection to the fixed simplex of absolute magnitudes."""
    magnitudes = sorted(map(abs, weights), reverse=True)
    if sum(magnitudes) <= BUDGET:
        return weights
    total = 0.0
    threshold = 0.0
    for count, current in enumerate(magnitudes, 1):
        total += current
        candidate = (total - BUDGET) / count
        if current > candidate:
            threshold = candidate
    return [max(0.0, abs(w) - threshold) * (1 if w >= 0 else -1) for w in weights]


def fit_model(rows, labels):
    require(len(rows) > 1 and len({r["case_id"] for r in rows}) == len(rows)
            and labels.keys() == {r["case_id"] for r in rows}
            and all(type(v) is int and v in (0, 1) for v in labels.values()), "invalid_fit_group")
    support = Counter(labels.values())
    require(set(support) == {0, 1}, "training_fold_lacks_a_class")
    training = [(vector(r), r["margin"], labels[r["case_id"]], .5 / support[labels[r["case_id"]]]) for r in rows]
    weights = [0.0] * (1 + len(FEATURES))
    for _ in range(STEPS):
        gradient = [RIDGE * w for w in weights]
        for features, margin, truth, importance in training:
            log_odds = margin + dot(weights, features)
            e = exp(-abs(log_odds))
            prob = (1.0 if log_odds >= 0 else e) / (1.0 + e)
            error = importance * (prob - truth)
            for i, value in enumerate(features):
                gradient[i] += error * value
        weights = project_l1([w - STEP_SIZE * g for w, g in zip(weights, gradient, strict=True)])
    return weights


def forecast(rows, fit_labels):
    groups = {name: [r for r in rows if r["cohort"] == name] for name in ("fit", "history", "pdf")}
    fit, history, pdf = groups.values()
    fit_suppliers = {r["supplier"] for r in fit}
    history_suppliers = {r["supplier"] for r in history}
    identifiers = [{r["case_id"] for r in g} for g in (fit, history, pdf)]
    require(len(rows) == 104 and tuple(map(len, (fit, history, pdf))) == (64, 32, 8)
            and tuple(map(len, identifiers)) == (64, 32, 8) and len(fit_suppliers) == 48
            and len(history_suppliers) == 14 and not fit_suppliers & history_suppliers
            and not identifiers[0] & (identifiers[1] | identifiers[2]) and len(identifiers[1] & identifiers[2]) == 4
            and fit_labels.keys() == identifiers[0] and Counter(fit_labels.values()) == {0: 32, 1: 32},
            "registered_scope_changed")
    residuals = {}
    full = fit_model(fit, fit_labels)
    for supplier in sorted(fit_suppliers):
        train = [r for r in fit if r["supplier"] != supplier]
        train_labels = {r["case_id"]: fit_labels[r["case_id"]] for r in train}
        weights = fit_model(train, train_labels)
        for row in fit:
            if row["supplier"] == supplier:
                residuals[row["case_id"]] = dot(weights, vector(row))
    result = []
    for row in rows:
        offset = residuals[row["case_id"]] if row["cohort"] == "fit" else dot(full, vector(row))
        result.append({**row, "calibrated_margin": row["margin"] + offset})
    info = {"features": ["intercept", *FEATURES], "full_weights": full, "ridge": RIDGE,
            "max_absolute_offset": BUDGET, "optimization_steps": STEPS, "fit_supplier_folds": 48,
            "native_margin_coefficient": 1.0, "decision_cutoff": 0.0}
    return {"fit": info, "rows": result}
