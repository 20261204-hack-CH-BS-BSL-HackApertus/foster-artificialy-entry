"""Prepare a private tournament CSV and compare it with the originally submitted R8 predictions."""
import argparse
from copy import deepcopy
import importlib
import os
from pathlib import Path
import sys

FOCUSED = Path(__file__).absolute().parent
if str(FOCUSED) not in sys.path:
    sys.path.insert(0, str(FOCUSED))

from tournament_contract import (FIELDS, MANIFEST, PHASE, canon, digest, parse, plan_check,
                                release_check, require, sha, verify_authorization)

TARGETS = FIELDS
OLD_SOURCES = {
    "contract": ("contract.py", "f6b22a9e6e33fc5eb75cf52eec1a0304818d3d286aff9727eabe6d3ce148eda3"),
    "candidate.witness": ("candidate/witness.py", "8d678cd7b1928d39a1f8100e5ae88f0f6491354952cf2423765eeec286b5c907"),
    "candidate.admission": ("candidate/admission.py", "f602864edc96d4faa8ee7ac702843b1faad4b68fcc7e6a2c03c4dece13a101a1"),
    "candidate.package_candidate": ("candidate/package_candidate.py", "25b2a51b5fc846d8eaa33b3eb837ceddcaedeb11aa95d26aef8a075722e5a75c"),
}


def previous(entry, read):
    base = entry / "combined-rollout"
    previous_path = list(sys.path)
    try:
        for name, (rel, pin) in OLD_SOURCES.items():
            read(base / rel, base, expected=pin)
            if name in sys.modules:
                require(Path(sys.modules[name].__file__).resolve() == base / rel, "incorrect_shared_module")
        sys.path.insert(0, str(base))
        loaded = {}
        for name, (rel, _) in OLD_SOURCES.items():
            module = importlib.import_module(name)
            require(Path(module.__file__).resolve() == base / rel, "unexpected_shared_source_location")
            loaded[name] = module
        return loaded["candidate.witness"], loaded["candidate.package_candidate"]
    finally:
        sys.path[:] = previous_path


def field(extraction, path):
    node, name = path.split(".")
    return extraction[node][name]


def counts():
    return {"documents": 0, "changed_submission_predictions": 0, "changed_extractions": 0,
            "changed_dispositions": 0, "pay_to_not_pay": 0, "not_pay_to_pay": 0,
            "changed_target_values": dict.fromkeys(TARGETS, 0), "changed_ledger_lookups": 0,
            "changed_by_ledger_check": {}}


def compare(before, result, lookup, totals):
    original, updated = before["extraction"], result["extraction"]
    require(before["disposition"] in {"pay", "not_pay"} and result["disposition"] in {"pay", "not_pay"}
            and type(lookup) is dict and type(before["lookup"]) is dict and
            set(before["lookup"]) == set(lookup), "incompatible_reference_prediction")
    allowed = deepcopy(original)
    for target in TARGETS:
        a, b = field(original, target), field(updated, target)
        require(a == b or (a is None and b is not None), "nonadditive_target_change")
        node, name = target.split(".")
        allowed[node][name] = b
        totals["changed_target_values"][target] += a != b
    require(canon(allowed) == canon(updated), "unregistered_printed_field_change")
    extraction_changed = original != updated
    decision_changed = before["disposition"] != result["disposition"]
    totals["documents"] += 1
    totals["changed_extractions"] += extraction_changed
    totals["changed_dispositions"] += decision_changed
    totals["changed_submission_predictions"] += extraction_changed or decision_changed
    if decision_changed:
        totals[before["disposition"] + "_to_" + result["disposition"]] += 1
    totals["changed_ledger_lookups"] += canon(before["lookup"]) != canon(lookup)
    for key in sorted(lookup):
        flags = totals["changed_by_ledger_check"]
        flags[key] = flags.get(key, 0) + (canon(before["lookup"][key]) != canon(lookup[key]))


def handoff_status(test_differences, control_differences):
    require(type(test_differences) is int and 0 <= test_differences <= 200 and
            type(control_differences) is int and 0 <= control_differences <= 8,
            "wrong_prediction_difference_count")
    if test_differences == 0:
        return "withhold_duplicate_reference_predictions"
    if control_differences > 0:
        return "awaiting_fresh_official_eight_score_and_tournament_owner_review"
    return "awaiting_tournament_owner_review"


def export(plan, frozen, earlier, schema, order, verifier, pack, load_pair, row_stamp):
    """Build and verify an ordered CSV, and compare all 208 fresh rows with their sealed references."""
    items = plan["documents"]
    require(len(items) == len(frozen["rows"]) == 208 and len({i["id"] for i in items}) == 208
            and set(order) == {i["id"] for i in items if i["split"] == "test"}
            and set(earlier) == {i["id"] for i in items if i["split"] == "train"} and len(earlier) == 8,
            "incorrect_candidate_membership")
    changes = {"train": counts(), "test": counts()}
    drift = {"any": 0, "extraction": 0, "disposition": 0, "ledger_flags": 0}
    native_calls = {"train": 0, "test": 0}
    recovered = {"train": 0, "test": 0}
    order_proof, controls, predictions = [], [], {}
    for ordinal, (item, witness) in enumerate(zip(items, frozen["rows"])):
        require(witness["ordinal"] == ordinal and witness["shard"] == ordinal % plan["shards"]
                and all(witness[k] == v for k, v in item.items()) and sha(witness["checkpoint_sha256"])
                and type(witness["etag"]) is str and witness["etag"], "unbound_frozen_row")
        split, key = item["split"], item["id"]
        before_raw, after_raw = load_pair(item, witness)
        require(digest(before_raw) == item["source_checkpoint_sha256"] and digest(after_raw) == witness["checkpoint_sha256"],
                "incorrect_checkpoint_custody")
        before, envelope = parse(before_raw), parse(after_raw)
        require(before["id"] == key and before["split"] == split and before["status"] == "accepted" and
                before["pdf_sha256"] == item["pdf_sha256"], "unbound_original_checkpoint")
        stamp = row_stamp(plan, frozen, witness)
        attempt = stamp["attempt"]
        require(type(attempt) is int and attempt in (0, 1), "unrecognized_frozen_attempt")
        recovered[split] += attempt
        prediction = pack.checked_projection(after_raw, stamp, item, verifier, schema)
        compare(before, prediction, envelope["lookup"], changes[split])
        native_calls[split] += envelope["document"]["decision"]["generation"]["calls"]
        order_proof.append([ordinal, split, key, item["source_checkpoint_sha256"], witness["checkpoint_sha256"],
                            witness["etag"], attempt, stamp.get("recovery_sha256"), stamp.get("recovery_authorization_sha256")])
        if split == "test":
            predictions[key] = prediction
        else:
            old = earlier[key]
            require(all(old[k] == v for k, v in item.items()) and old["status"] == "accepted",
                    "incorrect_development_reference")
            differences = {name: canon(old[k]) != canon(prediction[k]) for name, k in
                           (("extraction", "extraction"), ("disposition", "disposition"), ("ledger_flags", "flags_sha256"))}
            drift["any"] += any(differences.values())
            for name, changed in differences.items():
                drift[name] += changed
            controls.append([key, witness["checkpoint_sha256"], digest(canon(prediction))])
    require(changes["test"]["documents"] == 200 and changes["train"]["documents"] == 8, "incomplete_candidate")
    raw = pack.submission(predictions, order)
    return raw, {"coverage": {"test": 200, "train": 8}, "fresh_native_decision_calls": native_calls,
                 "recovered_checkpoints": recovered,
                 "comparison_to_original_r8": changes, "fresh_vs_scored_development_controls": drift,
                 "fresh_control_projections_sha256": digest(canon(controls)),
                 "ordered_original_and_fresh_checkpoints_sha256": digest(canon(order_proof)),
                 "handoff_status": handoff_status(changes["test"]["changed_submission_predictions"], drift["any"])}


def historical_evidence(entry, release, read):
    proof = entry / "combined-extraction-v1/scoring/engineering-proof/private"
    early = parse(read(proof / "exploratory-aggregate.json", proof, 2 << 20, release["engineering_sha256"]))
    confirmation = entry / "quality-audit/paired/prospective-engineering-proof/confirmation.json"
    formal = parse(read(confirmation, entry, 2 << 20, release["confirmation_sha256"]))
    require(early["metrics"]["panel"] == "exploratory" and formal["metrics"]["panel"] == "confirmation"
            and formal["engineering_decision"] == formal["metrics"]["confirmation_gate"]["outcome"] == "inconclusive"
            and formal["frozen_panel_sha256"] == release["frozen_panel_sha256"], "wrong_historical_evidence")
    result = {}
    for scope, report, fingerprint, document_count in (
            ("exploratory_eight", early, "engineering_sha256", 8),
            ("prospective_twenty_four", formal, "confirmation_sha256", 24)):
        metrics = report["metrics"]
        require(sum(metrics["class_counts"].values()) == document_count and
                all(m["coverage"] == {"selected": document_count, "complete": document_count, "missing": 0}
                    for m in metrics["methods"].values()), "incomplete_historical_scores")
        result[scope] = {"source_sha256": release[fingerprint], "class_counts": metrics["class_counts"],
                         "methods": {name: {k: metrics["methods"][name][k] for k in
                             ("weighted_extraction", "balanced_accuracy", "product")} for name in ("baseline", "challenger")},
                         "delta": metrics["delta"]}
    return result


def package(release_sha, auth_sha, freeze_sha):
    from control import ENTRY, ROOT, install, read
    from freeze import row_stamp, verify_frozen
    require(FOCUSED == ROOT and all(sha(v) for v in (release_sha, auth_sha, freeze_sha)),
            "explicit_focused_release_authorization_and_freeze_required")
    frozen = verify_frozen(release_sha, auth_sha, freeze_sha)
    require(type(frozen) is dict and frozen["phase"] == PHASE and frozen["release_sha256"] == release_sha
            and frozen["authorization_sha256"] == auth_sha and frozen["formal_confirmation_status"] == "inconclusive"
            and digest(canon(frozen)) == freeze_sha, "unverified_focused_frozen_export")
    release = parse(read(ROOT / "release.json", ROOT, expected=release_sha))
    auth = parse(read(ROOT / "authorization.json", ROOT, expected=auth_sha))
    plan_raw = read(ROOT / "plan.json", ROOT, expected=release["plan_sha256"])
    plan = parse(plan_raw)
    release_check(release, plan, digest(plan_raw))
    verify_authorization(auth, release_sha, release["qualification_sha256"])
    plan_check(plan, PHASE, read(ENTRY / "private-upload/manifest.json", ENTRY, expected=MANIFEST[PHASE]))
    require(frozen["plan_sha256"] == release["plan_sha256"] and frozen["qualification_sha256"] == release["qualification_sha256"],
            "wrong_tournament_qualification")
    witness, pack = previous(ENTRY, read)
    relay = parse(read(ENTRY / "primary-relay.json", ENTRY, expected=release["primary_relay_receipt_sha256"]))
    originals, origin = witness.original(relay["csv_sha256"], relay["audit_sha256"], relay["official_eight_sha256"])
    require(originals == plan["documents"] and relay["csv_sha256"] == release["first_candidate_relay_sha256"]
            and all(release[k] == relay[k] == origin[k] for k in ("checkpoint_set_sha256", "etag_manifest_sha256")),
            "wrong_original_r8_handoff")
    earlier = pack.scored_controls(release)
    schema = parse(read(witness.DATASET / "extraction.schema.json", witness.DATASET, expected=witness.SCHEMA_SHA))
    def load_pair(item, row):
        name = item["id"] + ".json"
        return (read(ENTRY / "collection/rows" / item["split"] / name, ENTRY, expected=item["source_checkpoint_sha256"]),
                read(ROOT / "frozen" / item["split"] / name, ROOT, expected=row["checkpoint_sha256"]))
    raw, comparison = export(plan, frozen, earlier, schema, witness.ordered_template(), witness.entry_verifier(),
                             pack, load_pair, row_stamp)
    csv_sha = digest(raw)
    audit = {"version": 1, "phase": PHASE, "purpose": "tournament_exploratory",
             "formal_confirmation_status": "inconclusive", "submission_sha256": csv_sha,
             "reference_r8_csv_sha256": relay["csv_sha256"], "byte_identical_to_reference": csv_sha == relay["csv_sha256"],
             "reference_audit_sha256": relay["audit_sha256"], "reference_control_score_sha256": relay["official_eight_sha256"],
             "original_checkpoint_set_sha256": origin["checkpoint_set_sha256"], "original_etag_manifest_sha256": origin["etag_manifest_sha256"],
             "release_sha256": release_sha, "authorization_sha256": auth_sha, "freeze_sha256": freeze_sha,
             "qualification_sha256": release["qualification_sha256"], "schema_sha256": witness.SCHEMA_SHA,
             "organizer_template_sha256": witness.TEMPLATE_SHA, "fresh_200_test_score": None,
             "earlier_official_measurements": historical_evidence(ENTRY, release, read), **comparison}
    require(not audit["byte_identical_to_reference"] or
            comparison["handoff_status"] == "withhold_duplicate_reference_predictions", "inconsistent_duplicate_status")
    install(ROOT / "submission.csv", raw)
    install(ROOT / "candidate-audit.json", canon(audit))
    return {"purpose": audit["purpose"], "formal_confirmation_status": audit["formal_confirmation_status"],
            "coverage": audit["coverage"], "submission_sha256": csv_sha, "audit_sha256": digest(canon(audit)),
            "fresh_control_projections_sha256": audit["fresh_control_projections_sha256"],
            "changed_test_predictions": audit["comparison_to_original_r8"]["test"]["changed_submission_predictions"],
            "changed_controls": audit["fresh_vs_scored_development_controls"]["any"], "handoff_status": audit["handoff_status"]}


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("release", "authorization", "freeze"):
        parser.add_argument("--confirm-" + option, required=True)
    args = parser.parse_args()
    print(canon(package(args.confirm_release, args.confirm_authorization, args.confirm_freeze)).decode())


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("focused_candidate_packaging_unavailable", type(exc).__name__, file=sys.stderr)
        raise SystemExit(2)
