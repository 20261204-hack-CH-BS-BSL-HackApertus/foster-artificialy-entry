"""Build a private ordered candidate from one explicitly accepted, completely frozen 208-row run."""
import argparse
import csv
import io
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).absolute().parents[1]))
from candidate.admission import freeze_cloud
from candidate.witness import (COLUMNS, COUNTS, DATASET, ENTRY, HERE, ROOT, SCHEMA_SHA, entry_verifier,
                               ordered_template, read, rows_csv, store)
from contract import (LEDGER, MANIFEST, NATIVE, REVISION, SNAPSHOT, canon, common, digest, parse, plan_check,
                      require, sha)


def projection(row):
    return {key: row[key] for key in ("extraction", "disposition", "flags_sha256")}


def handoff_status(changed):
    require(type(changed) is int and 0 <= changed <= 8, "invalid_control_delta_count")
    return "awaiting_independent_eight_rescore_and_publication_release" if changed else "awaiting_explicit_publication_release"


def checked_projection(raw, stamp, item, verifier, schema):
    envelope = parse(raw)
    require(raw == canon(envelope) and set(envelope) == {*stamp, "document", "lookup"} and
            all(envelope[key] == value for key, value in stamp.items()), "wrong_frozen_row_envelope")
    row = envelope["document"]
    require(set(row) == {*item, "status", "extraction", "disposition", "flags_sha256", "generation", "decision",
            "field_review"} and all(row[key] == value for key, value in item.items()) and row["status"] == "accepted"
            and row["disposition"] in {"pay", "not_pay"} and verifier.fits(row["extraction"], schema, schema["$defs"]),
            "invalid_frozen_prediction")
    decision = row["decision"]
    calls, fresh = row["generation"]["calls"], decision["generation"]["calls"]
    require(type(calls) is int and type(fresh) is int and 0 < fresh <= calls
            and decision["method"] == "fresh_native_ledger_disposition" and decision["model"] == NATIVE
            and decision["revision"] == REVISION and decision["extraction_sha256"] == digest(canon(row["extraction"]))
            and decision["disposition_sha256"] == digest(canon(row["disposition"]))
            and decision["flags_sha256"] == row["flags_sha256"] == digest(canon(envelope["lookup"])),
            "unverified_native_decision")
    return projection(row)


def submission(predictions, order):
    require(len(order) == COUNTS["test"] and len(set(order)) == len(order) and set(order) == set(predictions),
            "wrong_submission_membership")
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    for key in order:
        row = predictions[key]
        writer.writerow({"id": key, "extraction": canon(row["extraction"]).decode("utf-8"),
                         "disposition": row["disposition"]})
    raw = buf.getvalue().encode("utf-8")
    for key, row in zip(order, rows_csv(raw)):
        require(row["id"] == key and row["disposition"] == predictions[key]["disposition"] and
                canon(parse(row["extraction"])) == canon(predictions[key]["extraction"]), "csv_roundtrip_failed")
    return raw


def shard_rows(plan, release, freeze):
    shards = freeze["shards"]
    require(len(shards) == plan["shards"] and [s["shard"] for s in shards] == list(range(plan["shards"])) and
            len({s["execution"] for s in shards}) == plan["shards"], "incomplete_candidate_shards")
    expected_rows = {}
    for s in shards:
        ix = s["shard"]
        stamp = common(plan, release["plan_sha256"], ix)
        require(s["status"] == "Succeeded" and s["image"] == release["image"] and
                s["worker_sha256"] == stamp["worker_sha256"] and s["plan_sha256"] == stamp["plan_sha256"] and
                type(s["status_etag"]) is str and s["status_etag"], "incorrect_candidate_shard_identity")
        raw = read(ROOT / "frozen-candidate/status" / f"{ix}.json", ROOT, expected=s["status_sha256"])
        status = parse(raw)
        require(canon(status) == raw and status["state"] == "completed" and set(status) == {*stamp, "state", "rows"}
                and all(status[k] == v for k, v in stamp.items()), "wrong_candidate_shard_status")
        indices = list(range(ix, len(plan["documents"]), plan["shards"]))
        require([r["ordinal"] for r in status["rows"]] == indices, "incorrect_candidate_shard_order")
        for ordinal, witness in zip(indices, status["rows"]):
            item = plan["documents"][ordinal]
            require(set(witness) == {*item, "ordinal", "checkpoint_sha256"} and sha(witness["checkpoint_sha256"]) and
                    all(witness[k] == v for k, v in item.items()), "unbound_shard_checkpoint")
            expected_rows[ordinal] = dict(witness, shard=ix)
    return expected_rows


def scored_controls(release):
    proof_root = ENTRY / "combined-extraction-v1/scoring/engineering-proof/private"
    report = parse(read(proof_root / "exploratory-aggregate.json", proof_root, 2 << 20, release["engineering_sha256"]))
    packet = parse(read(proof_root / "predictions.json", proof_root, 8 << 20, report["predictions_sha256"]))
    rows = packet["documents"]
    require(packet["phase"] == "exploratory_train_only" and packet["source_sha256"] == release["runtime_source_sha256"]
            and packet["worker_image"] == release["image"].rsplit("@", 1)[1] and
            len(rows) == len({r["id"] for r in rows}) == 8 and all(r["split"] == "train" for r in rows),
            "incorrect_frozen_exploratory_controls")
    return {r["id"]: r for r in rows}


def extract(plan, release, freeze, verifier, schema):
    witnesses = shard_rows(plan, release, freeze)
    tests, controls, changed = {}, [], 0
    earlier = scored_controls(release)
    require(len(freeze["rows"]) == len(witnesses) == len(plan["documents"]) == 208
            and len({r["checkpoint_sha256"] for r in freeze["rows"]}) == 208, "partial_native_output")
    for ordinal, (row, item) in enumerate(zip(freeze["rows"], plan["documents"])):
        witness = witnesses[ordinal]
        require(set(row) == {*witness, "etag"} and type(row["etag"]) is str and row["etag"] and
                all(row[key] == value for key, value in witness.items()), "invalid_output_witness")
        name = item["id"] + ".json"
        raw = read(ROOT / "frozen-candidate" / item["split"] / name, ROOT, expected=row["checkpoint_sha256"])
        prediction = checked_projection(raw, common(plan, release["plan_sha256"], row["shard"]), item, verifier, schema)
        if item["split"] == "test":
            tests[item["id"]] = prediction
        else:
            prior = earlier[item["id"]]
            require(prior["id"] == item["id"] and prior["split"] == "train" and
                    prior["source_checkpoint_sha256"] == item["source_checkpoint_sha256"], "different_engineering_control")
            changed += canon(projection(prior)) != canon(prediction)
            controls.append([item["id"], row["checkpoint_sha256"], digest(canon(prediction))])
    require(len(tests) == 200 and len(controls) == 8, "incomplete_candidate_distribution")
    return tests, controls, changed


def package(release_sha, frozen_sha):
    from control import verify_release
    require(sha(release_sha) and sha(frozen_sha), "explicit_candidate_release_and_freeze_required")
    release = verify_release("candidate", release_sha)
    plan = parse(read(ROOT / "plan-candidate.json", ROOT, expected=release["plan_sha256"]))
    plan_check(plan, "candidate", read(ENTRY / "private-upload/manifest.json", ENTRY, expected=MANIFEST["candidate"]))
    freeze = parse(read(ROOT / "frozen-candidate.json", ROOT, expected=frozen_sha))
    freeze_cloud("candidate", frozen_sha)
    fields = ("version", "phase", "plan_sha256", "frozen_baseline_sha256", "preregistration_sha256",
              "runtime_source_sha256", "image", "worker_sha256", "protocol_sha256")
    require(freeze["release_sha256"] == release_sha and all(freeze[k] == release[k] for k in fields)
            and freeze["model"] == NATIVE and freeze["revision"] == REVISION and freeze["snapshot_manifest_sha256"] == SNAPSHOT
            and freeze["ledger_sha256"] == LEDGER and freeze["manifest_sha256"] == MANIFEST["candidate"],
            "incorrect_candidate_freeze")
    schema = parse(read(DATASET / "extraction.schema.json", DATASET, expected=SCHEMA_SHA))
    tests, controls, changed = extract(plan, release, freeze, entry_verifier(), schema)
    output = submission(tests, ordered_template())
    audit = {"version": 1, "submission_sha256": digest(output), "schema_sha256": SCHEMA_SHA,
             "expected": COUNTS, "accepted": COUNTS, "frozen_candidate_sha256": frozen_sha,
             "release_sha256": release_sha, "confirmation_sha256": release["confirmation_sha256"],
             "frozen_panel_sha256": release["frozen_panel_sha256"], "first_candidate_sha256": release["first_candidate_relay_sha256"],
             "eight_engineering_receipt_sha256": release["engineering_sha256"],
             "fresh_control_projections_sha256": digest(canon(controls)), "changed_exploratory_control_projections": changed,
             "eight_control_comparison": "fresh_official_rescore_required" if changed else "all_eight_match_scored_projections",
             "handoff_status": handoff_status(changed), "private_export": True}
    store(HERE / "submission.csv", output)
    store(HERE / "candidate-audit.json", canon(audit))
    return audit


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm-release", required=True)
    parser.add_argument("--confirm-freeze", required=True)
    args = parser.parse_args()
    audit = package(args.confirm_release, args.confirm_freeze)
    print(canon({"submission_sha256": audit["submission_sha256"], "audit_sha256": digest(canon(audit)),
                 "accepted": audit["accepted"], "changed_controls": audit["changed_exploratory_control_projections"],
                 "handoff_status": audit["handoff_status"]}).decode())


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("candidate_packaging_unavailable", type(exc).__name__, file=sys.stderr)
        raise SystemExit(2)
