"""Rebuild the physical focused submission from an independently authenticated private audit."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

REPRODUCTION = Path(__file__).resolve().parents[2]
FOCUS_SHA = "9e7b5089a9ad1a0245b57dab34a590101eff31fc61562f54b30781c9e0d1464f"
if hashlib.sha256((REPRODUCTION / "replay_focused.py").read_bytes()).hexdigest() != FOCUS_SHA:
    raise ValueError("The focused replay source digest differs.")
sys.path.insert(0, str(REPRODUCTION))
import replay_focused as focus

audit = focus.audit
RELEASE_SHA = "2d390d728ba099d4ba40208bb42d448f7ca63535ae76562f5ad954ebb2ebccbc"
PLAN_SHA = "367a3f92600a29815baf8dcad6d01a9b68908b830a0a3dd3fb721e0f0ab09a08"
WORKER = "caf89e28349a14bc5aea3b47528a880c3369b3b884f66c084e2a9e946e642dce"
PHASE = "focused_candidate"


def fingerprint(value):
    return audit.sha(focus.canonical(value))


def matches(record, expected):
    return isinstance(record, dict) and all(k in record and
        focus.canonical(record[k]) == focus.canonical(v) for k, v in expected.items())


def file_bytes(root, path, maximum, expected=None):
    path = audit.scoped(root, path)
    audit.check(path.is_file() and 0 < path.stat().st_size <= maximum, "invalid archive file")
    with path.open("rb") as file:
        raw = file.read(maximum + 1)
    audit.check(0 < len(raw) <= maximum, "invalid archive file size")
    return focus.checked(raw, expected) if expected is not None else raw


def checked_record(raw, expected):
    audit.check(audit.sha(raw) == expected, "archive file digest differs")
    value = audit.parse(raw)
    audit.check(raw == focus.canonical(value), "archive JSON encoding differs")
    return value


def shard_stamp(header, shard, ordinal):
    stamp = {**header, "shard": shard["shard"], "attempt": 0}
    recovery = shard.get("recovery")
    if recovery and ordinal in recovery["missing"]:
        pins = recovery["plan_sha256"], recovery["authorization_sha256"]
        audit.check(all(isinstance(pin, str) and audit.DIGEST.fullmatch(pin) for pin in pins),
                    "invalid shard recovery authority")
        stamp.update(attempt=1, recovery_sha256=pins[0], recovery_authorization_sha256=pins[1])
    return stamp


def checked_projection(raw, receipt, item, stamp):
    envelope = checked_record(raw, receipt["checkpoint_sha256"])
    audit.check(set(envelope) == {*stamp, "document", "lookup"} and matches(envelope, stamp),
                "native row authority differs")
    row = envelope["document"]
    audit.check(set(row) == {*item, "status", "extraction", "disposition", "flags_sha256", "generation",
                             "decision", "field_review"} and matches(row, {**item, "status": "accepted"})
                and isinstance(row["extraction"], dict) and row["disposition"] in ("pay", "not_pay"),
                "invalid native row")
    decision = row["decision"]
    flags_sha = fingerprint(envelope["lookup"])
    audit.check(isinstance(envelope["lookup"], dict) and row["flags_sha256"] == flags_sha
                and matches(decision, {"method": "fresh_native_ledger_disposition", "model": audit.MODEL,
                    "revision": audit.REVISION, "extraction_sha256": fingerprint(row["extraction"]),
                    "flags_sha256": flags_sha, "disposition_sha256": fingerprint(row["disposition"])}),
                "native disposition provenance differs")
    calls, fresh = row["generation"]["calls"], decision["generation"]["calls"]
    audit.check(type(fresh) is int and type(calls) is int and 0 < fresh <= calls,
                "native disposition call count differs")
    return {k: row[k] for k in ("extraction", "disposition", "flags_sha256")}, fresh


def rebuild(release, plan, frozen, report, template_raw, read_row):
    audit.check(fingerprint(release) == RELEASE_SHA and fingerprint(plan) == PLAN_SHA,
                "a different focused production release or plan was supplied")
    binding = {"runtime_source_sha256": focus.RUNTIME, "worker_sha256": WORKER}
    audit.check(matches(release, {**binding, "version": 1, "phase": PHASE, "plan_sha256": PLAN_SHA,
                    "count": sum(audit.TOTAL.values()), "shards": focus.SHARDS})
                and matches(plan, {"version": 1, "phase": PHASE, "fields": list(focus.FIELDS),
                    "shards": focus.SHARDS, "image": release["image"], "ledger_sha256": audit.LEDGER,
                    "manifest_sha256": audit.MANIFEST}) and matches(plan["bindings"], binding)
                and release["image"].endswith("@sha256:" + focus.IMAGE_DIGEST), "release method differs")
    auth = report["authorization_sha256"]
    audit.check(isinstance(auth, str) and audit.DIGEST.fullmatch(auth), "invalid authorization digest")
    header = {**binding, "version": 1, "phase": PHASE, "release_sha256": RELEASE_SHA,
              "authorization_sha256": auth, "plan_sha256": PLAN_SHA, "image": release["image"],
              "manifest_sha256": audit.MANIFEST, "ledger_sha256": audit.LEDGER, "model": audit.MODEL,
              "revision": audit.REVISION, "snapshot_manifest_sha256": audit.SNAPSHOT}
    cohort = {"qualification_sha256": release["qualification_sha256"], "formal_confirmation_status": "inconclusive"}
    audit.check(matches(frozen, {**header, **cohort}) and matches(report, {**cohort, "version": 1, "phase": PHASE,
                    "purpose": "tournament_exploratory", "release_sha256": RELEASE_SHA, "coverage": audit.TOTAL,
                    "reference_r8_csv_sha256": focus.BASELINE_CSV, "freeze_sha256": fingerprint(frozen),
                    "schema_sha256": audit.SCHEMA, "organizer_template_sha256": audit.TEMPLATE}),
                "candidate audit or freeze authority differs")
    items, rows, shards = plan["documents"], frozen["rows"], frozen["shards"]
    audit.check(len(items) == len(rows) == sum(audit.TOTAL.values()) and len(shards) == focus.SHARDS,
                "incomplete archived run")
    for shard_ix, shard in enumerate(shards):
        audit.check(matches(shard, {"shard": shard_ix, "status": "Succeeded", "image": release["image"],
                                   "worker_sha256": WORKER, "plan_sha256": PLAN_SHA}), "shard identity differs")
    order = focus.template_order(template_raw, items)
    lines, ordered, controls = {}, [], []
    calls = dict.fromkeys(audit.TOTAL, 0)
    recovered = dict.fromkeys(audit.TOTAL, 0)
    for ordinal, (item, row) in enumerate(zip(items, rows)):
        split, identifier = item["split"], item["id"]
        shard_ix = ordinal % focus.SHARDS
        audit.check(set(item) == focus.ITEM and split in calls and isinstance(identifier, str)
                    and audit.DOC.fullmatch(identifier)
                    and all(isinstance(item[k], str) and audit.DIGEST.fullmatch(item[k])
                            for k in ("pdf_sha256", "source_checkpoint_sha256"))
                    and matches(row, {**item, "ordinal": ordinal, "shard": shard_ix})
                    and isinstance(row["etag"], str) and row["etag"]
                    and isinstance(row["checkpoint_sha256"], str) and audit.DIGEST.fullmatch(row["checkpoint_sha256"]),
                    "invalid checkpoint identity")
        stamp = shard_stamp(header, shards[shard_ix], ordinal)
        prediction, fresh = checked_projection(read_row(item, row), row, item, stamp)
        calls[split] += fresh
        recovered[split] += stamp["attempt"]
        ordered.append([ordinal, split, identifier, item["source_checkpoint_sha256"], row["checkpoint_sha256"],
                        row["etag"], stamp["attempt"], stamp.get("recovery_sha256"),
                        stamp.get("recovery_authorization_sha256")])
        if split == "test":
            lines[identifier] = focus.projected_line({**prediction, "id": identifier})
        else:
            controls.append([identifier, row["checkpoint_sha256"], fingerprint(prediction)])
    audit.check(len({i["id"] for i in items}) == len(items)
                and len({r["checkpoint_sha256"] for r in rows}) == len(rows)
                and len(controls) == audit.TOTAL["train"] and set(lines) == set(order)
                and matches(report, {"fresh_native_decision_calls": calls, "recovered_checkpoints": recovered,
                    "fresh_control_projections_sha256": fingerprint(controls),
                    "ordered_original_and_fresh_checkpoints_sha256": fingerprint(ordered)}),
                "final archive membership or decision evidence differs")
    output = audit.csv_line(audit.COLUMNS) + b"".join(lines[key] for key in order)
    return focus.checked(output, report["submission_sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--audit-sha256", required=True)
    parser.add_argument("--csv-sha256", help="optional digest supplied independently of the audited archive")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    root = Path.cwd().resolve(strict=True)
    folder, template, out = (audit.scoped(root, p) for p in (args.archive, args.template, args.output))
    audit.check(folder.is_dir() and not out.is_relative_to(folder) and out != template, "invalid output location")
    def record(name, pin):
        return checked_record(file_bytes(root, folder / name, 4 << 20), pin)
    report = record("candidate-audit.json", args.audit_sha256)
    release = record("release.json", RELEASE_SHA)
    plan = record("plan.json", PLAN_SHA)
    frozen = record("frozen.json", report["freeze_sha256"])
    file_bytes(root, folder / "authorization.json", 1 << 20, report["authorization_sha256"])
    def row(item, witness):
        file = folder / "frozen" / item["split"] / (item["id"] + ".json")
        return file_bytes(root, file, 4 << 20)
    output = rebuild(release, plan, frozen, report, file_bytes(root, template, 1 << 20), row)
    if args.csv_sha256 is not None:
        focus.checked(output, args.csv_sha256)
    audit.store_once(root, out, output)
    print(json.dumps({"test": audit.TOTAL["test"], "train": audit.TOTAL["train"], "bytes": len(output),
                      "submission_sha256": audit.sha(output)}, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, TypeError, IndexError) as error:
        sys.exit("Focused archive reconstruction failed: " + type(error).__name__)
