"""Rebuild the mixed focused CSV from an authenticated offline production archive."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
PRIOR_SHA = "7cf58b82ee3cd1e7736a92c4a00eebba00df6b5cb6a56fc91713e5bba0c81415"
if hashlib.sha256((HERE / "repack.py").read_bytes()).hexdigest() != PRIOR_SHA:
    raise ValueError("Unexpected focused archive verifier.")
sys.path.insert(0, str(HERE))
import repack as prior

audit, focus = prior.audit, prior.focus
ZERO = "focused_zero_repair"
SHARD = 12
ZERO_ORDINALS = tuple(range(SHARD, sum(audit.TOTAL.values()), focus.SHARDS))
clock = re.compile(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.(\d{1,7}))?(?:Z|\+00:00)")
JOURNAL = ("shard", "plan_sha256", "release_sha256", "authorization_sha256")
REPAIR = ("repair_phase", "repair_registration_sha256", "recovery_sha256", "recovery_authorization_sha256")


def pin(value):
    return isinstance(value, str) and audit.DIGEST.fullmatch(value) is not None


def instant(value):
    match = clock.fullmatch(value) if isinstance(value, str) else None
    audit.check(match is not None, "Invalid archive timestamp.")
    return (datetime.fromisoformat(match[1]).replace(tzinfo=timezone.utc),
            int((match[2] or "").ljust(7, "0")))


def same(record, expected, reason):
    audit.check(prior.matches(record, expected), reason)


def header(release, plan, reg, frozen, report):
    fingerprint = prior.fingerprint
    audit.check(fingerprint(release) == prior.RELEASE_SHA and fingerprint(plan) == prior.PLAN_SHA,
                "Different primary focused plan or release.")
    base = {"version": 1, "phase": prior.PHASE, "image": release["image"], "manifest_sha256": audit.MANIFEST,
            "ledger_sha256": audit.LEDGER, "model": audit.MODEL, "revision": audit.REVISION,
            "snapshot_manifest_sha256": audit.SNAPSHOT, "worker_sha256": prior.WORKER,
            "runtime_source_sha256": focus.RUNTIME, "plan_sha256": prior.PLAN_SHA,
            "release_sha256": prior.RELEASE_SHA, "authorization_sha256": report["authorization_sha256"]}
    same(release, {"version": 1, "phase": prior.PHASE, "worker_sha256": prior.WORKER,
                   "runtime_source_sha256": focus.RUNTIME, "plan_sha256": prior.PLAN_SHA,
                   "count": sum(audit.TOTAL.values()), "shards": focus.SHARDS}, "Wrong primary release.")
    same(plan, {"version": 1, "phase": prior.PHASE, "fields": list(focus.FIELDS), "shards": focus.SHARDS,
                "image": base["image"], "manifest_sha256": audit.MANIFEST, "ledger_sha256": audit.LEDGER},
         "Wrong primary extraction method.")
    same(plan["bindings"], {"runtime_source_sha256": focus.RUNTIME, "worker_sha256": prior.WORKER},
         "Wrong primary source hashes.")
    audit.check(base["image"].endswith("@sha256:" + focus.IMAGE_DIGEST) and pin(base["authorization_sha256"]),
                "Wrong primary image or authorization.")
    reg_sha = fingerprint(reg)
    same(reg, {"version": 1, "phase": ZERO, "primary_plan_sha256": prior.PLAN_SHA,
               "primary_release_sha256": prior.RELEASE_SHA, "primary_authorization_sha256": base["authorization_sha256"],
               "image": base["image"]}, "Wrong repair registration.")
    audit.check(pin(reg["worker_sha256"]) and reg["worker_sha256"] != prior.WORKER and
                all(isinstance(reg[k], str) and reg[k] for k in ("primary_output_prefix", "output_prefix", "caveat"))
                and reg["primary_output_prefix"] != reg["output_prefix"], "Invalid repair source.")
    shared = {"version": 1, "phase": ZERO, "purpose": "tournament_exploratory",
              "formal_confirmation_status": "inconclusive", "registration_sha256": reg_sha,
              "release_sha256": prior.RELEASE_SHA, "authorization_sha256": base["authorization_sha256"],
              "qualification_sha256": release["qualification_sha256"], "caveat": reg["caveat"], "coverage": audit.TOTAL,
              "repair_plan_sha256": report["repair_plan_sha256"],
              "repair_authorization_sha256": report["repair_authorization_sha256"]}
    required = (shared["repair_plan_sha256"], shared["repair_authorization_sha256"], reg_sha)
    audit.check(all(pin(p) for p in required) and len(set(required)) == 3, "Missing distinct repair digests.")
    same(frozen, {**shared, "plan_sha256": prior.PLAN_SHA, "source_image": base["image"],
                  "primary_prefix": reg["primary_output_prefix"], "repair_prefix": reg["output_prefix"]},
         "Wrong mixed freeze.")
    same(report, {**shared, "freeze_sha256": fingerprint(frozen), "schema_sha256": audit.SCHEMA,
                  "reference_r8_csv_sha256": focus.BASELINE_CSV, "organizer_template_sha256": audit.TEMPLATE},
         "Wrong mixed candidate audit.")
    return base


def checked_shards(frozen, report):
    shards = frozen["shards"]
    audit.check(len(shards) == focus.SHARDS, "Missing shard scopes.")
    executions, summary = [], []
    for n, scope in enumerate(shards):
        members = list(range(n, sum(audit.TOTAL.values()), focus.SHARDS))
        original = scope["original"]
        audit.check(isinstance(original["execution"], str) and original["execution"], "Missing original writer.")
        executions.append(original["execution"])
        if n == SHARD:
            same(scope, {"shard": n, "retained": [], "missing": members, "resolution": "zero_survivors_repaired",
                         "repair_plan_sha256": frozen["repair_plan_sha256"],
                         "repair_authorization_sha256": frozen["repair_authorization_sha256"]}, "Wrong repair scope.")
            repair = scope["repair"]
            audit.check(original["status"] == "Failed" and original["finished_utc"] is None and
                        isinstance(repair["execution"], str) and repair["execution"] and repair["status"] == "Succeeded"
                        and instant(original["started_utc"]) < instant(scope["terminal_observed_utc"])
                        <= instant(repair["started_utc"]) < instant(repair["finished_utc"]), "Wrong repair lineage.")
            executions.append(repair["execution"])
        else:
            same(scope, {"shard": n, "retained": members, "missing": [], "repair": None,
                         "resolution": "primary_completed"}, "Wrong primary scope.")
            audit.check(original["status"] == "Succeeded" and
                        instant(original["started_utc"]) < instant(original["finished_utc"]), "Wrong primary window.")
        status = ((frozen["repair_prefix"] + "/shards/" + str(n) + "/status.json") if n == SHARD else
                  (frozen["primary_prefix"] + "/outputs/status/" + str(n) + ".json"))
        audit.check(scope["status_or_closure_key"] == status and pin(frozen["objects"][status]["sha256"]),
                    "Missing or changed shard status.")
        summary.append({k: scope[k] for k in ("shard", "original", "repair", "resolution", "terminal_observed_utc")
                        if k in scope})
    audit.check(len(set(executions)) == focus.SHARDS + 1 and
                focus.canonical(summary) == focus.canonical(report["shard_resolutions"]), "Wrong writer summary.")


def check_refs(frozen, reg):
    objects = frozen["objects"]
    primary, repair = frozen["primary_prefix"], frozen["repair_prefix"]
    stem = repair + "/shards/" + str(SHARD)
    refs = {repair + "/registration.json": frozen["registration_sha256"], repair + "/worker.zip": reg["worker_sha256"],
            stem + "/plan.json": frozen["repair_plan_sha256"], stem + "/authorization.json": frozen["repair_authorization_sha256"]}
    audit.check(all(objects[key]["sha256"] == pin_value for key, pin_value in refs.items())
                and primary + "/outputs/status/" + str(SHARD) + ".json" not in objects
                and not any(k.startswith((primary + "/journal/" + str(SHARD) + "/",
                                          primary + "/recovery/" + str(SHARD) + "/")) for k in objects),
                "Conflicting primary or repair archive.")
    return objects


def rebuild(release, plan, registration, frozen, report, template_raw, read_row):
    base = header(release, plan, registration, frozen, report)
    checked_shards(frozen, report)
    objects = check_refs(frozen, registration)
    docs, rows = plan["documents"], frozen["rows"]
    audit.check(len(docs) == len(rows) == sum(audit.TOTAL.values()) and
                len({d["id"] for d in docs}) == len(docs), "Incomplete document roster.")
    order = focus.template_order(template_raw, docs)
    lines, controls, ordered = {}, [], []
    calls, recovered = dict.fromkeys(audit.TOTAL, 0), dict.fromkeys(audit.TOTAL, 0)
    seen, originals = set(), {item["source_checkpoint_sha256"] for item in docs}
    for i, (item, row) in enumerate(zip(docs, rows)):
        split, identifier = item["split"], item["id"]
        audit.check(set(item) == focus.ITEM and split in calls and isinstance(identifier, str) and
                    audit.DOC.fullmatch(identifier) and pin(item["source_checkpoint_sha256"]) and pin(item["pdf_sha256"]),
                    "Invalid document identity.")
        shard, is_repair = i % focus.SHARDS, i % focus.SHARDS == SHARD
        scope = frozen["shards"][shard]
        writer = scope["repair"] if is_repair else scope["original"]
        name = split + "/" + identifier + ".json"
        original_key = frozen["primary_prefix"] + "/outputs/rows/" + name
        if is_repair:
            stem = frozen["repair_prefix"] + "/shards/" + str(shard)
            row_key, journal_key = stem + "/rows/" + name, stem + "/journal/" + str(i) + ".json"
            audit.check(original_key not in objects, "A repaired position also has a primary checkpoint.")
        else:
            row_key = original_key
            journal_key = frozen["primary_prefix"] + "/journal/" + str(shard) + "/" + str(i) + ".json"
        same(row, {**item, "ordinal": i, "shard": shard, "attempt": int(is_repair), "writer": writer["execution"],
                   "writer_status": "Succeeded", "row_key": row_key, "journal_key": journal_key}, "Wrong row writer.")
        row_pin = row["checkpoint_sha256"]
        ref, marked = objects[row_key], objects[journal_key]
        audit.check(pin(row_pin) and row_pin not in seen and row_pin not in originals and
                    isinstance(row["etag"], str) and row["etag"] and row["etag"] == ref["etag"]
                    and row_pin == ref["sha256"], "Changed native checkpoint reference.")
        seen.add(row_pin)
        written, journal_time = instant(ref["written_utc"]), instant(marked["written_utc"])
        audit.check(written == instant(ref["created_utc"]) and journal_time == instant(marked["created_utc"])
                    and instant(writer["started_utc"]) <= journal_time <= written <= instant(writer["finished_utc"]),
                    "Checkpoint or journal outside the writer window.")
        stamp = {**base, "shard": shard, "attempt": int(is_repair)}
        if is_repair:
            stamp.update(repair_phase=ZERO, repair_registration_sha256=frozen["registration_sha256"],
                         repair_worker_sha256=registration["worker_sha256"], recovery_sha256=frozen["repair_plan_sha256"],
                         recovery_authorization_sha256=frozen["repair_authorization_sha256"])
        keys = JOURNAL + REPAIR if is_repair else JOURNAL
        marker = {**{k: stamp[k] for k in keys}, "version": 1, "ordinal": i, "checkpoint_sha256": row_pin}
        audit.check(prior.fingerprint(marker) == marked["sha256"], "Wrong checkpoint journal.")
        raw = read_row(item, row)
        audit.check(len(raw) == ref["size"], "Checkpoint size differs.")
        pred, count = prior.checked_projection(raw, row, item, stamp)
        calls[split] += count
        recovered[split] += int(is_repair)
        ordered.append([i, split, identifier, item["source_checkpoint_sha256"], row_pin, row["etag"],
                        stamp["attempt"], stamp.get("recovery_sha256"), stamp.get("recovery_authorization_sha256")])
        if split == "test":
            lines[identifier] = focus.projected_line({**pred, "id": identifier})
        else:
            controls.append([identifier, row_pin, prior.fingerprint(pred)])
    same(report, {"fresh_native_decision_calls": calls, "recovered_checkpoints": recovered,
                  "fresh_control_projections_sha256": prior.fingerprint(controls),
                  "ordered_original_and_fresh_checkpoints_sha256": prior.fingerprint(ordered)},
         "Mixed row evidence differs from the audit.")
    audit.check(len(originals) == len(docs) and sum(recovered.values()) == len(ZERO_ORDINALS) and
                len(controls) == audit.TOTAL["train"] and set(lines) == set(order), "Wrong split or repair count.")
    return focus.checked(audit.csv_line(audit.COLUMNS) + b"".join(lines[k] for k in order), report["submission_sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("primary", "merged", "registration", "template", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--audit-sha256", required=True)
    parser.add_argument("--csv-sha256", help="optional additional independent submission digest")
    args = parser.parse_args()
    os.umask(0o077)
    root = Path.cwd().resolve(strict=True)
    primary, merged, regfile, template, out = (audit.scoped(root, p) for p in
        (args.primary, args.merged, args.registration, args.template, args.output))
    audit.check(primary.is_dir() and merged.is_dir() and not out.is_relative_to(primary) and
                not out.is_relative_to(merged) and out not in (regfile, template), "Invalid output location.")
    def record(file, fingerprint):
        return prior.checked_record(prior.file_bytes(root, file, 4 << 20), fingerprint)
    report = record(merged / "candidate-audit.json", args.audit_sha256)
    frozen = record(merged / "frozen.json", report["freeze_sha256"])
    reg = record(regfile, report["registration_sha256"])
    release = record(primary / "release.json", prior.RELEASE_SHA)
    plan = record(primary / "plan.json", prior.PLAN_SHA)
    prior.file_bytes(root, primary / "authorization.json", 1 << 20, report["authorization_sha256"])
    def row(item, witness):
        return prior.file_bytes(root, merged / item["split"] / (item["id"] + ".json"), 4 << 20)
    raw = rebuild(release, plan, reg, frozen, report, prior.file_bytes(root, template, 1 << 20), row)
    if args.csv_sha256 is not None:
        focus.checked(raw, args.csv_sha256)
    audit.store_once(root, out, raw)
    print(json.dumps({"test": audit.TOTAL["test"], "train": audit.TOTAL["train"], "primary": 197,
                      "repair": len(ZERO_ORDINALS), "bytes": len(raw), "submission_sha256": audit.sha(raw)},
                     sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, TypeError, IndexError) as error:
        sys.exit("Mixed archive reconstruction failed (" + type(error).__name__ + ").")
