"""Private GPU entry point for a prespecified shard of one source-frozen method."""
from contextlib import redirect_stderr, redirect_stdout
import os
from pathlib import Path
import tempfile
from uuid import UUID

from azure.core import MatchConditions
import combined_run as native
if __name__ == "__main__":
    import contract as policy
    from contract import (ACCOUNT, CONTAINER, LEDGER, MANIFEST, NATIVE, OUTPUT, REVISION, SNAPSHOT, SOURCE,
                          canon, common, digest, parse, plan_check, release_check, require, row_key, sha,
                          verify_authorization)
else:
    import tournament_contract as policy
    from tournament_contract import (ACCOUNT, CONTAINER, LEDGER, MANIFEST, NATIVE, OUTPUT, REVISION, SNAPSHOT, SOURCE,
                                     canon, common, digest, parse, plan_check, release_check, require, row_key, sha,
                                     verify_authorization)


def baseline(raw, doc, item, phase):
    row = parse(raw)
    identity = native.row_identity(doc, {"ledger_sha256": LEDGER}, MANIFEST[phase])
    require(digest(raw) == item["source_checkpoint_sha256"] and all(row.get(k) == v for k, v in identity.items())
            and row.get("status") == "accepted" and row.get("disposition") in native.DECISIONS
            and native.validate_extraction(row["extraction"]) == row["extraction"]
            and isinstance(row.get("lookup"), dict) and type(row.get("pages")) is list and row["pages"]
            and all(p.get("source") == "ocr" and type(p.get("page")) is int and p["page"] == n
                    for n, p in enumerate(row["pages"], 1))
            and type(row["generation"]["calls"]) is int and row["generation"]["calls"] >= 2,
            "unverified_original_checkpoint")
    return row


def compare_record(raw, stamp, item, before, fields, ledger):
    record = parse(raw)
    require(canon(record) == raw and set(record) == {*stamp, "document", "lookup"}
            and canon({k: record[k] for k in stamp}) == canon(stamp), "invalid_native_envelope")
    result = record["document"]
    native.verify_row(result, item, before["extraction"], fields, ledger)
    flags = ledger.flags(result["extraction"])
    require(canon(flags) == canon(record["lookup"]) and digest(canon(flags)) == result["flags_sha256"],
            "ledger_replay_disagrees")
    return digest(raw)


def checked_version(blob, fingerprint, etag, retained=None):
    props = blob.get_blob_properties()
    require(policy.strong_etag(props.etag) == policy.strong_etag(etag) and
            type(props.size) is int and 0 < props.size <= 1 << 20, "checkpoint_version_changed")
    if retained is not None:
        require(props.creation_time is not None and props.last_modified is not None and
                policy.utc_ticks(props.creation_time.isoformat()) == policy.utc_ticks(retained["created_utc"]) and
                policy.utc_ticks(props.last_modified.isoformat()) == policy.utc_ticks(retained["written_utc"]),
                "retained_writer_window_changed")
    raw = blob.download_blob(etag=props.etag, match_condition=MatchConditions.IfNotModified).readall()
    require(len(raw) == props.size and digest(raw) == fingerprint, "checkpoint_bytes_changed")
    return raw


def journal(ordinal, stamp, hashed):
    binding = {k: stamp[k] for k in ("shard", "plan_sha256", "release_sha256", "authorization_sha256")}
    return canon({"version": 1, **binding, "ordinal": ordinal, "checkpoint_sha256": hashed})


def run(storage, phase, plan_sha, worker_sha, image_sha, shard, work, release_sha, authorization_sha, *,
        original_plan_sha=None, recovery_authorization_sha=None):
    recover = phase == policy.RECOVERY_PHASE
    require(type(shard) is int and 0 <= shard < policy.SHARDS and
            (recover or phase == policy.PHASE) and all(sha(value) for value in
            (plan_sha, worker_sha, release_sha, authorization_sha)), "invalid_worker_scope")
    require((recover and sha(original_plan_sha) and sha(recovery_authorization_sha)) or
            (not recover and original_plan_sha is None and recovery_authorization_sha is None), "invalid_recovery_scope")
    original_sha = original_plan_sha if recover else plan_sha
    source, output = SOURCE[policy.PHASE], OUTPUT
    released = native.read_verified(storage, output + "/release.json", release_sha, 1 << 16)
    authorized = native.read_verified(storage, output + "/authorization.json", authorization_sha, 1 << 15)
    release, authorization = parse(released), parse(authorized)
    require(canon(release) == released and canon(authorization) == authorized, "noncanonical_dispatch_binding")
    verify_authorization(authorization, release_sha, release["qualification_sha256"])
    if authorization["reason"] == policy.HEDGE_REASON:
        allocation_raw = native.read_verified(storage, output + "/allocation-decision.json",
                                              authorization["allocation_decision_sha256"], 1 << 15)
        allocation = parse(allocation_raw)
        require(canon(allocation) == allocation_raw, "noncanonical_allocation_decision")
        policy.verify_allocation_decision(allocation, release_sha, release["qualification_sha256"],
                                          authorization["issued_utc"])
    raw = native.read_verified(storage, output + "/plan.json", original_sha)
    plan = parse(raw)
    release_check(release, plan, original_sha)
    initial_stamp = common(plan, original_sha, shard, release_sha, authorization_sha)
    stamp = initial_stamp
    retained = {}
    ordinals = list(range(shard, len(plan["documents"]), policy.SHARDS))
    recovery_root = output + "/recovery/" + str(shard)
    if recover:
        auth_bytes = native.read_verified(storage, recovery_root + "/authorization.json", recovery_authorization_sha, 1 << 15)
        recovery_auth = parse(auth_bytes)
        require(canon(recovery_auth) == auth_bytes, "noncanonical_recovery_authorization")
        policy.verify_recovery_authorization(recovery_auth, plan_sha, release_sha, authorization_sha, shard)
        recovery_bytes = native.read_verified(storage, recovery_root + "/plan.json", plan_sha, 1 << 17)
        recovery = parse(recovery_bytes)
        require(canon(recovery) == recovery_bytes, "noncanonical_recovery_plan")
        retained, ordinals = policy.recovery_check(recovery, plan, original_sha, release_sha, authorization_sha, shard)
        require(policy.utc_ticks(authorization["issued_utc"]) <= policy.utc_ticks(recovery["original"]["started_utc"]) and
                policy.utc_ticks(recovery["original"]["finished_utc"]) <= policy.utc_ticks(recovery_auth["issued_utc"]),
                "invalid_recovery_sequence")
        stamp = policy.recovery_stamp(initial_stamp, plan_sha, recovery_authorization_sha)
    manifest = native.read_verified(storage, source + "/manifest.json", MANIFEST[policy.PHASE])
    docs = plan_check(plan, policy.PHASE, manifest)
    require(canon(plan) == raw and image_sha == plan["image"].rsplit("@", 1)[1]
            and stamp["worker_sha256"] == worker_sha and tuple(plan["fields"]) == tuple(native.FIELDS)
            and native.LEDGER_SHA == LEDGER and native.MODEL_ID == NATIVE and native.REVISION == REVISION
            and native.SNAPSHOT_SHA == SNAPSHOT and
            native.source_digest(Path(native.__file__).resolve(strict=True).parent) == stamp["runtime_source_sha256"],
            "challenger_identity_mismatch")
    tag_bytes = native.read_verified(storage, output + "/source-etags.json", plan["bindings"]["etag_manifest_sha256"])
    tags = policy.etag_map(tag_bytes, plan)
    ledger_file = work / "ledger.sqlite"
    native.checked_file(storage.get_blob_client(source + "/inputs/ledger.sqlite"), ledger_file, LEDGER, 64 << 20)
    ledger = native.Ledger(ledger_file)
    primary_status = output + "/outputs/status/" + str(shard) + ".json"
    status_key = recovery_root + "/status.json" if recover else primary_status
    require(not storage.get_blob_client(primary_status).exists() and
            (not recover or not storage.get_blob_client(status_key).exists()), "outcome_precedes_unique_shard_attempt")
    rows_root = recovery_root if recover else output + "/outputs"
    journal_root = output + "/journal/" + str(shard) + "/"
    sources, pending, witnesses = {}, [], {}
    for ordinal in range(shard, len(docs), plan["shards"]):
        doc, item = docs[ordinal], plan["documents"][ordinal]
        stem = item["split"] + "/" + item["id"]
        original_blob = storage.get_blob_client(source + "/rows/" + stem + ".json")
        raw = checked_version(original_blob, item["source_checkpoint_sha256"], tags[stem + ".json"])
        before = baseline(raw, doc, item, policy.PHASE)
        require(canon(ledger.flags(before["extraction"])) == canon(before["lookup"]), "original_ledger_disagrees")
        primary = storage.get_blob_client(output + "/" + row_key(item))
        mark_key = journal_root + str(ordinal) + ".json"
        if ordinal in retained:
            saved = retained[ordinal]
            previous = checked_version(primary, saved["checkpoint_sha256"], saved["etag"], saved)
            native.read_verified(storage, mark_key, digest(journal(ordinal, initial_stamp, saved["checkpoint_sha256"])))
            compare_record(previous, initial_stamp, item, before, plan["fields"], ledger)
            continue
        require(not primary.exists() and not storage.get_blob_client(mark_key).exists() and
                (not recover or not storage.get_blob_client(rows_root + "/rows/" + stem + ".json").exists()),
                "outcome_precedes_unique_shard_attempt")
        sources[item["id"]] = ordinal, item, before
        directory = work / str(ordinal)
        directory.mkdir()
        pdf = directory / "input.pdf"
        native.checked_file(storage.get_blob_client(source + "/inputs/" + stem + ".pdf"), pdf,
                            item["pdf_sha256"], native.MAX_PDF_BYTES, doc["size"])
        pending.append((item, before["extraction"], pdf, directory))

    def save(row):
        ordinal, item, before = sources[row["id"]]
        require(ordinal not in witnesses, "repeated_worker_prediction")
        raw = canon({**stamp, "document": row, "lookup": ledger.flags(row["extraction"])})
        sha256 = compare_record(raw, stamp, item, before, plan["fields"], ledger)
        if not recover:
            native.immutable(storage, journal_root + str(ordinal) + ".json", journal(ordinal, stamp, sha256))
        native.immutable(storage, rows_root + "/rows/" + item["split"] + "/" + item["id"] + ".json", raw)
        witnesses[ordinal] = sha256

    if pending:
        native.predict_pending(storage, pending, ledger, plan["fields"], work, save)
    require(sorted(witnesses) == ordinals and 0 < len(ordinals) <= 12, "incomplete_shard")
    if recover:
        require(not storage.get_blob_client(primary_status).exists(), "original_status_changed_during_recovery")
        for ix in ordinals:
            require(not storage.get_blob_client(output + "/" + row_key(plan["documents"][ix])).exists() and
                    not storage.get_blob_client(journal_root + str(ix) + ".json").exists(), "original_commit_appeared")
        for ix, saved in retained.items():
            blob = storage.get_blob_client(output + "/" + row_key(plan["documents"][ix]))
            checked_version(blob, saved["checkpoint_sha256"], saved["etag"], saved)
            native.read_verified(storage, journal_root + str(ix) + ".json", digest(journal(ix, initial_stamp, saved["checkpoint_sha256"])))
    rows = [{"ordinal": ix, **plan["documents"][ix], "checkpoint_sha256": witnesses[ix]} for ix in ordinals]
    status = canon({**stamp, "state": "completed", "rows": rows})
    native.immutable(storage, status_key, status)
    return len(rows), digest(status)


def main():
    os.umask(0o077)
    try:
        identity = os.environ["AZURE_CLIENT_ID"]
        require(os.environ["STORAGE_ACCOUNT"] == ACCOUNT and os.environ["BLOB_CONTAINER"] == CONTAINER
                and str(UUID(identity)) == identity and os.environ["MODEL_PREFIX"] == native.MODEL_PREFIX,
                "wrong_private_storage")
        with native.ManagedIdentityCredential(client_id=identity) as credential, native.ContainerClient(
            "https://" + ACCOUNT + ".blob.core.windows.net", CONTAINER, credential=credential,
            max_chunk_get_size=16 << 20,
        ) as storage, tempfile.TemporaryDirectory() as folder, open(os.devnull, "w") as quiet:
            with redirect_stdout(quiet), redirect_stderr(quiet):
                count, status = run(storage, os.environ["ROLLOUT_PHASE"], os.environ["ROLLOUT_PLAN_SHA256"],
                                    os.environ["ROLLOUT_WORKER_SHA256"], os.environ["ROLLOUT_IMAGE_SHA256"],
                                    int(os.environ["ROLLOUT_SHARD"]), Path(folder),
                                    os.environ["ROLLOUT_RELEASE_SHA256"], os.environ["ROLLOUT_AUTHORIZATION_SHA256"],
                                    original_plan_sha=os.environ.get("ROLLOUT_ORIGINAL_PLAN_SHA256"),
                                    recovery_authorization_sha=os.environ.get("ROLLOUT_RECOVERY_AUTHORIZATION_SHA256"))
        print("rollout_frozen_shard", count, status, flush=True)
    except native.BatchTransportError as error:
        print("rollout_transport_failed", error.kind, "settled" if error.settled else "unresolved", flush=True)
        if not error.settled:
            os._exit(75)
        return 1
    except Exception as error:
        print("rollout_shard_failed", type(error).__name__, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
