"""Compute the eleven registered cases after shard 12 closed with zero currently surviving outputs."""
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta, timezone
from io import BytesIO
import os
from pathlib import Path
import signal
import tempfile
from uuid import UUID
from zipfile import ZipFile

import current
import tournament_contract as tc
import tournament_worker as prior

engine = prior.native


def canonical_read(storage, key, expected, limit):
    raw = engine.read_verified(storage, key, expected, limit)
    value = tc.parse(raw)
    tc.require(tc.canon(value) == raw, "noncanonical_binding")
    return value


def check_primary_sources(storage, original):
    raw = engine.read_verified(storage, tc.OUTPUT + "/worker.zip", original["bindings"]["worker_sha256"], 1 << 18)
    with ZipFile(BytesIO(raw)) as archived:
        tc.require(archived.namelist() == ["__main__.py", "contract.py"], "unexpected_original_worker_members")
        for member, module in (("__main__.py", prior), ("contract.py", tc)):
            info = archived.getinfo(member)
            tc.require(info.compress_type == 0 and 0 < info.file_size <= 1 << 17 and
                       archived.read(member) == module.__loader__.get_data(module.__file__),
                       "registered_original_sources_disagree")


def empty_prefix(storage, prefix):
    return next(iter(storage.list_blobs(name_starts_with=prefix, results_per_page=1)), None) is None


def no_primary_commit(storage, item, shard, ordinal):
    key = tc.OUTPUT + "/" + tc.row_key(item)
    journal = tc.OUTPUT + f"/journal/{shard}/{ordinal}.json"
    tc.require(not storage.get_blob_client(key).exists() and not storage.get_blob_client(journal).exists(),
               "primary_commit_present")


def primary_guard(storage, plan, primary_stamp, shard, retained, missing):
    remaining_suffix(plan, shard, retained, missing)
    tc.require(primary_stamp["shard"] == shard and primary_stamp["attempt"] == 0 and
               not storage.get_blob_client(tc.OUTPUT + f"/outputs/status/{shard}.json").exists() and
               empty_prefix(storage, tc.OUTPUT + f"/journal/{shard}/") and
               empty_prefix(storage, tc.OUTPUT + f"/recovery/{shard}/") and
               empty_prefix(storage, current.PREDECESSOR_ROOT + f"/shards/{shard}/"), "primary_or_predecessor_activity")
    for ordinal in missing:
        no_primary_commit(storage, plan["documents"][ordinal], shard, ordinal)


def create(storage, key, raw):
    blob = storage.get_blob_client(key)
    blob.upload_blob(raw, overwrite=False)
    stored, _ = engine.bytes_from_blob(blob, len(raw))
    tc.require(stored == raw, "new_output_readback_mismatch")


def remaining_suffix(plan, shard, retained, missing):
    tc.require(type(shard) is int and shard == current.SHARD and len(plan["documents"]) == tc.COUNT and
               type(retained) is dict and not retained and type(missing) is list and
               all(type(n) is int for n in missing) and len(missing) == 11 and
               missing == list(range(shard, tc.COUNT, tc.SHARDS)), "expected_all_eleven_absent")


def apply(storage, plan, docs, tags, ledger, work, primary_stamp, stamp, shard, retained, missing, deadline):
    remaining_suffix(plan, shard, retained, missing)
    root = current.ROOT + f"/shards/{shard}"
    status_key = root + "/status.json"
    start_key = root + "/started.json"
    deadline()
    tc.require(not storage.get_blob_client(status_key).exists() and not storage.get_blob_client(start_key).exists() and
               empty_prefix(storage, root + "/rows/") and empty_prefix(storage, root + "/journal/"),
               "repair_outputs_already_present")
    primary_guard(storage, plan, primary_stamp, shard, retained, missing)
    source = tc.SOURCE[tc.PHASE]
    inputs = {}
    pending = []
    for ordinal in range(shard, len(docs), tc.SHARDS):
        deadline()
        item = plan["documents"][ordinal]
        stem = item["split"] + "/" + item["id"]
        original_blob = storage.get_blob_client(source + "/rows/" + stem + ".json")
        verified = prior.checked_version(original_blob, item["source_checkpoint_sha256"], tags[stem + ".json"])
        before = prior.baseline(verified, docs[ordinal], item, tc.PHASE)
        tc.require(tc.canon(ledger.flags(before["extraction"])) == tc.canon(before["lookup"]), "original_ledger_disagrees")
        directory = work / str(ordinal)
        directory.mkdir()
        pdf = directory / "input.pdf"
        engine.checked_file(storage.get_blob_client(source + "/inputs/" + stem + ".pdf"), pdf,
                            item["pdf_sha256"], engine.MAX_PDF_BYTES, docs[ordinal]["size"])
        inputs[item["id"]] = ordinal, item, before, stem
        pending.append((item, before["extraction"], pdf, directory))

    witnesses = {}
    def save(row):
        deadline()
        ordinal, item, before, stem = inputs[row["id"]]
        tc.require(len(witnesses) < len(missing) and ordinal == missing[len(witnesses)],
                   "off_plan_or_repeated_native_prediction")
        primary_guard(storage, plan, primary_stamp, shard, retained, missing)
        raw = tc.canon({**stamp, "document": row, "lookup": ledger.flags(row["extraction"])})
        sha = prior.compare_record(raw, stamp, item, before, plan["fields"], ledger)
        create(storage, root + f"/journal/{ordinal}.json", current.journal(ordinal, stamp, sha))
        create(storage, root + "/rows/" + stem + ".json", raw)
        witnesses[ordinal] = sha

    deadline()
    primary_guard(storage, plan, primary_stamp, shard, retained, missing)
    create(storage, start_key, tc.canon({**stamp, "state": "native_started", "ordinals": missing}))
    engine.predict_pending(storage, pending, ledger, plan["fields"], work, save)
    tc.require(list(witnesses) == missing, "incomplete_repair_shard")
    deadline()
    primary_guard(storage, plan, primary_stamp, shard, retained, missing)
    rows = [{"ordinal": i, **plan["documents"][i], "checkpoint_sha256": witnesses[i]} for i in missing]
    status = tc.canon({**stamp, "state": "completed", "rows": rows})
    create(storage, status_key, status)
    return len(rows), tc.digest(status)


def run(storage, env, work):
    phase = env["ROLLOUT_PHASE"]
    shard_text = env["ROLLOUT_SHARD"]
    shard = int(shard_text)
    proposed_sha = env["ROLLOUT_PLAN_SHA256"]
    owner_sha = env["ROLLOUT_AUTHORIZATION_SHA256"]
    registered_sha = env["ROLLOUT_REGISTRATION_SHA256"]
    original_sha = env["ROLLOUT_ORIGINAL_PLAN_SHA256"]
    worker_sha = env["ROLLOUT_WORKER_SHA256"]
    tc.require(phase == current.PHASE and env["ROLLOUT_RELEASE_SHA256"] == registered_sha and
               all(tc.sha(h) for h in (proposed_sha, owner_sha, registered_sha, original_sha, worker_sha)) and
               shard == current.SHARD and str(shard) == shard_text, "invalid_zero_repair_environment")
    registration = canonical_read(storage, current.ROOT + "/registration.json", registered_sha, 1 << 16)
    current.registration_check(registration)
    tc.require(registration["worker_sha256"] == worker_sha and env["ROLLOUT_IMAGE_SHA256"] ==
               registration["image"].rsplit("@", 1)[1] and registration["primary_plan_sha256"] == original_sha,
               "wrong_registered_repair_runtime")
    root = current.ROOT + f"/shards/{shard}"
    proposed = canonical_read(storage, root + "/plan.json", proposed_sha, 1 << 17)
    owner = canonical_read(storage, root + "/authorization.json", owner_sha, 1 << 15)
    original = canonical_read(storage, tc.OUTPUT + "/plan.json", original_sha, 1 << 18)
    release_sha = registration["primary_release_sha256"]
    auth_sha = registration["primary_authorization_sha256"]
    release = canonical_read(storage, tc.OUTPUT + "/release.json", release_sha, 1 << 16)
    authorization = canonical_read(storage, tc.OUTPUT + "/authorization.json", auth_sha, 1 << 15)
    tc.release_check(release, original, original_sha)
    tc.verify_authorization(authorization, release_sha, release["qualification_sha256"])
    if authorization["reason"] == tc.HEDGE_REASON:
        allocation = canonical_read(storage, tc.OUTPUT + "/allocation-decision.json",
                                    authorization["allocation_decision_sha256"], 1 << 15)
        tc.verify_allocation_decision(allocation, release_sha, release["qualification_sha256"], authorization["issued_utc"])
    retained, missing = current.plan_check(proposed, registration, original, shard)
    current.approval_check(owner, proposed, registration)
    tc.require(proposed["mode"] == current.NATIVE and
               tc.utc_ticks(authorization["issued_utc"]) <= tc.utc_ticks(proposed["original"]["started_utc"]),
               "wrong_native_scope_or_owner_timeline")
    limit = min(tc.utc_time(owner["issued_utc"]) + timedelta(seconds=owner["budget_seconds"]),
                tc.utc_time(owner["finish_by_utc"]))

    def deadline():
        remaining = (limit - datetime.now(timezone.utc)).total_seconds()
        timer, repeating = signal.getitimer(signal.ITIMER_REAL)
        tc.require(remaining > 0 and signal.getsignal(signal.SIGALRM) == signal.SIG_DFL and
                   repeating == 0 and 0 < timer <= remaining + 0.1, "repair_native_budget_expired_or_unprotected")

    deadline()
    source = tc.SOURCE[tc.PHASE]
    manifest = engine.read_verified(storage, source + "/manifest.json", tc.MANIFEST[tc.PHASE])
    docs = tc.plan_check(original, tc.PHASE, manifest)
    start_stamp = tc.common(original, original_sha, shard, release_sha, auth_sha)
    tc.require(tuple(engine.FIELDS) == tuple(original["fields"]) and engine.LEDGER_SHA == tc.LEDGER and
               engine.MODEL_ID == tc.NATIVE and engine.REVISION == tc.REVISION and engine.SNAPSHOT_SHA == tc.SNAPSHOT and
               engine.source_digest(Path(engine.__file__).resolve(strict=True).parent) == start_stamp["runtime_source_sha256"],
               "native_method_identity_mismatch")
    check_primary_sources(storage, original)
    tag_bytes = engine.read_verified(storage, tc.OUTPUT + "/source-etags.json", original["bindings"]["etag_manifest_sha256"])
    tags = tc.etag_map(tag_bytes, original)
    ledger_path = work / "ledger.sqlite"
    engine.checked_file(storage.get_blob_client(source + "/inputs/ledger.sqlite"), ledger_path, tc.LEDGER, 64 << 20)
    stamp = current.stamp(start_stamp, proposed, owner, registration)
    return apply(storage, original, docs, tags, engine.Ledger(ledger_path), work, start_stamp, stamp,
                 shard, retained, missing, deadline)


def main():
    os.umask(0o077)
    try:
        identity = os.environ["AZURE_CLIENT_ID"]
        tc.require(os.environ["STORAGE_ACCOUNT"] == tc.ACCOUNT and os.environ["BLOB_CONTAINER"] == tc.CONTAINER and
                   str(UUID(identity)) == identity and os.environ["MODEL_PREFIX"] == engine.MODEL_PREFIX,
                   "invalid_private_storage_or_model")
        with engine.ManagedIdentityCredential(client_id=identity) as credential, engine.ContainerClient(
            "https://" + tc.ACCOUNT + ".blob.core.windows.net", tc.CONTAINER, credential=credential,
            max_chunk_get_size=16 << 20,
        ) as storage, tempfile.TemporaryDirectory() as directory, open(os.devnull, "w") as quiet:
            with redirect_stdout(quiet), redirect_stderr(quiet):
                count, status = run(storage, os.environ, Path(directory))
        print("focused_zero_repair_shard", count, status, flush=True)
    except engine.BatchTransportError as error:
        print("focused_zero_repair_transport", error.kind, "settled" if error.settled else "unresolved", flush=True)
        if not error.settled:
            os._exit(75)
        return 1
    except Exception as error:
        print("focused_zero_repair_failed", type(error).__name__, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
