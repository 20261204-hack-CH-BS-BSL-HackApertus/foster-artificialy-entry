"""Run one resumable shard of invoice inference inside the private GPU job."""
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic
from uuid import UUID

from azure.core import MatchConditions
from azure.core.exceptions import ResourceExistsError, ResourceModifiedError, ResourceNotFoundError
from azure.identity import ManagedIdentityCredential
from azure.storage.blob import ContainerClient, ContentSettings

sys.path[:0] = ["/opt/foster/offline", "/opt/foster/service", "/opt/selfhost"]
from adapter import validate_extraction
from batch_transport import BatchApertus, BatchTransportError, make_batch_server, record_generation
from config import ServiceError
from job import fetch_snapshot
from ledger import Ledger
from model import DEFAULT_MANIFEST, MODEL_ID, REVISION, NativeModel
from pages import MAX_PDF_BYTES
from run import ID, predict
from recovery import RecoveringApertus
from invoice_date import select_field_r7

SHA256 = re.compile(r"[0-9a-f]{64}")
COUNTERS = ("calls", "eos_stops", "length_stops", "prompt_tokens", "generated_tokens", "generation_s")
JSON_CONTENT = ContentSettings(content_type="application/json")


def now():
    return datetime.now(timezone.utc).isoformat()


def bytes_from_blob(blob, maximum):
    properties = blob.get_blob_properties()
    if not 0 < properties.size <= maximum:
        raise ValueError("blob_size_outside_limit")
    data = blob.download_blob(etag=properties.etag, match_condition=MatchConditions.IfNotModified).readall()
    if len(data) != properties.size:
        raise ValueError("incomplete_blob")
    return data, properties.etag


def checked_file(blob, path, digest, maximum, expected_size=None):
    raw, _ = bytes_from_blob(blob, maximum)
    if sha256(raw).hexdigest() != digest or (expected_size is not None and len(raw) != expected_size):
        raise ValueError("input_fingerprint_mismatch")
    with path.open("xb") as handle:
        handle.write(raw)


def serialize(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf8")


def read_manifest(raw):
    manifest = json.loads(raw)
    if type(manifest) is not dict or manifest.get("version") != 1 or not SHA256.fullmatch(manifest["ledger_sha256"]):
        raise ValueError("invalid_manifest")
    documents = manifest["documents"]
    if not isinstance(documents, list) or not 1 <= len(documents) <= 600:
        raise ValueError("invalid_document_count")
    seen = set()
    for doc in documents:
        if (not ID.fullmatch(doc["id"]) or doc["id"] in seen or doc["split"] not in {"test", "train"}
                or not SHA256.fullmatch(doc["sha256"]) or type(doc["size"]) is not int
                or not 0 < doc["size"] <= MAX_PDF_BYTES):
            raise ValueError("invalid_document_entry")
        seen.add(doc["id"])
    return manifest


def row_identity(doc, manifest, manifest_hash):
    return {"id": doc["id"], "split": doc["split"], "pdf_sha256": doc["sha256"],
            "ledger_sha256": manifest["ledger_sha256"], "manifest_sha256": manifest_hash,
            "model": MODEL_ID, "revision": REVISION}


def previous(blob, identity):
    try:
        raw, tag = bytes_from_blob(blob, 1 << 20)
    except ResourceNotFoundError:
        return None, None
    row = json.loads(raw)
    if any(row.get(k) != v for k, v in identity.items()):
        raise ValueError("checkpoint_identity_mismatch")
    if row["status"] == "accepted":
        if (row["disposition"] not in {"pay", "not_pay"} or not row["pages"]
                or validate_extraction(row["extraction"]) != row["extraction"]
                or row["generation"]["calls"] < 2 or not isinstance(row["lookup"], dict)):
            raise ValueError("invalid_accepted_checkpoint")
    return row, tag


def save(blob, identity, row, etag):
    options = {"overwrite": False} if etag is None else {
        "overwrite": True, "etag": etag, "match_condition": MatchConditions.IfNotModified}
    try:
        blob.upload_blob(serialize(row), content_settings=JSON_CONTENT, **options)
        return row["status"]
    except (ResourceExistsError, ResourceModifiedError):
        current, _ = previous(blob, identity)
        if current is None or current["status"] != "accepted":
            raise RuntimeError("checkpoint_conflict") from None
        return current["status"]


def process(doc, identity, container, prefix, ledger, client, native, work):
    row = {**identity, "started_utc": now(), "pages": [], "lookup": None, "supplier_uid": None,
           "extraction": None, "disposition": None}
    start = monotonic()
    client.history.clear()
    before = {k: native.metadata[k] for k in COUNTERS}
    stage = "input_failure"
    try:
        with TemporaryDirectory(dir=work) as scratch:
            folder = Path(scratch)
            path = folder / "input.pdf"
            source = container.get_blob_client(f"{prefix}/inputs/{doc['split']}/{doc['id']}.pdf")
            checked_file(source, path, doc["sha256"], MAX_PDF_BYTES, doc["size"])
            stage = "inference_failure"
            extraction, disposition, status, pages, lookup, audit = predict(client, ledger, path, folder)
            row.update(status=status, pages=pages, lookup=lookup, supplier_uid=audit)
            if status == "accepted":
                row.update(extraction=extraction, disposition=disposition)
    except BatchTransportError as exc:
        row.update(status=stage, error_class=type(exc).__name__,
                   transport={"phase": exc.phase, "kind": exc.kind, "settled": exc.settled})
    except ServiceError as exc:
        row.update(status=stage, error_class=type(exc).__name__, transport={"phase": "response_validation",
                                                                          "settled": True})
    except Exception as exc:
        row.update(status=stage, error_class=type(exc).__name__)
    row["decoder"] = "apertus-grouped-grounded-invoice-v7"
    row["transport_policy"] = {"request_timeout_s": client.client.request_timeout,
                               "drain_timeout_s": client.client.drain_timeout}
    row["worker_digest"] = os.environ["FOSTER_WORKER_IMAGE_SHA256"]
    row["shard_attempt"] = int(os.environ.get("FOSTER_ATTEMPT", "0"))
    row["recovery"] = list(client.history)
    settled = not client.client.request_gate.poisoned and row.get("transport", {}).get("settled", True)
    record_generation(row, before, native.metadata, COUNTERS, settled=settled)
    row.update(elapsed_s=round(monotonic() - start, 3), finished_utc=now())
    return row


def execute(container, prefix, shard, count):
    raw, _ = bytes_from_blob(container.get_blob_client(prefix + "/manifest.json"), 1 << 20)
    manifest = read_manifest(raw)
    manifest_hash = sha256(raw).hexdigest()
    required_manifest_hash = os.getenv("FOSTER_MANIFEST_SHA256")
    if required_manifest_hash and required_manifest_hash != manifest_hash:
        raise ValueError("unexpected_manifest_digest")
    pending = []
    abandoned_native = False
    counts = Counter()
    total = 0
    for doc in manifest["documents"][shard::count]:
        total += 1
        identity = row_identity(doc, manifest, manifest_hash)
        blob = container.get_blob_client(f"{prefix}/rows/{doc['split']}/{doc['id']}.json")
        prior, etag = previous(blob, identity)
        if prior is not None and prior["status"] == "accepted":
            counts["accepted"] += 1
        else:
            pending.append((doc, identity, blob, etag))

    report_blob = container.get_blob_client(f"{prefix}/status/{shard}.json")
    def report(state):
        body = {"state": state, "updated_utc": now(), "shard": shard, "shards": count,
                "total": total, "counts": dict(counts), "manifest_sha256": manifest_hash}
        report_blob.upload_blob(serialize(body), overwrite=True, content_settings=JSON_CONTENT)

    if pending:
        report("loading")
        checkpoint = json.loads(DEFAULT_MANIFEST.read_bytes())
        expected_prefix = f"selfhost/models/{MODEL_ID}/{REVISION}"
        if os.environ["MODEL_PREFIX"] != expected_prefix:
            raise ValueError("incorrect_model_prefix")
        with TemporaryDirectory() as folder, ExitStack() as cleanup:
            work = Path(folder)
            db = work / "ledger.sqlite"
            checked_file(container.get_blob_client(prefix + "/inputs/ledger.sqlite"), db,
                         manifest["ledger_sha256"], 64 << 20)
            ledger = Ledger(db)
            snapshot = work / "model"
            snapshot.mkdir()
            fetch_snapshot(container, expected_prefix, checkpoint, snapshot, cleanup)
            native = NativeModel(snapshot, already_verified=True)
            with make_batch_server(native, port=0) as server:
                thread = Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    client = RecoveringApertus(BatchApertus(server, MODEL_ID), native, field_selector=select_field_r7)
                    report("running")
                    for doc, identity, blob, etag in pending:
                        row = process(doc, identity, container, prefix, ledger, client, native, work)
                        result = save(blob, identity, row, etag)
                        counts[result] += 1
                        report("running")
                        print(f"shard={shard} completed={sum(counts.values())}/{total} status={result}", flush=True)
                        if row["generation_accounting"] == "unresolved":
                            abandoned_native = server.request_gate.poisoned
                            break
                finally:
                    # A timed-out GPU generation may still own this daemon thread. Release the
                    # listening socket on exit and let the job terminate without another invoice.
                    if not server.request_gate.poisoned:
                        server.shutdown()
                        thread.join()
    complete = counts["accepted"] == total
    report("completed" if complete else "incomplete")
    if abandoned_native:
        return 75
    return 0 if complete else 2


def main():
    os.umask(0o077)
    prefix = os.environ["FOSTER_BATCH_PREFIX"]
    run_id = prefix.removeprefix("foster/competition/")
    if f"foster/competition/{UUID(run_id)}" != prefix:
        raise ValueError("invalid_prefix")
    shard, count = int(os.environ["FOSTER_SHARD"]), int(os.environ["FOSTER_SHARDS"])
    if not 0 <= shard < count <= 600:
        raise ValueError("invalid_shard")
    account = os.environ["STORAGE_ACCOUNT"]
    if not re.fullmatch(r"[a-z0-9]{3,24}", account):
        raise ValueError("invalid_account")
    with ManagedIdentityCredential(client_id=os.environ["AZURE_CLIENT_ID"]) as credential, ContainerClient(
        f"https://{account}.blob.core.windows.net", os.environ["BLOB_CONTAINER"], credential=credential,
        max_chunk_get_size=16 << 20,
    ) as container:
        return execute(container, prefix, shard, count)


if __name__ == "__main__":
    try:
        result = main()
    except Exception as error:
        import traceback
        frames = [f"{Path(frame.filename).name}:{frame.lineno}" for frame in traceback.extract_tb(error.__traceback__)[-5:]]
        print("batch_failed", type(error).__name__, " ".join(frames), flush=True)
        result = 1
    if result == 75:
        # A native CUDA call may still occupy a daemon thread. Checkpoints and shard status
        # were flushed above. Exit before interpreter teardown can wait on that generation.
        os._exit(result)
    raise SystemExit(result)
