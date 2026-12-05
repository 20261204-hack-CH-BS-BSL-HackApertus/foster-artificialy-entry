"""Rebuild the original organizer-ordered CSV from an authorized, content-addressed case seal."""
import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

DIGEST = re.compile(r"[0-9a-f]{64}")
DOC = re.compile(r"doc-[a-f0-9]{12}")
MODEL = "swiss-ai/Apertus-v1.5-8B"
REVISION = "1519de0ae7f3d114879291810a58259966f64c99"
MANIFEST = "f71337ec2913c6b11e76acf48daf60a7e37c3d1ebde67814a0af63017c0ddf2f"
TEMPLATE = "caba05cbbbdbe6f144b81480ea1970fa0ce3b8f83f49daac78b6383c44bbe747"
LEDGER = "da085e7e634b5e34a338ff47800265d7730214bf35da7ac1c90f0e8a9cd8f41c"
SCHEMA = "956e6fa964ebe33f48d0e9ecab225b73a6fa96e5fa276c649f02ddb7e2f7c06f"
SNAPSHOT = "267c7c5bc55ea0b30c6f2148bf0a8c172143524ee112d8cec6fa9ebbb59705e4"
TOTAL = {"test": 200, "train": 8}
COLUMNS = ("id", "extraction", "disposition")


class AuditError(ValueError):
    pass


def check(ok, message):
    if not ok:
        raise AuditError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def parse(raw):
    def unique(items):
        result = dict(items)
        check(len(items) == len(result), "duplicate JSON key")
        return result

    def invalid(_):
        raise AuditError("nonfinite JSON value")

    return json.loads(raw, object_pairs_hook=unique, parse_constant=invalid)


def scoped(root, path):
    path = root / path
    check(path.resolve() == path and (path == root or root in path.parents), "path outside workspace or indirect")
    return path


def read(root, path):
    p = scoped(root, path)
    check(p.is_file(), "missing required regular file")
    return p.read_bytes()


def store_once(root, path, raw):
    path = scoped(root, path)
    check(path.parent.is_dir(), "missing private output directory")
    if path.exists():
        check(read(root, path) == raw, "existing output has different bytes")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent) as stage:
        stage.write(raw)
        stage.flush()
        os.fsync(stage.fileno())
        os.fchmod(stage.fileno(), 0o400)
        try:
            os.link(stage.name, path)
        except FileExistsError:
            check(read(root, path) == raw, "concurrent output differs")


def source_object(root, seal, digest):
    check(isinstance(digest, str) and DIGEST.fullmatch(digest), "invalid object digest")
    raw = read(root, seal / "objects" / digest)
    check(sha(raw) == digest, "sealed object differs from digest")
    return raw


def documents(manifest_raw):
    check(sha(manifest_raw) == MANIFEST, "unexpected original input manifest")
    manifest = parse(manifest_raw)
    docs = manifest["documents"]
    check(manifest["version"] == 1 and manifest["ledger_sha256"] == LEDGER, "manifest identity mismatch")
    check(Counter(d["split"] for d in docs) == TOTAL and len({d["id"] for d in docs}) == sum(TOTAL.values()),
          "manifest coverage mismatch")
    for doc in docs:
        check(DOC.fullmatch(doc["id"]) and DIGEST.fullmatch(doc["sha256"]) and type(doc["size"]) is int
              and doc["size"] > 0, "invalid manifest document")
    return docs


def organizer(root, dataset, docs):
    raw = read(root, dataset / "submission.csv")
    check(sha(raw) == TEMPLATE, "unexpected organizer template bytes or order")
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    check(tuple(reader.fieldnames or ()) == COLUMNS, "invalid organizer template columns")
    lines = list(reader)
    ids = [r["id"] for r in lines]
    check(len(ids) == TOTAL["test"] and set(ids) == {d["id"] for d in docs if d["split"] == "test"}
          and all(r["extraction"] == r["disposition"] == "" for r in lines), "invalid ordered template")
    for name, digest in (("elsinore.sqlite", LEDGER), ("extraction.schema.json", SCHEMA)):
        check(sha(read(root, dataset / name)) == digest, "organizer ledger or schema changed")
    for doc in docs:
        pdf = read(root, dataset / doc["split"] / (doc["id"] + ".pdf"))
        check(len(pdf) == doc["size"] and sha(pdf) == doc["sha256"], "organizer PDF changed")
    return ids


def csv_line(cells):
    stream = io.StringIO(newline="")
    csv.writer(stream, lineterminator="\n").writerow(cells)
    return stream.getvalue().encode("utf-8")


def projection(row):
    extraction = json.dumps(row["extraction"], ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    disposition = row["disposition"].encode("utf-8")
    line = csv_line((row["id"], extraction.decode("utf-8"), row["disposition"]))
    return line, {"extraction_utf8_sha256": sha(extraction), "disposition_utf8_sha256": sha(disposition),
                  "csv_record_utf8_lf_sha256": sha(line)}


def verify_row(row, doc):
    identity = {"id": doc["id"], "split": doc["split"], "pdf_sha256": doc["sha256"], "ledger_sha256": LEDGER,
                "manifest_sha256": MANIFEST, "model": MODEL, "revision": REVISION, "status": "accepted"}
    check(all(row.get(k) == v for k, v in identity.items()), "checkpoint identity or acceptance mismatch")
    check(isinstance(row.get("extraction"), dict) and row.get("disposition") in {"pay", "not_pay"}
          and isinstance(row.get("lookup"), dict) and type(row.get("generation", {}).get("calls")) is int
          and row["generation"]["calls"] >= 2, "missing prediction or inference evidence")
    pages = row.get("pages")
    check(isinstance(pages, list) and pages and all(p.get("page") == i and p.get("source") == "ocr"
          for i, p in enumerate(pages, 1)), "missing OCR evidence")


def provenance(case, row, arm, profiles):
    image = profiles["images"][case["image_sha256"]]
    check(sha(canonical(image)) == case["source_profile_sha256"] and arm["name"] == case["arm_execution"]
          and arm["image"] == image["image"] and case["model"] == profiles["model"]["repository"] == MODEL
          and case["model_revision"] == profiles["model"]["revision"] == REVISION
          and profiles["model"]["checkpoint_manifest_sha256"] == SNAPSHOT, "worker or model profile disagrees")
    env = arm["env"]
    n, shard, attempt = case["shards"], case["shard"], case["accepted_attempt"]
    check(n in (6, 12) and case["position"] % n == shard and int(env.get("FOSTER_ATTEMPT", 0)) == attempt
          and env["FOSTER_MANIFEST_SHA256"] == MANIFEST, "ARM execution geometry disagrees")
    if n == 12:
        check(int(env["FOSTER_TAIL_HALF"]) == shard and arm["tail_wrapper_sha256"] == profiles["tail_wrapper"]["source_sha256"],
              "split-tail source or geometry disagrees")
    else:
        check(int(env["FOSTER_SHARD"]) == shard and int(env["FOSTER_SHARDS"]) == n, "original shard geometry disagrees")
    if case["attribution"] == "partition_image_and_bounded_time":
        check("worker_digest" not in row and "shard_attempt" not in row and image["revision"] == "baseline"
              and attempt == 0, "historical attribution disagrees")
    else:
        check(case["attribution"] == "embedded_digest_and_attempt_plus_arm" and row["worker_digest"] == case["image_sha256"]
              and row["shard_attempt"] == attempt, "embedded provenance disagrees")
    trace = sha(canonical(row["recovery"])) if "recovery" in row else None
    check(case["observed_decoder"] == row.get("decoder") == image["decoder"] and case["observed_recovery_sha256"] == trace
          and case["observed_transport"] == row.get("transport_policy")
          and case["observed_generation_accounting"] == row.get("generation_accounting")
          and case["observed_generation_sha256"] == sha(canonical(row["generation"])), "inference trace differs")


def rebuild(root, dataset, seal, map_digest, candidate_digest):
    mapping_raw = read(root, seal / "case-map.json")
    check(sha(mapping_raw) == map_digest, "case map differs from trusted SHA-256")
    bound = parse(mapping_raw)
    check(bound["version"] == 1 and bound["candidate_sha256"] == candidate_digest, "candidate witness mismatch")
    check(bound["inputs"] == {"ledger_sha256": LEDGER, "manifest_sha256": MANIFEST, "schema_sha256": SCHEMA,
                              "template_sha256": TEMPLATE, "snapshot_manifest_sha256": SNAPSHOT},
          "case map input pins changed")
    for digest in bound["evidence_objects"]:
        source_object(root, seal, digest)
    profiles = parse(source_object(root, seal, bound["profiles_sha256"]))
    docs = documents(source_object(root, seal, MANIFEST))
    order = organizer(root, dataset, docs)
    index = {key: i for i, key in enumerate(order)}
    cases = bound["cases"]
    check(len(cases) == len(docs), "case map count mismatch")
    records = {}
    for pos, (case, doc) in enumerate(zip(cases, docs)):
        check(case["position"] == pos and case["template_position"] == index.get(doc["id"])
              and case["id"] == doc["id"] and case["split"] == doc["split"] and case["pdf_sha256"] == doc["sha256"]
              and case["ledger_sha256"] == LEDGER and case["schema_sha256"] == SCHEMA
              and case["manifest_sha256"] == MANIFEST and case["snapshot_manifest_sha256"] == SNAPSHOT,
              "case map binding mismatch")
        raw = source_object(root, seal, case["checkpoint_sha256"])
        check(len(raw) == case["checkpoint_bytes"], "checkpoint length mismatch")
        row = parse(raw)
        verify_row(row, doc)
        provenance(case, row, parse(source_object(root, seal, case["arm_receipt_sha256"])), profiles)
        line, projected = projection(row)
        check(projected == case["prediction"], "prediction projection differs from case map")
        if doc["split"] == "test":
            records[doc["id"]] = line
    candidate = csv_line(COLUMNS) + b"".join(records[key] for key in order)
    check(sha(candidate) == candidate_digest, "reconstructed CSV differs from independent candidate witness")
    return candidate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "seal", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("map-sha256", "candidate-sha256"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    root = Path.cwd().resolve(strict=True)
    os.umask(0o077)
    check(DIGEST.fullmatch(args.map_sha256) and DIGEST.fullmatch(args.candidate_sha256), "invalid trusted digest")
    dataset, seal, out = [scoped(root, path) for path in (args.dataset, args.seal, args.output)]
    check(out.suffix == ".csv" and not out.is_relative_to(dataset) and not out.is_relative_to(seal),
          "choose a CSV output outside the inputs and seal")
    raw = rebuild(root, dataset, seal, args.map_sha256, args.candidate_sha256)
    store_once(root, out, raw)
    print(json.dumps({"accepted": TOTAL, "csv_bytes": len(raw), "submission_sha256": sha(raw)}, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.exit(str(exc) if isinstance(exc, AuditError) else "reconstruction failed: " + type(exc).__name__)
