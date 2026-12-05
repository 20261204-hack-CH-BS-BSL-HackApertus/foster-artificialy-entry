"""Export independently attested historical field and decision receipts from a local object archive.

Each file in --objects is named by its raw SHA-256, with no extension. The index
is an externally pinned custody record, not a hash computed from local predictions.
It contains format="foster-candidate-archive-index-v1", approval_sha256,
scope_sha256, manifest_sha256, release_sha256, ledger_sha256, snapshot_sha256,
joint_sha256, public_key_sha256, signature_sha256, and documents. Each document
lists id, baseline_sha256, capture_sha256, infer_sha256, and focused_sha256
(null unless a paired confirmation comparator is available). Include
comparator_release_sha256 (null for joint-only archives). Inputs stay local.
"""

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
from contextlib import ExitStack
from tempfile import TemporaryDirectory
from uuid import UUID

from ops.candidates.collect import csv_table, validate_mask, wire
from ops.candidates.decision import verified_ledger, verify_fresh
from ops.reproduction import reconstruct as original
from verify.collect import fits


HEX = re.compile(r"[0-9a-f]{64}")
DOC = re.compile(r"doc-[0-9a-f]{12}")
FOCUSED = ("issuer.uid", "payment.iban")
JOINT = ("number", "issued_on", *FOCUSED)
BROAD = "bb6b57b708bbab2b67a5f0e24f5fc531170bf8f6d58bfc8e6a066fa4713d1b85"
FOCUS = "f8868980172fea3867c943e221a28251f713bca2a648516bcfdd2340e2eac05f"
RUNTIME = {
    "runtime/lean_fields.py": "4b090fc14b563725cb0298ff8a2924a5aeeac2cebbd1d608d215c83f20ebd403",
    "runtime/lean_worker.py": "bd55b1c3ecb59ec57d0992a4da16dcc4c0d4bf076198f0fe92c6af8f8f2ba8ca",
    "runtime/cloud_entry.py": "ebc638fd1c390c0bfd2998e35f87d1dafb60f480389d5a4de7999878e1b3eec5",
}
COHORTS = {"candidate200": (200, "test"), "confirmation37": (37, "train")}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(value):
    return sha(wire(value))


def parse(raw, canonical=False):
    def unique(pairs):
        value = dict(pairs)
        require(len(value) == len(pairs), "duplicate archive JSON key")
        return value

    def finite(_):
        raise ValueError("nonfinite archive JSON value")

    value = json.loads(raw, object_pairs_hook=unique, parse_constant=finite)
    if canonical:
        require(wire(value) == raw, "changed historical serialization")
    return value


def checked(path, expected, cap):
    require(isinstance(expected, str) and HEX.fullmatch(expected), "invalid object digest")
    require(path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= cap, "missing or oversized object")
    with path.open("rb") as stream:
        raw = stream.read(cap + 1)
    require(len(raw) <= cap and sha(raw) == expected, "archive object digest mismatch")
    return raw


class Objects:
    def __init__(self, root):
        self.root = root.resolve(strict=True)
        require(self.root.is_dir(), "missing archive directory")

    def raw(self, key, cap):
        require(isinstance(key, str) and HEX.fullmatch(key), "invalid archive object locator")
        return checked(self.root / key, key, cap)

    def json(self, key, cap, canonical=True):
        return parse(self.raw(key, cap), canonical)


def authority(index, store, signer):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    raw = store.raw(index["approval_sha256"], 8192)
    key = serialization.load_pem_public_key(store.raw(index["public_key_sha256"], 2048))
    require(isinstance(key, Ed25519PublicKey), "unexpected historical approval algorithm")
    der = key.public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
    require(sha(der) == signer, "untrusted historical approval signer")
    key.verify(store.raw(index["signature_sha256"], 64), raw)
    approval = parse(raw, True)
    require(approval["format"] == "foster-lean-approval-v1" and approval["decision_policy"] == "original-r8"
            and approval["reuse_mode"] == "always-fresh" and approval["cohort"] in COHORTS, "unsupported signed method")
    require(approval["source_run"] != approval["run_id"] and all(UUID(approval[k]).version == 4
            for k in ("run_id", "source_run")), "invalid signed run identity")
    require(approval["source_manifest_sha256"] == index["manifest_sha256"] and all(approval[k] == index[k]
            for k in ("scope_sha256", "release_sha256", "ledger_sha256")), "archive and signed authority differ")
    require(index["ledger_sha256"] == original.LEDGER and index["snapshot_sha256"] == original.SNAPSHOT
            and re.fullmatch(r".+@sha256:[a-f0-9]{64}", approval["image"]), "unregistered dataset or snapshot")
    snapshot = store.json(original.SNAPSHOT, 2 << 20, False)
    require(snapshot["repository"] == original.MODEL and snapshot["revision"] == original.REVISION,
            "wrong frozen model snapshot")
    return approval


def sources(index, store, approval):
    scope = store.json(index["scope_sha256"], 2 << 20)
    manifest = store.json(index["manifest_sha256"], 8 << 20, False)
    release = store.json(index["release_sha256"], 1 << 20, False)
    require(scope["format"] == "foster-lean-scope-v1" and manifest["version"] == 1
            and manifest["ledger_sha256"] == index["ledger_sha256"], "unbound historical dataset")
    require(release["format"] == "foster-lean-rollout-source-v1" and all(release["files"].get(k) == v
            for k, v in RUNTIME.items()), "unsupported historical producer")
    count, split = COHORTS[approval["cohort"]]
    documents = scope["documents"]
    require(len(documents) == len(index["documents"]) == count, "wrong historical cohort size")
    require(len({d["id"] for d in documents}) == len({d["pdf_sha256"] for d in documents})
            == len({d["baseline_sha256"] for d in documents}) == count, "duplicate historical identity")
    members = [row for row in manifest["documents"] if row["split"] == split]
    projected = [{"id": d["id"], "split": split, "size": d["bytes"], "sha256": d["pdf_sha256"]} for d in documents]
    require(members == projected and all(d["split"] == split and DOC.fullmatch(d["id"]) and d["lineage"] is None
            for d in documents), "changed historical membership, order or reuse")
    if split == "test":
        require(index["manifest_sha256"] == original.MANIFEST and index["comparator_release_sha256"] is None,
                "unregistered candidate dataset or focused comparator")
    return documents, release["files"]["lean-fields/release.json"]


def get_value(extraction, field):
    value = extraction
    for key in field.split("."):
        value = value[key]
    return value


def changed_fields(prior, revised, fields):
    validate_mask(prior, revised, "lean" if fields == JOINT else "focused")
    return [k for k in fields if wire(get_value(prior, k)) != wire(get_value(revised, k))]


def extraction_decision(payload, extraction, ledger, schema):
    require(payload["mode"] == "fresh_native", "historical disposition must be freshly generated")
    require(fits(extraction, schema, schema["$defs"]), "invalid historical extraction schema")
    require(wire(ledger.flags(extraction)) == wire(payload["flags"]), "historical ledger replay differs")
    verify_fresh(payload["decision"], extraction, payload["flags"])
    return payload["decision"]["disposition"]


def stage(envelope, kind, identity):
    require(set(envelope) == {"format", "identity", "payload"} and envelope["format"] == kind
            and envelope["identity"] == identity, "historical checkpoint or stage mismatch")
    return envelope["payload"]


def row_identity(approval, index, doc):
    return {"run_id": approval["run_id"], "scope_sha256": index["scope_sha256"],
            "approval_sha256": index["approval_sha256"], "release_sha256": index["release_sha256"],
            "image": approval["image"], **{k: doc[k] for k in ("id", "split", "pdf_sha256", "baseline_sha256")}}


def baseline(store, entry, doc, index, ledger, schema):
    prior = store.json(entry["baseline_sha256"], 2 << 20, False)
    expected = {"id": doc["id"], "split": doc["split"], "pdf_sha256": doc["pdf_sha256"], "status": "accepted",
                "model": original.MODEL, "revision": original.REVISION, "ledger_sha256": original.LEDGER,
                "manifest_sha256": index["manifest_sha256"]}
    require(all(prior.get(k) == v for k, v in expected.items()), "historical baseline mismatch")
    pages = prior.get("pages")
    require(prior.get("disposition") in ("pay", "not_pay") and type(prior.get("generation", {}).get("calls")) is int
            and prior["generation"]["calls"] >= 2 and isinstance(pages, list) and 1 <= len(pages) <= 10
            and all(p.get("source") == "ocr" and p.get("page") == i for i, p in enumerate(pages, 1)), "invalid original checkpoint")
    original_fields = prior["extraction"]
    require(fits(original_fields, schema, schema["$defs"]), "invalid historical baseline schema")
    require(wire(ledger.flags(original_fields)) == wire(prior["lookup"]), "original ledger replay differs")
    return original_fields


def validate_row(doc, entry, ctx, ledger, schema):
    store, index, approval, lean_release = ctx
    require(set(entry) == {"id", "baseline_sha256", "capture_sha256", "infer_sha256", "focused_sha256"}
            and entry["id"] == doc["id"] and entry["baseline_sha256"] == doc["baseline_sha256"], "row authority mismatch")
    original_fields = baseline(store, entry, doc, index, ledger, schema)
    identity = row_identity(approval, index, doc)
    cap = stage(store.json(entry["capture_sha256"], 48 << 20), "foster-lean-capture-v1", identity)
    geo = cap["geometry"]
    require((geo["id"], geo["sha256"]) == (doc["id"], doc["pdf_sha256"]), "capture belongs to another PDF")
    context = {**identity, "capture_sha256": entry["capture_sha256"], "ledger_sha256": original.LEDGER,
               "policy_id": approval["decision_policy"], "reuse_mode": approval["reuse_mode"]}
    payload = stage(store.json(entry["infer_sha256"], 32 << 20), "foster-lean-infer-v1", context)
    fields = payload["fields"]
    field_identity = {"id": doc["id"], "split": doc["split"], "pdf_sha256": doc["pdf_sha256"],
                      "source_checkpoint_sha256": doc["baseline_sha256"], "original_extraction_sha256": fingerprint(original_fields),
                      "geometry_sha256": fingerprint(geo), "lean_release_sha256": lean_release,
                      "broad_release_sha256": BROAD, "focused_source_sha256": FOCUS}
    require(fields["identity"] == field_identity, "field producer or rendered evidence mismatch")
    extraction = fields["extraction"]
    require(set(fields["focus"]["values"]) == set(FOCUSED) and all(
            wire(get_value(extraction, k)) == wire(fields["focus"]["values"][k]) for k in FOCUSED),
            "focused selections disagree with joint fields")
    require(fields["changed"] == payload["changed"] == changed_fields(original_fields, extraction, JOINT), "wrong field delta")
    disposition = extraction_decision(payload, extraction, ledger, schema)
    joint = {"id": doc["id"], "extraction": extraction, "disposition": disposition}
    if index["comparator_release_sha256"] is None:
        require(entry["focused_sha256"] is None, "unexpected focused comparator")
        return joint, None
    return joint, focused_row(store, index, approval, entry, original_fields, identity, fields["focus"], ledger, schema)


def focused_row(store, index, approval, entry, prior, identity, focus, ledger, schema):
    release = index["comparator_release_sha256"]
    require(approval["cohort"] == "confirmation37" and HEX.fullmatch(release), "unregistered focused comparator")
    context = {**identity, "cohort": approval["cohort"], "capture_sha256": entry["capture_sha256"],
               "lean_infer_sha256": entry["infer_sha256"], "focused_evidence_sha256": fingerprint(focus),
               "comparator_release_sha256": release, "comparator_image": approval["image"],
               "focused_source_sha256": FOCUS, "policy_id": approval["decision_policy"], "ledger_sha256": original.LEDGER}
    payload = stage(store.json(entry["focused_sha256"], 2 << 20), "foster-focused-comparator-v1", context)
    extraction = payload["extraction"]
    changed_fields(prior, extraction, FOCUSED)
    require(set(focus["values"]) == set(FOCUSED) and all(wire(focus["values"][k]) == wire(get_value(extraction, k))
            for k in FOCUSED), "wrong paired focused extraction")
    disposition = extraction_decision(payload, extraction, ledger, schema)
    return {"id": entry["id"], "extraction": extraction, "disposition": disposition}


def csv_bytes(rows):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, ("id", "extraction", "disposition"), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({**row, "extraction": wire(row["extraction"]).decode("utf-8")})
    return output.getvalue().encode("utf-8")


def replay(args, work):
    index = parse(checked(args.index, args.index_sha256, 2 << 20))
    expected_keys = {"format", "approval_sha256", "scope_sha256", "manifest_sha256", "release_sha256", "ledger_sha256",
                     "snapshot_sha256", "joint_sha256", "public_key_sha256", "signature_sha256", "comparator_release_sha256", "documents"}
    require(set(index) == expected_keys and index["format"] == "foster-candidate-archive-index-v1", "invalid authority index")
    store = Objects(args.objects)
    approval = authority(index, store, args.signer_sha256)
    docs, lean_release = sources(index, store, approval)
    joint_raw = store.json(index["joint_sha256"], 64 << 20)
    keys = ("format", "run_id", "cohort", "scope_sha256", "approval_sha256", "release_sha256", "decision_policy")
    expected = ("foster-lean-joint-v1", approval["run_id"], approval["cohort"], index["scope_sha256"],
                index["approval_sha256"], index["release_sha256"], approval["decision_policy"])
    require(tuple(joint_raw[k] for k in keys) == expected and len(joint_raw["rows"]) == len(joint_raw["receipts"])
            == len(docs), "joint materialization differs from signed scope")
    schema = parse(checked(args.schema, original.SCHEMA, 1 << 20))
    ledger = verified_ledger(args.ledger, original.LEDGER, work)
    joint, focused = [], []
    for doc, ref, frozen, rec in zip(docs, index["documents"], joint_raw["rows"], joint_raw["receipts"], strict=True):
        require(rec == {"id": doc["id"], "sha256": ref["infer_sha256"]}, "joint receipt differs from archive authority")
        row, pair = validate_row(doc, ref, (store, index, approval, lean_release), ledger, schema)
        require(wire(row) == wire(frozen), "joint prediction disagrees with the archived native decision")
        joint.append(row)
        if pair is not None:
            focused.append(pair)
    if approval["cohort"] == "candidate200":
        require(args.template is not None, "candidate200 requires official blank template")
        blank = csv_table(checked(args.template, original.TEMPLATE, 8 << 20))
        require([r["id"] for r in blank] == [d["id"] for d in docs] and all(
                r["extraction"] == r["disposition"] == "" for r in blank), "wrong official template or order")
    output = csv_bytes(joint)
    require(args.reference_sha256 is None or sha(output) == args.reference_sha256, "reference CSV mismatch")
    require((args.focused_output is not None) == bool(focused), "paired output must match the attested archive")
    return output, csv_bytes(focused) if focused else None


def publish(paths, data):
    with ExitStack() as stack:
        staged = []
        for path, content in zip(paths, data):
            directory = Path(stack.enter_context(TemporaryDirectory(dir=path.parent)))
            source = directory / "result.csv"
            with open(source, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as stream:
                stream.write(content)
            staged.append((source, path))
        linked = []
        try:
            for source, target in staged:
                os.link(source, target)
                linked.append((source, target))
        except OSError:
            for source, target in linked:
                if target.exists() and not target.is_symlink() and os.path.samestat(source.stat(), target.stat()):
                    target.unlink()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("index", "objects", "ledger", "schema", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("index-sha256", "signer-sha256"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--template", type=Path)
    parser.add_argument("--focused-output", type=Path)
    parser.add_argument("--reference-sha256")
    args = parser.parse_args()
    paths = [p for p in (args.output, args.focused_output) if p is not None]
    require(len(set(p.resolve() for p in paths)) == len(paths) and not any(os.path.lexists(p) for p in paths),
            "output must be a new distinct file")
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        data = replay(args, Path(tmp))
    publish(paths, data)
    print("Verified archived predictions", sha(data[0]))


if __name__ == "__main__":
    main()
