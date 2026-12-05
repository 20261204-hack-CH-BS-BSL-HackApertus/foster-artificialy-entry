"""Prepare private offline Docker runs that reproduce the generating worker for each selected position."""
import argparse
import hashlib
import json
import os
import re
import shlex
import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reconstruct as audit

MOUNT = Path("/audit")
APP = Path("/opt/foster")
PREFIX = "local-replay"
REF = re.compile(r"[a-z0-9.]+/[a-z0-9./_-]+@sha256:[a-f0-9]{64}")


def checked_file(path, expected):
    audit.check(path.is_file(), "missing mounted input")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    audit.check(digest.hexdigest() == expected, "input or installed source hash mismatch")


def inputs(mapping, profiles_raw, manifest, pin):
    audit.check(audit.sha(mapping) == pin, "trusted private case-map digest differs")
    bound = audit.parse(mapping)
    audit.check(bound["version"] == 1 and audit.sha(profiles_raw) == bound["profiles_sha256"],
                "sealed image profiles differ")
    profiles, docs = audit.parse(profiles_raw), audit.documents(manifest)
    cases = bound["cases"]
    audit.check(len(cases) == len(docs), "wrong case coverage")
    for position, (case, doc) in enumerate(zip(cases, docs)):
        profile = profiles["images"][case["image_sha256"]]
        audit.check(case["position"] == position and case["id"] == doc["id"] and case["split"] == doc["split"]
                    and case["pdf_sha256"] == doc["sha256"] and case["pdf_bytes"] == doc["size"]
                    and case["ledger_sha256"] == audit.LEDGER and case["schema_sha256"] == audit.SCHEMA
                    and case["manifest_sha256"] == audit.MANIFEST and case["snapshot_manifest_sha256"] == audit.SNAPSHOT
                    and case["source_profile_sha256"] == audit.sha(audit.canonical(profile))
                    and REF.fullmatch(profile["image"]) and profile["image"].endswith("@" + case["image_sha256"]),
                    "case provenance differs")
    return bound, profiles, docs


def select(cases, positions):
    wanted = set(positions)
    audit.check(len(wanted) == len(positions) and all(0 <= p < len(cases) for p in wanted),
                "nonunique or out-of-range manifest positions")
    return [c for c in cases if not wanted or c["position"] in wanted]


def mount(src, dest, *, writable=False):
    audit.check(src.exists() and "," not in str(src) and "\n" not in str(src), "unsupported bind source")
    value = f"type=bind,src={src},dst={dest}" + ("" if writable else ",readonly")
    return ["--mount", value]


def host_inputs(args):
    root = Path.cwd().resolve(strict=True)
    seal = audit.scoped(root, args.seal)
    out = audit.scoped(root, args.output)
    audit.check(out.is_dir() and not out.is_relative_to(seal) and not seal.is_relative_to(out), "separate output required")
    raw = audit.read(root, seal / "case-map.json")
    audit.check(audit.sha(raw) == args.map_sha256, "wrong trusted case-map hash")
    source = audit.parse(raw)["profiles_sha256"]
    objects = seal / "objects"
    bound, profiles, docs = inputs(raw, audit.source_object(root, seal, source),
                                   audit.source_object(root, seal, audit.MANIFEST), args.map_sha256)
    return root, seal, out, bound, profiles, docs


def commands(args):
    root, seal, out, bound, profiles, docs = host_inputs(args)
    selected = select(bound["cases"], args.position)
    data, weights = [audit.scoped(root, path) for path in (args.dataset, args.snapshot)]
    audit.check(weights.is_dir() and all(not out.is_relative_to(p) and not p.is_relative_to(out)
                for p in (weights, data)), "keep inputs and outputs separate")
    common = ["docker", "run", "--rm", "--pull=never", "--platform=linux/amd64", "--gpus", "device=0",
              "--cpus=8", "--memory=56g", "--network=none", "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
              "--user", f"{os.getuid()}:{os.getgid()}", "--tmpfs", "/tmp:rw,exec,nosuid,nodev,size=4g",
              "--env", "HOME=/tmp", "--env", "HF_HOME=/tmp/hf", "--env", "HF_HUB_OFFLINE=1"]
    for name in ("rerun_native.py", "reconstruct.py"):
        common += mount(Path(__file__).resolve().parent / name, MOUNT / name)
    for name, src in (("map.json", seal / "case-map.json"), ("profiles.json", seal / "objects" / bound["profiles_sha256"]),
                      ("manifest.json", seal / "objects" / audit.MANIFEST), ("weights", weights),
                      ("ledger", audit.scoped(root, data / "elsinore.sqlite")),
                      ("schema", audit.scoped(root, data / "extraction.schema.json"))):
        common += mount(src, MOUNT / name)
    common += mount(out, MOUNT / "out", writable=True)
    for digest in sorted({c["image_sha256"] for c in selected}):
        image_ref = profiles["images"][digest]["image"]
        group = [c for c in selected if c["image_sha256"] == digest]
        cmd = common.copy()
        for case in group:
            pdf = audit.scoped(root, data / case["split"] / (case["id"] + ".pdf"))
            cmd += mount(pdf, MOUNT / f"invoice-{case['position']}.pdf")
        cmd += ["--entrypoint", "python3", image_ref, "-I", "-B", "/audit/rerun_native.py",
                "run", "--map-sha256", args.map_sha256, "--image", image_ref]
        for case in group:
            cmd += ["--position", str(case["position"])]
        print(shlex.join(cmd))


class LocalBlob:
    def __init__(self, path, batch, output=False):
        self.path, self.batch, self.output = path, batch, output

    def get_blob_properties(self):
        if not self.path.exists():
            raise self.batch.ResourceNotFoundError("fresh local checkpoint")
        data = self.path.read_bytes()
        return SimpleNamespace(size=len(data), etag=audit.sha(data))

    def download_blob(self, *, etag, match_condition):
        data = self.path.read_bytes()
        audit.check(match_condition == self.batch.MatchConditions.IfNotModified and audit.sha(data) == etag,
                    "mounted input changed")
        return SimpleNamespace(readall=lambda: data)

    def upload_blob(self, data, *, content_settings, overwrite, **conditions):
        audit.check(self.output and overwrite is False and not conditions, "checkpoint overwrite denied")
        with self.path.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())


class Status:
    def upload_blob(self, data, *, overwrite, content_settings):
        audit.check(overwrite is True and isinstance(audit.parse(data)["state"], str), "invalid status event")


class LocalInputs:
    def __init__(self, group, destination, batch):
        self.paths = {PREFIX + "/manifest.json": LocalBlob(MOUNT / "manifest.json", batch),
                      PREFIX + "/inputs/ledger.sqlite": LocalBlob(MOUNT / "ledger", batch),
                      PREFIX + "/status/0.json": Status()}
        for case in group:
            key = case["split"] + "/" + case["id"]
            p = case["position"]
            self.paths[PREFIX + "/inputs/" + key + ".pdf"] = LocalBlob(MOUNT / f"invoice-{p}.pdf", batch)
            self.paths[PREFIX + "/rows/" + key + ".json"] = LocalBlob(destination / f"{p}.json", batch, True)

    def get_blob_client(self, name):
        audit.check(name in self.paths, "unmapped replay input")
        return self.paths[name]


def run(args):
    artifacts = [(MOUNT / name).read_bytes() for name in ("map.json", "profiles.json", "manifest.json")]
    bound, profiles, docs = inputs(*artifacts, args.map_sha256)
    group = select(bound["cases"], args.position)
    audit.check(args.position and all(profiles["images"][c["image_sha256"]]["image"] == args.image for c in group),
                "case belongs to another image")
    digest = group[0]["image_sha256"]
    image = profiles["images"][digest]
    for inventory in (image["sources"], profiles["common_runtime"]["sources"]):
        for name, expected in inventory.items():
            if name.endswith(".py"):
                checked_file(APP / name, expected)
    checked_file(Path("/opt/selfhost/job.py"), profiles["common_runtime"]["selfhost_build_context_job_py_sha256"])
    checkpoint = Path("/opt/selfhost/checkpoint.json")
    checked_file(checkpoint, audit.SNAPSHOT)
    expected_snapshot = audit.parse(checkpoint.read_bytes())
    weights = MOUNT / "weights"
    audit.check(expected_snapshot["files"] == profiles["model"]["files"] and len(expected_snapshot["files"]) == 14
                and {p.name for p in weights.iterdir()} == set(expected_snapshot["files"]), "snapshot inventory differs")
    for name, spec in expected_snapshot["files"].items():
        path = weights / name
        audit.check(path.resolve() == path and path.stat().st_size == spec["size"], "snapshot path or size differs")
        checked_file(path, spec["sha256"])
    checked_file(MOUNT / "ledger", audit.LEDGER)
    checked_file(MOUNT / "schema", audit.SCHEMA)
    for case in group:
        checked_file(MOUNT / f"invoice-{case['position']}.pdf", case["pdf_sha256"])
    root = MOUNT / "out" / digest.removeprefix("sha256:")
    root.mkdir(mode=0o700)
    sys.path.insert(0, str(APP))
    import batch

    read_manifest = batch.read_manifest
    original_process = batch.process
    selected_docs = [docs[c["position"]] for c in group]
    attempts = {c["id"]: c["accepted_attempt"] for c in group}

    def selection(raw):
        original = read_manifest(raw)
        audit.check(audit.sha(raw) == audit.MANIFEST and original["documents"] == docs, "batch manifest changed")
        return {**original, "documents": selected_docs}

    def from_mount(_container, expected_prefix, checkpoint_data, directory, _cleanup):
        audit.check(checkpoint_data == expected_snapshot and expected_prefix == model_prefix, "model scope differs")
        for name in expected_snapshot["files"]:
            (directory / name).symlink_to(weights / name)

    def original_attempt(doc, identity, container, prefix, ledger, client, native, work):
        metadata_file = root / "runtime.json"
        if not metadata_file.exists():
            import torch
            metadata = {k: native.metadata[k] for k in
                        ("model", "revision", "manifest_sha256", "context_tokens", "device", "dtype", "quantization", "decoding")}
            metadata.update(image=image["image"], torch=str(torch.__version__), cuda_runtime=str(torch.version.cuda),
                            device_capability=list(torch.cuda.get_device_capability(0)), map_sha256=args.map_sha256,
                            started_utc=batch.now())
            with metadata_file.open("xb") as target:
                target.write(audit.canonical(metadata))
        os.environ["FOSTER_ATTEMPT"] = str(attempts[doc["id"]])
        return original_process(doc, identity, container, prefix, ledger, client, native, work)

    model_prefix = f"selfhost/models/{batch.MODEL_ID}/{batch.REVISION}"
    os.environ.update(MODEL_PREFIX=model_prefix, FOSTER_MANIFEST_SHA256=audit.MANIFEST,
                      FOSTER_WORKER_IMAGE_SHA256=digest)
    batch.read_manifest, batch.fetch_snapshot, batch.process = selection, from_mount, original_attempt
    code = batch.execute(LocalInputs(group, root, batch), PREFIX, 0, 1)
    if code == 75:
        os._exit(code)
    return code


def utc(value):
    audit.check(isinstance(value, str), "missing runtime or checkpoint timestamp")
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise audit.AuditError("invalid runtime or checkpoint timestamp") from None
    audit.check(stamp.utcoffset() == timedelta(0), "runtime and checkpoint timestamps must be UTC")
    return stamp


def runtime_receipt(root, directory, image, map_sha256, model):
    path = audit.scoped(root, directory / "runtime.json")
    audit.check(path.is_file() and 0 < path.stat().st_size <= 16_384, "missing or invalid native runtime receipt")
    raw = audit.read(root, path)
    receipt = audit.parse(raw)
    expected = {"image": image["image"], "map_sha256": map_sha256, "model": audit.MODEL, "revision": audit.REVISION,
                "manifest_sha256": audit.SNAPSHOT, "context_tokens": model["inference"]["context_tokens"],
                "quantization": "NF4-double", "decoding": "greedy with first output token constrained to opening JSON brace"}
    audit.check(isinstance(receipt, dict) and all(receipt.get(k) == v for k, v in expected.items()),
                "native runtime receipt identity or inference settings differ")
    capability = receipt.get("device_capability")
    audit.check(isinstance(capability, list) and len(capability) == 2 and all(type(x) is int for x in capability)
                and capability[0] > 0 and capability[1] >= 0 and receipt.get("dtype") in ("float32", "bfloat16")
                and isinstance(receipt.get("device"), str) and bool(receipt["device"].strip())
                and all(isinstance(receipt.get(k), str) and re.fullmatch(r"[0-9]+\.[0-9]+[a-zA-Z0-9.+_-]*", receipt[k])
                        for k in ("torch", "cuda_runtime")), "native runtime device or toolchain information differs")
    return audit.sha(raw), utc(receipt.get("started_utc"))


def compare(args):
    root, seal, out, bound, profiles, docs = host_inputs(args)
    cases = select(bound["cases"], args.position)
    results, test, counts, runtimes = [], {}, Counter(), {}
    for c in cases:
        n, digest = c["position"], c["image_sha256"]
        path = audit.scoped(root, out / digest.removeprefix("sha256:") / f"{n}.json")
        result = {"position": n, "split": c["split"], "image_sha256": digest, "status": "missing"}
        if path.exists():
            raw = audit.read(root, path)
            checkpoint_sha = audit.sha(raw)
            audit.check(checkpoint_sha != c["checkpoint_sha256"], "archived checkpoint supplied as a native rerun")
            image = profiles["images"][digest]
            if digest not in runtimes:
                runtimes[digest] = runtime_receipt(root, path.parent, image, args.map_sha256, profiles["model"])
            runtime_sha, run_started = runtimes[digest]
            row = audit.parse(raw)
            audit.check(row.get("id") == c["id"] and row.get("split") == c["split"]
                        and row.get("pdf_sha256") == c["pdf_sha256"] and row.get("manifest_sha256") == audit.MANIFEST
                        and row.get("model") == audit.MODEL and row.get("revision") == audit.REVISION
                        and row.get("ledger_sha256") == audit.LEDGER,
                        "fresh checkpoint identity differs")
            audit.check(run_started <= utc(row.get("started_utc")) <= utc(row.get("finished_utc")),
                        "checkpoint predates or falls outside the recorded native run")
            result.update(status=row["status"], replay_checkpoint_sha256=checkpoint_sha, runtime_sha256=runtime_sha)
            if row["status"] == "accepted":
                audit.verify_row(row, docs[n])
                audit.check(row.get("decoder") == image["decoder"] and
                            (("worker_digest" not in row and "shard_attempt" not in row) if image["revision"] == "baseline"
                             else row.get("worker_digest") == digest and row.get("shard_attempt") == c["accepted_attempt"]),
                            "fresh checkpoint has incorrect worker provenance")
                line, projected = audit.projection(row)
                result.update(extraction_match=projected["extraction_utf8_sha256"] == c["prediction"]["extraction_utf8_sha256"],
                              disposition_match=projected["disposition_utf8_sha256"] == c["prediction"]["disposition_utf8_sha256"],
                              csv_record_match=projected["csv_record_utf8_lf_sha256"] == c["prediction"]["csv_record_utf8_lf_sha256"])
                if c["split"] == "test":
                    test[c["template_position"]] = line
        counts[result["status"]] += 1
        results.append(result)
    coverage = {"selected": len(cases), "status_counts": dict(counts),
                "matching_csv_records": sum(r.get("csv_record_match", False) for r in results)}
    if set(test) == set(range(audit.TOTAL["test"])):
        csv = audit.csv_line(audit.COLUMNS) + b"".join(test[i] for i in range(audit.TOTAL["test"]))
        audit.store_once(root, out / "replayed.csv", csv)
        coverage.update(replayed_csv_sha256=audit.sha(csv), historical_csv_sha256=bound["candidate_sha256"],
                        historical_csv_exact_match=audit.sha(csv) == bound["candidate_sha256"])
    report = {"map_sha256": args.map_sha256, "coverage": coverage, "per_case": results}
    report_raw = audit.canonical(report)
    audit.store_once(root, out / ("compare-" + audit.sha(report_raw) + ".json"), report_raw)
    print(json.dumps(coverage, sort_keys=True))
    if counts["accepted"] != len(cases):
        return 2
    return 0 if coverage["matching_csv_records"] == len(cases) else 3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for command in ("commands", "run", "compare"):
        sub = subs.add_parser(command)
        sub.add_argument("--map-sha256", required=True)
        sub.add_argument("--position", type=int, action="append", default=[])
        if command in {"commands", "compare"}:
            sub.add_argument("--seal", type=Path, required=True)
            sub.add_argument("--output", type=Path, required=True)
        if command == "commands":
            sub.add_argument("--snapshot", type=Path, required=True)
            sub.add_argument("--dataset", type=Path, required=True)
        if command == "run":
            sub.add_argument("--image", required=True)
    args = parser.parse_args()
    audit.check(audit.DIGEST.fullmatch(args.map_sha256), "invalid trusted map SHA-256")
    os.umask(0o077)
    return {"commands": commands, "run": run, "compare": compare}[args.command](args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        sys.exit(str(exc) if isinstance(exc, audit.AuditError) else "native replay failed: " + type(exc).__name__)
