"""Replay the frozen UID/IBAN challenger from its accepted baseline checkpoints."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shlex
import sys
import tempfile
from threading import Thread
import uuid

HERE = Path(__file__).resolve().parent
AUDIT_SHA = "64ce8f62325d26f1b479789e50f5ea158a4d3d00276548814eec44a91805f26a"
if hashlib.sha256((HERE / "reconstruct.py").read_bytes()).hexdigest() != AUDIT_SHA:
    raise RuntimeError("The original archive verifier has a different digest.")
sys.path.insert(0, str(HERE))
import reconstruct as audit

RUNTIME = "f8868980172fea3867c943e221a28251f713bca2a648516bcfdd2340e2eac05f"
IMAGE_DIGEST = "cff8889fef6986a96ed040b6efafd3baf8fcd5f6d63573221637d98e25c4b85c"
BASELINE_CSV = "f8a492c2f47242de2ac5f0f14aa0c79feed979c27b7de46cd8862e34a6410d17"
FIELDS = ("issuer.uid", "payment.iban")
SHARDS = 18
MOUNT = Path("/replay")
ITEM = {"id", "split", "pdf_sha256", "source_checkpoint_sha256"}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def projected_line(row):
    audit.check(isinstance(row["extraction"], dict) and row["disposition"] in ("pay", "not_pay"),
                "invalid focused prediction")
    return audit.csv_line((row["id"], canonical(row["extraction"]).decode("utf-8"), row["disposition"]))


def select_positions(total, positions, shard=None):
    if shard is not None:
        audit.check(type(shard) is int and 0 <= shard < SHARDS and not positions, "invalid shard selection")
        return list(range(shard, total, SHARDS))
    audit.check(all(type(p) is int and 0 <= p < total for p in positions)
                and len(set(positions)) == len(positions), "invalid or repeated position")
    return sorted(positions) if positions else list(range(total))


def align(plan, original_map, docs):
    image = plan["image"]
    audit.check(isinstance(image, str) and
                re.fullmatch(r"[a-z0-9][a-z0-9.:-]*/[a-z0-9._/-]+@sha256:" + IMAGE_DIGEST, image)
                and plan["phase"] == "focused_candidate" and tuple(plan["fields"]) == FIELDS
                and plan["ledger_sha256"] == audit.LEDGER and plan["manifest_sha256"] == audit.MANIFEST
                and plan["bindings"]["runtime_source_sha256"] == RUNTIME and plan["shards"] == SHARDS,
                "focused method, runtime or input pins differ")
    cases, items = original_map["cases"], plan["documents"]
    audit.check(len(docs) == len(cases) == len(items) == sum(audit.TOTAL.values())
                and len({doc["id"] for doc in docs}) == len(docs)
                and all(sum(doc["split"] == split for doc in docs) == count for split, count in audit.TOTAL.items()),
                "incomplete or repeated source cases")
    for n, (doc, case, item) in enumerate(zip(docs, cases, items)):
        audit.check(set(item) == ITEM and case["position"] == n and case["id"] == doc["id"] == item["id"]
                    and case["split"] == doc["split"] == item["split"]
                    and case["pdf_sha256"] == doc["sha256"] == item["pdf_sha256"]
                    and isinstance(item["source_checkpoint_sha256"], str)
                    and audit.DIGEST.fullmatch(item["source_checkpoint_sha256"])
                    and case["checkpoint_sha256"] == item["source_checkpoint_sha256"],
                    "focused source checkpoint or document binding differs")


def checked(raw, expected):
    audit.check(isinstance(expected, str) and audit.DIGEST.fullmatch(expected)
                and audit.sha(raw) == expected, "input digest differs")
    return raw


def load_bindings(plan_raw, plan_sha, map_raw, map_sha, manifest):
    plan = audit.parse(checked(plan_raw, plan_sha))
    mapping = audit.parse(checked(map_raw, map_sha))
    docs = audit.documents(manifest)
    audit.check(canonical(plan) == plan_raw and plan["version"] == mapping["version"] == 1
                and mapping["candidate_sha256"] == BASELINE_CSV, "unrecognized focused plan or original archive")
    align(plan, mapping, docs)
    return plan, docs


def csv_rows(raw):
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    audit.check(tuple(reader.fieldnames or ()) == audit.COLUMNS, "unexpected CSV header")
    return list(reader)


def template_order(raw, docs):
    rows = csv_rows(checked(raw, audit.TEMPLATE))
    order = [r["id"] for r in rows]
    audit.check(len(set(order)) == len(order) == sum(d["split"] == "test" for d in docs)
                and set(order) == {d["id"] for d in docs if d["split"] == "test"}
                and all(set(r) == set(audit.COLUMNS) and r["extraction"] == r["disposition"] == "" for r in rows),
                "organizer test order differs")
    return order


def compare_bytes(reference, expected_sha, order, fresh):
    rows = csv_rows(checked(reference, expected_sha))
    audit.check([r["id"] for r in rows] == order and len(set(order)) == len(order)
                and set(fresh) <= set(order), "reference case coverage differs")
    exact, lines = 0, []
    for row in rows:
        audit.check(set(row) == set(audit.COLUMNS), "unexpected reference columns")
        line = projected_line({**row, "extraction": audit.parse(row["extraction"])})
        lines.append(line)
        exact += line == fresh.get(row["id"])
    audit.check(audit.csv_line(audit.COLUMNS) + b"".join(lines) == reference,
                "reference differs from the focused physical CSV encoding")
    return {"selected_test": len(fresh), "test_exact": exact, "test_total": len(order),
            "reference_sha256": expected_sha}


def mount(src, dest, writable=False):
    audit.check(src.exists() and all(c not in str(src) for c in ',\r\n"'), "unsupported mount source")
    return ["--mount", f"type=bind,src={src},dst={dest}" + ("" if writable else ",readonly")]


def workspace(path):
    return audit.scoped(Path.cwd().resolve(strict=True), path)


def commands(args):
    seal, data, planfile, weights, out = map(workspace, (args.seal, args.dataset, args.plan, args.snapshot, args.output))
    audit.check(out.is_dir() and weights.is_dir() and all(not out.is_relative_to(p) and not p.is_relative_to(out)
                for p in (seal, data, planfile, weights, HERE)), "inputs and private output must be separate")
    mapfile = workspace(seal / "case-map.json")
    manifest = workspace(seal / "objects" / audit.MANIFEST)
    plan, docs = load_bindings(planfile.read_bytes(), args.plan_sha256, mapfile.read_bytes(), args.map_sha256,
                               manifest.read_bytes())
    selected = select_positions(len(docs), args.position, args.shard)
    cmd = ["docker", "run", "--rm", "--pull=never", "--network=none", "--platform=linux/amd64",
           "--gpus", "device=0", "--cpus=8", "--memory=56g", "--read-only", "--cap-drop=ALL",
           "--security-opt=no-new-privileges", "--user", f"{os.getuid()}:{os.getgid()}",
           "--tmpfs", "/tmp:rw,exec,nosuid,nodev,size=4g", "--env", "HOME=/tmp", "--env", "HF_HOME=/tmp/hf",
           "--env", "HF_HUB_OFFLINE=1"]
    for src, name in ((Path(__file__).resolve(), "replay_focused.py"), (HERE / "reconstruct.py", "reconstruct.py"),
                      (mapfile, "map.json"), (manifest, "manifest.json"), (planfile, "plan.json"), (weights, "weights"),
                      (workspace(data / "submission.csv"), "template.csv"),
                      (workspace(data / "elsinore.sqlite"), "ledger.sqlite")):
        cmd += mount(src, MOUNT / name)
    for n in selected:
        item = plan["documents"][n]
        checkpoint = workspace(seal / "objects" / item["source_checkpoint_sha256"])
        pdf = workspace(data / item["split"] / (item["id"] + ".pdf"))
        cmd += mount(checkpoint, MOUNT / f"original-{n}.json") + mount(pdf, MOUNT / f"invoice-{n}.pdf")
    cmd += mount(out, MOUNT / "out", writable=True)
    cmd += ["--entrypoint", "python3", plan["image"], "-I", "-B", "/replay/replay_focused.py", "run",
            "--plan-sha256", args.plan_sha256, "--map-sha256", args.map_sha256]
    for n in selected:
        cmd += ["--position", str(n)]
    print(shlex.join(cmd))


def load_runtime():
    sys.path[:0] = ["/opt/combined", "/opt/foster", "/opt/foster/offline", "/opt/foster/service", "/opt/selfhost"]
    import combined_run as native
    folder = Path(native.__file__).resolve(strict=True).parent
    audit.check(folder == Path("/opt/combined") and native.source_digest(folder) == RUNTIME
                and tuple(native.FIELDS) == FIELDS and native.SNAPSHOT_SHA == audit.SNAPSHOT
                and native.LEDGER_SHA == audit.LEDGER, "installed inference source changed")
    return native


def run(args):
    native = load_runtime()
    plan, docs = load_bindings((MOUNT / "plan.json").read_bytes(), args.plan_sha256, (MOUNT / "map.json").read_bytes(),
                               args.map_sha256, (MOUNT / "manifest.json").read_bytes())
    indices = select_positions(len(docs), args.position)
    order = template_order((MOUNT / "template.csv").read_bytes(), docs)
    ledger_path = MOUNT / "ledger.sqlite"
    checked(ledger_path.read_bytes(), audit.LEDGER)
    ledger = native.Ledger(ledger_path)
    out = MOUNT / "out" / "focused-native"
    out.mkdir(mode=0o700)
    stamp = {"version": 1, "method": "focused_candidate", "run_id": str(uuid.uuid4()),
             "plan_sha256": args.plan_sha256, "map_sha256": args.map_sha256, "runtime_sha256": RUNTIME,
             "image": plan["image"], "model": audit.MODEL, "revision": audit.REVISION, "ledger_sha256": audit.LEDGER,
             "snapshot_sha256": audit.SNAPSHOT, "started_utc": datetime.now(timezone.utc).isoformat()}
    weights = MOUNT / "weights"
    audit.check(all(p.is_file() and not p.is_symlink() for p in weights.iterdir()), "invalid snapshot file")
    native_model = native.NativeModel(weights, already_verified=False)
    expected = {"model": audit.MODEL, "revision": audit.REVISION, "manifest_sha256": audit.SNAPSHOT,
                "device": "Tesla T4", "quantization": "NF4-double", "dtype": "float32"}
    audit.check(all(native_model.metadata.get(k) == v for k, v in expected.items()), "native T4 profile differs")
    records, test_lines = [], {}
    with native.make_batch_server(native_model) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            model = native.RecoveringApertus(native.BatchApertus(server, audit.MODEL), native_model)
            for n in indices:
                item = plan["documents"][n]
                raw = checked((MOUNT / f"original-{n}.json").read_bytes(), item["source_checkpoint_sha256"])
                before = audit.parse(raw)
                audit.verify_row(before, docs[n])
                audit.check(native.validate_extraction(before["extraction"]) == before["extraction"]
                            and canonical(ledger.flags(before["extraction"])) == canonical(before["lookup"]),
                            "original extraction or ledger replay differs")
                pdf = MOUNT / f"invoice-{n}.pdf"
                audit.check(pdf.stat().st_size == docs[n]["size"] <= native.MAX_PDF_BYTES, "PDF size differs")
                checked(pdf.read_bytes(), item["pdf_sha256"])
                with tempfile.TemporaryDirectory() as scratch:
                    row = native.predict_one(item, before["extraction"], pdf, Path(scratch), FIELDS, ledger, model)
                record = canonical({"run_id": stamp["run_id"], "document": row, "lookup": ledger.flags(row["extraction"])})
                audit.store_once(out, out / f"{n}.json", record)
                records.append({"position": n, "sha256": audit.sha(record)})
                if item["split"] == "test":
                    test_lines[item["id"]] = projected_line(row)
        finally:
            if not server.request_gate.poisoned:
                server.shutdown()
                thread.join()
    if set(test_lines) == set(order):
        raw = audit.csv_line(audit.COLUMNS) + b"".join(test_lines[k] for k in order)
        audit.store_once(out, out / "replayed.csv", raw)
        stamp["replayed_csv_sha256"] = audit.sha(raw)
    report = canonical({**stamp, "finished_utc": datetime.now(timezone.utc).isoformat(), "profile": expected,
                        "rows": records, "positions": indices})
    audit.store_once(out, out / "complete.json", report)
    return {"accepted": len(indices), "test": len(test_lines), "completion_sha256": audit.sha(report)}


def compare(args):
    root = Path.cwd().resolve(strict=True)
    planfile, seal, data = map(workspace, (args.plan, args.seal, args.dataset))
    plan, docs = load_bindings(planfile.read_bytes(), args.plan_sha256, audit.read(root, seal / "case-map.json"),
                               args.map_sha256, audit.source_object(root, seal, audit.MANIFEST))
    order = template_order(audit.read(root, data / "submission.csv"), docs)
    fresh, positions, runs = {}, set(), set()
    for path, expected in args.run:
        folder = workspace(Path(path))
        receipt = audit.parse(checked(audit.read(root, folder / "complete.json"), expected))
        audit.check(receipt["version"] == 1 and receipt["method"] == "focused_candidate", "invalid replay method")
        audit.check(receipt["plan_sha256"] == args.plan_sha256 and receipt["map_sha256"] == args.map_sha256
                    and receipt["runtime_sha256"] == RUNTIME and receipt["image"] == plan["image"]
                    and receipt["snapshot_sha256"] == audit.SNAPSHOT and receipt["ledger_sha256"] == audit.LEDGER
                    and receipt["model"] == audit.MODEL and receipt["revision"] == audit.REVISION
                    and receipt["profile"] == {"model": audit.MODEL, "revision": audit.REVISION,
                        "manifest_sha256": audit.SNAPSHOT, "device": "Tesla T4", "quantization": "NF4-double",
                        "dtype": "float32"} and receipt["run_id"] not in runs, "wrong run identity")
        runs.add(receipt["run_id"])
        indices = [r["position"] for r in receipt["rows"]]
        audit.check(indices and select_positions(len(docs), indices) == receipt["positions"] == indices
                    and not positions.intersection(indices), "overlapping or incomplete replay receipts")
        positions.update(indices)
        run_lines = {}
        for entry in receipt["rows"]:
            n = entry["position"]
            data_raw = checked(audit.read(root, folder / f"{n}.json"), entry["sha256"])
            packet = audit.parse(data_raw)
            row, item = packet["document"], plan["documents"][n]
            decision = row["decision"]
            digest = lambda value: audit.sha(canonical(value))
            audit.check(packet["run_id"] == receipt["run_id"] and all(row.get(k) == v for k, v in item.items())
                        and row["status"] == "accepted" and decision["method"] == "fresh_native_ledger_disposition"
                        and decision["model"] == audit.MODEL and decision["revision"] == audit.REVISION
                        and decision["flags_sha256"] == row["flags_sha256"] == digest(packet["lookup"])
                        and decision["extraction_sha256"] == digest(row["extraction"])
                        and decision["disposition_sha256"] == digest(row["disposition"])
                        and 0 < decision["generation"]["calls"] <= row["generation"]["calls"],
                        "missing or unbound native receipt")
            if item["split"] == "test":
                run_lines[item["id"]] = projected_line(row)
        saved_csv = audit.scoped(root, folder / "replayed.csv")
        if set(run_lines) == set(order):
            expected_csv = audit.csv_line(audit.COLUMNS) + b"".join(run_lines[k] for k in order)
            saved = checked(audit.read(root, saved_csv), receipt.get("replayed_csv_sha256"))
            audit.check(saved == expected_csv, "saved CSV differs from its native row receipts")
        else:
            audit.check("replayed_csv_sha256" not in receipt and not saved_csv.exists(),
                        "partial run contains an unexpected complete CSV")
        fresh.update(run_lines)
    audit.check(bool(fresh), "at least one replayed test prediction is required")
    result = compare_bytes(audit.read(root, workspace(args.reference)), args.reference_sha256, order, fresh)
    if len(fresh) == len(order):
        candidate = audit.csv_line(audit.COLUMNS) + b"".join(fresh[k] for k in order)
        result["replayed_csv_sha256"] = audit.sha(candidate)
        result["whole_csv_exact"] = result["replayed_csv_sha256"] == args.reference_sha256
    result["selected_train"] = len(positions) - len(fresh)
    print(json.dumps(result, sort_keys=True))
    return 0 if result["selected_test"] == result["test_exact"] else 3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    for action in ("commands", "run", "compare"):
        arg = subs.add_parser(action)
        arg.add_argument("--plan-sha256", required=True)
        arg.add_argument("--map-sha256", required=True)
        if action in ("commands", "compare"):
            for name in ("plan", "seal", "dataset"):
                arg.add_argument("--" + name, type=Path, required=True)
        if action in ("commands", "run"):
            arg.add_argument("--position", type=int, action="append", default=[])
        if action == "commands":
            arg.add_argument("--shard", type=int)
            arg.add_argument("--snapshot", type=Path, required=True)
            arg.add_argument("--output", type=Path, required=True)
        if action == "compare":
            arg.add_argument("--run", nargs=2, action="append", required=True, metavar=("RECEIPT_DIR", "SHA256"))
            arg.add_argument("--reference", type=Path, required=True)
            arg.add_argument("--reference-sha256", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if args.action == "commands":
        commands(args)
    elif args.action == "compare":
        return compare(args)
    else:
        with open(os.devnull, "w") as quiet, redirect_stdout(quiet), redirect_stderr(quiet):
            result = run(args)
        print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        sys.exit(str(error) if isinstance(error, audit.AuditError) else "Focused replay failed (" + type(error).__name__ + ").")
