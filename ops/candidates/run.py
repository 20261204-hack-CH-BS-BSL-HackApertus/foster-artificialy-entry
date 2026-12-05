"""Run one registered native candidate from the sealed original invoice checkpoints."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
ENTRY = HERE.parents[1]
LAYOUT = ENTRY / "ops/experiments/printed-layout"
sys.path[:0] = [str(HERE), str(ENTRY)]
import decision
import focused
from ops.candidates import collect
from ops.reproduction import reconstruct as original

sys.path.insert(0, str(LAYOUT / "native/lean"))
import read_lean
from read_invoice import NativeForward, SOURCES, capture_document, read_baseline


ORIGINAL_CSV_SHA256 = "f8a492c2f47242de2ac5f0f14aa0c79feed979c27b7de46cd8862e34a6410d17"
EXTRA_SOURCES = (
    "ops/candidates/run.py", "ops/candidates/collect.py", "ops/candidates/decision.py",
    "ops/candidates/focused/__init__.py", "ops/reproduction/focused-source/source-inventory.json",
    "ops/experiments/printed-layout/native/read_invoice.py",
    "ops/experiments/printed-layout/native/lean/read_lean.py", "ops/reproduction/reconstruct.py",
    "verify/collect.py", "worker/date_recovery.py", "worker/dates.py", "worker/grounded.py",
    "worker/short_years.py", "offline/runner_client.py", "offline/supplier_uid.py",
    "selfhost/checkpoint.json",
)


def pipeline_fingerprint():
    """Bind the loaded model, extraction, disposition and collection code to this receipt series."""
    paths = set(SOURCES) | set(focused.SOURCES) | set(decision.SOURCE_SHA256) | set(EXTRA_SOURCES)
    paths.update("ops/experiments/printed-layout/native/lean/" + name for name in read_lean.SOURCE_SHA256)
    inventory = {name: original.sha((ENTRY / name).read_bytes()) for name in sorted(paths)}
    return original.sha(collect.wire(inventory))


def open_ballot(native):
    return NativeForward(native)


def _original_input(pdf, raw, item, runtime, execution):
    original.check(set(item) == collect.DOCUMENT_FIELDS and original.DOC.fullmatch(item["id"])
                   and original.sha(pdf) == item["pdf_sha256"] and original.sha(raw) == item["baseline_sha256"],
                   "original PDF or checkpoint differs from the source manifest")
    prior = read_baseline(raw, item["pdf_sha256"])
    row = original.parse(raw)
    original.check(row["id"] == item["id"] and row["split"] == "test"
                   and row["ledger_sha256"] == runtime.ledger_sha256, "original checkpoint identity mismatch")
    if execution == "fresh_native":
        original.check(isinstance(runtime, decision.Runtime) and type(runtime.native) is decision.NativeModel
                       and runtime.model_profile == {"execution": "native_apertus", **decision.MODEL_PROFILE}
                       and runtime.ledger_sha256 == original.LEDGER, "registered native runtime required")
        original.verify_row(row, {"id": item["id"], "sha256": item["pdf_sha256"], "split": "test"})
        original.check(collect.wire(runtime.ledger.flags(prior)) == collect.wire(row["lookup"]),
                       "original checkpoint lookup differs from the sealed ledger")
    else:
        original.check(execution == "synthetic" and runtime.model_profile.get("execution") == "synthetic_fixture",
                       "unknown or mixed execution profile")
    return prior


def process_row(*, pdf_bytes, baseline_raw, item, runtime, workdir, method, source_sha256, execution):
    """Collect printed evidence and make a separate R8 decision for exactly one branch."""
    original.check(method in collect.METHODS and collect.digest_ok(source_sha256), "unknown candidate or source")
    prior = _original_input(pdf_bytes, baseline_raw, item, runtime, execution)
    if method == "lean" and prior["issuer"]["uid"] is not None and prior["payment"]["iban"] is not None:
        identifiers, focus_stats = prior, {"method": "both_already_present", "native_calls": 0}
    else:
        identifiers, focus_stats = focused.select_fields(pdf_bytes, deepcopy(prior), runtime.native, workdir,
                                                         invoice_id=item["id"])
    collect.validate_mask(prior, identifiers, "focused")
    revised = deepcopy(identifiers)
    metrics = {"focused": focus_stats}
    if method == "lean":
        with TemporaryDirectory(dir=workdir, prefix="printed-") as directory:
            geometry = capture_document(pdf_bytes, Path(directory))
        geometry["id"] = item["id"]
        # Both native readers see the original checkpoint. Only their respective fields are merged.
        forward = None

        def ballot(prompt, count):
            nonlocal forward
            if forward is None:
                forward = open_ballot(runtime.native)
            return forward(prompt, count)

        geometry_only, audit = read_lean.select_document(geometry, prior, ballot)
        for key in ("number", "issued_on"):
            revised[key] = geometry_only[key]
        metrics["lean"] = {field: {"status": result["status"], "action": result["action"],
                                   "forwards": len(result["forwards"]),
                                   "prompt_tokens": sum(vote["prompt_tokens"] for vote in result["forwards"])}
                           for field, result in audit.items()}
    collect.validate_mask(prior, revised, method)
    flags, receipt = decision.fresh_decision(runtime.r8, runtime.ledger, revised)
    return {"format": collect.ROW_FORMAT, "method": method, "mode": execution, **item,
            "ledger_sha256": runtime.ledger_sha256, "source_sha256": source_sha256,
            "extraction": revised, "flags": flags, "decision": receipt, "metrics": metrics,
            "model": runtime.model_profile}


def source_manifest(args):
    root = Path.cwd().resolve(strict=True)
    dataset, seal, output = (original.scoped(root, path) for path in (args.dataset, args.seal, args.output))
    original.check(not any(output.is_relative_to(p) for p in (dataset, seal)), "separate private output required")
    # This verifies all 208 checkpoint and ARM receipts, all input files, and the submitted CSV bytes.
    original.rebuild(root, dataset, seal, args.map_sha256, ORIGINAL_CSV_SHA256)
    mapping_raw = original.read(root, seal / "case-map.json")
    original.check(original.sha(mapping_raw) == args.map_sha256, "original case map changed")
    mapping = original.parse(mapping_raw)
    docs = [{"id": case["id"], "pdf_sha256": case["pdf_sha256"], "baseline_sha256": case["checkpoint_sha256"]}
            for case in sorted((c for c in mapping["cases"] if c["split"] == "test"),
                               key=lambda c: c["template_position"])]
    manifest = {"format": collect.SOURCE_FORMAT, "method": args.method, "ledger_sha256": original.LEDGER,
                "source_sha256": pipeline_fingerprint(), "documents": docs}
    collect.source_documents(args.method, manifest)
    raw = original.canonical(manifest)
    original.store_once(root, output, raw)
    return {"method": args.method, "original_submission_sha256": ORIGINAL_CSV_SHA256,
            "source_sha256": manifest["source_sha256"], "sources_sha256": original.sha(raw), "rows": len(docs)}


def run_native(args):
    data, objects, weights, out = [collect.direct_path(path, directory=True) for path in
                                   (args.dataset, args.baseline_objects, args.snapshot, args.receipts)]
    original.check(not any(out.is_relative_to(p) or p.is_relative_to(out) for p in (data, objects, weights)),
                   "separate private receipt directory required")
    raw = collect.read_input(args.sources)
    original.check(original.sha(raw) == args.sources_sha256, "trusted source manifest differs")
    sources = original.parse(raw)
    docs = collect.source_documents(args.method, sources)
    code_hash = pipeline_fingerprint()
    original.check(sources["ledger_sha256"] == original.LEDGER and sources["source_sha256"] == code_hash,
                   "registered source or ledger differs")
    schema_raw, template_raw = (collect.read_input(data / name) for name in ("extraction.schema.json", "submission.csv"))
    original.check(original.sha(schema_raw) == original.SCHEMA and original.sha(template_raw) == original.TEMPLATE,
                   "organizer schema or order differs")
    schema = original.parse(schema_raw)
    order = [row["id"] for row in collect.csv_table(template_raw)]
    original.check(len(order) == collect.DOCUMENTS and set(order) == set(docs), "organizer cohort differs")
    selected = range(len(order)) if args.position is None else args.position
    original.check(len(set(selected)) == len(selected) and all(0 <= i < len(order) for i in selected),
                   "positions must be unique zero-based organizer positions")
    created = 0
    with TemporaryDirectory(dir=out, prefix=".candidate-work-") as folder:
        work = Path(folder)
        with decision.open_runtime(weights, data / "elsinore.sqlite", expected_ledger_sha256=original.LEDGER,
                                   workdir=work) as runtime:
            for position in selected:
                item = docs[order[position]]
                base = collect.read_input(objects / item["baseline_sha256"])
                path = out / (item["id"] + ".json")
                if path.exists():
                    collect.validated_row(args.method, item, sources, collect.read_input(path), base,
                                          schema, runtime.ledger, fixture=False)
                    continue
                pdf = collect.read_input(data / "test" / (item["id"] + ".pdf"), 32 << 20)
                row = process_row(pdf_bytes=pdf, baseline_raw=base, item=item, runtime=runtime, workdir=work,
                                  method=args.method, source_sha256=code_hash, execution="fresh_native")
                row_raw = original.canonical(row)
                collect.validated_row(args.method, item, sources, row_raw, base, schema, runtime.ledger, fixture=False)
                original.store_once(out, path, row_raw)
                created += 1
    return {"method": args.method, "positions": len(selected), "created": created,
            "revalidated_existing": len(selected) - created, "source_sha256": code_hash}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="verb", required=True)
    source = sub.add_parser("sources", help="Verify the sealed original and bind its 200 organizer checkpoints.")
    run = sub.add_parser("native", help="Produce fresh method-specific private native receipts.")
    for command in (source, run):
        command.add_argument("--dataset", type=Path, required=True)
        command.add_argument("--method", choices=collect.METHODS, required=True)
    source.add_argument("--seal", type=Path, required=True)
    source.add_argument("--map-sha256", required=True)
    source.add_argument("--output", type=Path, required=True)
    for name in ("sources", "snapshot", "baseline-objects", "receipts"):
        run.add_argument("--" + name, type=Path, required=True)
    run.add_argument("--sources-sha256", required=True)
    run.add_argument("--position", type=int, action="append", help="Zero-based organizer position, repeatable.")
    args = parser.parse_args()
    os.umask(0o077)
    report = source_manifest(args) if args.verb == "sources" else run_native(args)
    print(json.dumps(report, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        sys.exit(str(error) if isinstance(error, original.AuditError) else "candidate run failed: " + type(error).__name__)
