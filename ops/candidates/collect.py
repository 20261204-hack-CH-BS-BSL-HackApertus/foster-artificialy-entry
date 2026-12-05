"""Validate two native invoice candidates and write the organizer-ordered private CSV."""

import argparse
import csv
import io
import json
import os
import sys
from copy import deepcopy
from pathlib import Path

# Support both the installed module and an isolated interpreter in the source checkout.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ops.reproduction import reconstruct as original
from verify import collect as validator


ROW_FORMAT = "foster-portable-candidate-row-v1"
SOURCE_FORMAT = "foster-portable-candidate-sources-v1"
METHODS = ("focused", "lean")
DOCUMENTS = original.TOTAL["test"]
BASE_FIELDS = {"format", "method", "mode", "id", "pdf_sha256", "baseline_sha256", "ledger_sha256",
               "source_sha256", "extraction", "flags", "decision"}
SOURCE_FIELDS = {"format", "method", "ledger_sha256", "source_sha256", "documents"}
DOCUMENT_FIELDS = {"id", "pdf_sha256", "baseline_sha256"}
FOCUSED = (("issuer", "uid"), ("payment", "iban"))


def require(condition, message):
    if not condition:
        raise original.AuditError(message)


def wire(value):
    """Frozen candidate wire bytes, including UTF-8 text, sorted keys and no trailing LF."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def digest_ok(value):
    return isinstance(value, str) and original.DIGEST.fullmatch(value) is not None


def csv_table(raw):
    stream = io.StringIO(raw.decode("utf-8-sig"), newline="")
    reader = csv.DictReader(stream, strict=True)
    require(tuple(reader.fieldnames or ()) == original.COLUMNS, "organizer_header_required")
    rows = list(reader)
    require(all(set(row) == set(original.COLUMNS) and all(isinstance(cell, str) for cell in row.values())
                for row in rows), "invalid_csv_record")
    ids = [row["id"] for row in rows]
    require(len(ids) == len(set(ids)) and all(original.DOC.fullmatch(identifier) for identifier in ids),
            "duplicate_or_invalid_document_id")
    return rows


def source_documents(method, sources):
    require(isinstance(sources, dict) and set(sources) == SOURCE_FIELDS and sources["format"] == SOURCE_FORMAT
            and method in METHODS and sources["method"] == method, "source_format_or_method_mismatch")
    require(digest_ok(sources["ledger_sha256"]) and digest_ok(sources["source_sha256"]), "invalid_source_pin")
    documents = sources["documents"]
    require(isinstance(documents, list) and len(documents) == DOCUMENTS, "expected_200_source_documents")
    result = {}
    for doc in documents:
        require(isinstance(doc, dict) and set(doc) == DOCUMENT_FIELDS and isinstance(doc["id"], str)
                and original.DOC.fullmatch(doc["id"]) and doc["id"] not in result
                and digest_ok(doc["pdf_sha256"]) and digest_ok(doc["baseline_sha256"]), "invalid_source_document")
        result[doc["id"]] = doc
    return result


def validate_mask(baseline, revised, method):
    """Restore the registered cells and require every other output byte to match the original."""
    restored = deepcopy(revised)
    for group, key in FOCUSED:
        prior = baseline[group][key]
        require(prior is None or wire(prior) == wire(restored[group][key]), "overwrote_nonempty_focused_field")
        restored[group][key] = prior
    if method == "lean":
        for key in ("number", "issued_on"):
            restored[key] = baseline[key]
    require(wire(restored) == wire(baseline), "extraction_outside_registered_mask")


def validated_row(method, doc, sources, row_raw, baseline_raw, schema, ledger, fixture):
    from ops.candidates.decision import MODEL_PROFILE, verify_fresh

    require(original.sha(baseline_raw) == doc["baseline_sha256"], "baseline_object_digest_mismatch")
    baseline = original.parse(baseline_raw)
    identity = {"id": doc["id"], "split": "test", "pdf_sha256": doc["pdf_sha256"],
                "ledger_sha256": sources["ledger_sha256"], "status": "accepted",
                "model": original.MODEL, "revision": original.REVISION}
    require(isinstance(baseline, dict) and all(baseline.get(key) == val for key, val in identity.items()),
            "baseline_checkpoint_identity_mismatch")
    if not fixture:
        original.verify_row(baseline, {"id": doc["id"], "sha256": doc["pdf_sha256"], "split": "test"})
    row = original.parse(row_raw)
    require(isinstance(row, dict) and BASE_FIELDS <= row.keys() <= BASE_FIELDS | {"model", "metrics"}
            and row["format"] == ROW_FORMAT and row["method"] == method
            and row["mode"] == ("synthetic" if fixture else "fresh_native"), "wrong_receipt_method_or_mode")
    if fixture:
        require("model" not in row or row["model"] == {"execution": "synthetic_fixture"},
                "synthetic_model_profile_required")
    else:
        require(row.get("model") == {"execution": "native_apertus", **MODEL_PROFILE},
                "registered_native_model_profile_required")
    require(all(row[key] == value for key, value in doc.items())
            and all(row[key] == sources[key] for key in ("ledger_sha256", "source_sha256")),
            "receipt_input_binding_mismatch")
    revised = row["extraction"]
    for extraction in (baseline["extraction"], revised):
        require(validator.fits(extraction, schema, schema["$defs"]), "typed_extraction_required")
    validate_mask(baseline["extraction"], revised, method)
    flags = ledger.flags(revised)
    require(wire(flags) == wire(row["flags"]), "ledger_flags_disagree_with_final_extraction")
    verify_fresh(row["decision"], revised, flags)
    return {"id": doc["id"], "extraction": revised, "disposition": row["decision"]["disposition"]}


def validate_batch(method, template_raw, schema_raw, sources_raw, receipt_by_id, baseline_by_sha,
                   ledger_path, *, fixture=False, workdir=None):
    """Revalidate a complete batch. The fixture-only API produces explicitly synthetic evidence."""
    sources = original.parse(sources_raw)
    docs = source_documents(method, sources)
    ledger_path = direct_path(ledger_path, directory=False)
    ledger_hash = validator.sha256(ledger_path)
    require(ledger_hash == sources["ledger_sha256"], "ledger_pin_mismatch")
    if not fixture:
        require(original.sha(template_raw) == original.TEMPLATE and original.sha(schema_raw) == original.SCHEMA
                and ledger_hash == original.LEDGER, "official_template_schema_and_ledger_required")
        from ops.candidates import run
        require(sources["source_sha256"] == run.pipeline_fingerprint(), "candidate_runtime_source_mismatch")
    template = csv_table(template_raw)
    order = [row["id"] for row in template]
    require(len(order) == DOCUMENTS and set(order) == set(docs) == set(receipt_by_id)
            and all(row["extraction"] == row["disposition"] == "" for row in template),
            "incomplete_or_unexpected_organizer_coverage")
    require({doc["baseline_sha256"] for doc in docs.values()} == set(baseline_by_sha), "baseline_objects_incomplete")
    schema = original.parse(schema_raw)
    from ops.candidates.decision import verified_ledger
    ledger = verified_ledger(ledger_path, ledger_hash, direct_path(workdir or ledger_path.parent, directory=True))
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=original.COLUMNS, lineterminator="\n")
    writer.writeheader()
    witnesses = []
    for identifier in order:
        doc = docs[identifier]
        raw = receipt_by_id[identifier]
        row = validated_row(method, doc, sources, raw, baseline_by_sha[doc["baseline_sha256"]], schema, ledger, fixture)
        writer.writerow({**row, "extraction": wire(row["extraction"]).decode("utf-8")})
        witnesses.append({"id": identifier, "sha256": original.sha(raw)})
    data = stream.getvalue().encode("utf-8")
    return data, {"format": "foster-portable-candidate-collection-v1", "method": method,
                  "mode": "synthetic" if fixture else "fresh_native", "rows": len(order),
                  "fresh_native_decisions": 0 if fixture else len(order), "reused_native_decisions": 0,
                  "source_sha256": sources["source_sha256"], "sources_sha256": original.sha(sources_raw),
                  "receipts_sha256": original.sha(wire(witnesses)), "submission_sha256": original.sha(data),
                  "csv_sha256": original.sha(data)}


def direct_path(path, *, directory):
    path = Path(path).absolute()
    require(path.resolve(strict=True) == path and (path.is_dir() if directory else path.is_file()),
            "direct_regular_input_required")
    return path


def read_input(path, limit=2 << 20):
    path = direct_path(path, directory=False)
    with path.open("rb") as handle:
        data = handle.read(limit + 1)
    require(0 < len(data) <= limit, "missing_or_oversize_input")
    return data


def export(args):
    sources_raw = read_input(args.sources)
    require(original.sha(sources_raw) == args.sources_sha256, "trusted_source_manifest_sha256_mismatch")
    docs = source_documents(args.method, original.parse(sources_raw))
    receipts = direct_path(args.receipts, directory=True)
    objects = direct_path(args.baseline_objects, directory=True)
    require({p.name for p in receipts.glob("*.json")} == {identifier + ".json" for identifier in docs},
            "receipt_directory_must_match_cohort")
    row_bytes = {identifier: read_input(receipts / (identifier + ".json")) for identifier in docs}
    baselines = {doc["baseline_sha256"]: read_input(objects / doc["baseline_sha256"]) for doc in docs.values()}
    path = Path(args.output).absolute()
    require(path.resolve() == path and path.suffix == ".csv" and not any(
        path.is_relative_to(p) for p in (receipts, objects)) and path not in {
            Path(item).absolute() for item in (args.template, args.schema, args.sources, args.ledger)},
        "choose_a_distinct_private_csv_output")
    output, aggregate = validate_batch(args.method, read_input(args.template), read_input(args.schema),
                                       sources_raw, row_bytes, baselines, args.ledger, workdir=path.parent)
    if args.expected_receipts_sha256 is not None:
        require(aggregate["receipts_sha256"] == args.expected_receipts_sha256, "trusted_receipt_manifest_mismatch")
    original.store_once(path.parent, path, output)
    return aggregate


def score(reference, predictions):
    """Use the organizer scorer only for explicitly supplied, identical labeled and predicted cohorts."""
    import pandas as pd
    from utils.metric import Scorer, SubmissionReader

    labels, rows = [csv_table(read_input(path, 32 << 20)) for path in (reference, predictions)]
    require(labels and {row["id"] for row in labels} == {row["id"] for row in rows},
            "reference_and_prediction_cohort_must_match")
    truth = SubmissionReader.read_ground_truths(pd.DataFrame(labels))
    prediction = SubmissionReader.read_predictions(pd.DataFrame(rows))
    result = Scorer.run(truth, prediction)
    require(all(item.extraction is not None and item.disposition is not None for item in prediction),
            "complete_typed_score_inputs_required")
    by_id = {item.id: item.disposition.value for item in prediction}
    counts = {key: 0 for key in ("tp", "fn", "fp", "tn")}
    for item in truth:
        pair = (item.disposition.value == "pay", by_id[item.id] == "pay")
        counts[{(True, True): "tp", (True, False): "fn", (False, True): "fp", (False, False): "tn"}[pair]] += 1
    return {"rows": result.invoice_count, "weighted_extraction": result.extraction_score,
            "balanced_accuracy": result.classification_score, "product": result.leaderboard_score, **counts}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    release = sub.add_parser("export", help="Verify 200 real native receipts against the pinned organizer inputs.")
    release.add_argument("--method", choices=METHODS, required=True)
    for name in ("template", "schema", "sources", "receipts", "baseline-objects", "ledger", "output"):
        release.add_argument("--" + name, type=Path, required=True)
    release.add_argument("--sources-sha256", required=True)
    release.add_argument("--expected-receipts-sha256", help="Previously sealed ordered receipt-set digest.")
    comparison = sub.add_parser("score", help="Evaluate an explicitly supplied labeled development cohort.")
    comparison.add_argument("--reference", type=Path, required=True)
    comparison.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args(argv)
    os.umask(0o077)
    aggregate = export(args) if args.action == "export" else score(args.reference, args.predictions)
    print(json.dumps(aggregate, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        sys.exit(str(error) if isinstance(error, original.AuditError) else "candidate validation failed")
