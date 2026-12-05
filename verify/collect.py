"""Audit private Apertus checkpoints and assemble the ordered Kaggle candidate."""

import argparse
import csv
import datetime
import hashlib
import io
import json
import math
import os
import re
import tempfile
from collections import Counter
from pathlib import Path


MODEL = "swiss-ai/Apertus-v1.5-8B"
REVISION = "1519de0ae7f3d114879291810a58259966f64c99"
SCHEMA_SHA256 = "956e6fa964ebe33f48d0e9ecab225b73a6fa96e5fa276c649f02ddb7e2f7c06f"
ID = re.compile(r"doc-[0-9a-f]{12}")
COLUMNS = ["id", "extraction", "disposition"]
WEIGHTS = {
    "payment.iban": 3, "payment.reference": 3, "issuer.name": 3, "number": 3,
    "total": 3, "currency": 3, "due_on": 2, "issuer.uid": 2, "issuer.address": 2,
    "issued_on": 1, "subtotal": 1,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def parse_json(raw):
    def unique(pairs):
        result = {}
        for name, value in pairs:
            require(name not in result, "duplicate_json_key")
            result[name] = value
        return result

    def reject_number(_):
        raise ValueError("nonfinite_json_number")

    return json.loads(raw, object_pairs_hook=unique, parse_constant=reject_number)


def regular(path, root):
    require(path.is_file() and not path.is_symlink()
            and path.resolve() == path and root in path.parents, "unexpected_file_location")
    return path


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def csv_rows(dataset, name):
    with regular(dataset / name, dataset).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        require(reader.fieldnames == COLUMNS, "csv_header_mismatch")
        rows = list(reader)
    require(all(None not in row and ID.fullmatch(row.get("id") or "") for row in rows)
            and len({row["id"] for row in rows}) == len(rows), "invalid_csv_ids")
    return rows


def fits(value, node, definitions):
    """Validator for the pinned sponsor schema, additionally requiring explicit printed-field slots."""
    if "$ref" in node:
        return fits(value, definitions[node["$ref"].removeprefix("#/$defs/")], definitions)
    if "anyOf" in node:
        return any(fits(value, variant, definitions) for variant in node["anyOf"])
    kind = node["type"]
    if kind == "object":
        children = node["properties"]
        return isinstance(value, dict) and value.keys() == children.keys() and all(
            fits(value[key], schema, definitions) for key, schema in children.items())
    if kind == "null":
        return value is None
    if kind == "number":
        return type(value) in (int, float) and math.isfinite(value)
    if kind == "string":
        if not isinstance(value, str) or ("enum" in node and value not in node["enum"]):
            return False
        if node.get("format") == "date":
            try:
                return datetime.date.fromisoformat(value).isoformat() == value
            except ValueError:
                return False
        return True
    raise ValueError("unknown_pinned_schema_type")


def normalize(path, value):
    if value is None:
        return ""
    if path in {"total", "subtotal"}:
        value = float(value)
        rounded = format(value or 0.0, ".2f")
        return rounded if float(rounded) == value else repr(value)
    text = " ".join(value.lower().split())
    if path in {"payment.iban", "payment.reference"}:
        return "".join(text.split())
    if path == "issuer.uid":
        return re.sub(r"\s*(mwst|tva|iva|vat)\s*$", "", text)
    return text


def field(extraction, path):
    item = extraction
    for key in path.split("."):
        item = item.get(key) if isinstance(item, dict) else None
    return item


def score_fields(truth, prediction, address_keys):
    points = 0.0
    for path, weight in WEIGHTS.items():
        if path == "issuer.address":
            parts = [f"{path}.{key}" for key in address_keys]
        else:
            parts = [path]
        matches = sum(normalize(part, field(truth, part)) == normalize(part, field(prediction, part))
                      for part in parts)
        points += weight * matches / len(parts)
    return points / sum(WEIGHTS.values())


def verified_row(value, doc, ledger_hash, manifest_hash, schema):
    require(isinstance(value, dict), "invalid_row")
    for key in ("id", "split"):
        require(value.get(key) == doc[key], "row_identity_mismatch")
    require(value.get("pdf_sha256") == doc["sha256"] and value.get("ledger_sha256") == ledger_hash
            and value.get("manifest_sha256") == manifest_hash,
            "row_input_hash_mismatch")
    require(value.get("model") == MODEL and value.get("revision") == REVISION, "row_checkpoint_mismatch")
    status = value.get("status")
    if status != "accepted":
        known = {"extraction_failure", "decision_failure", "empty_text", "page_read_failure",
                 "input_failure", "inference_failure", "incomplete_inference"}
        raise ValueError(status if status in known else "worker_row_rejected")
    pages = value.get("pages")
    require(isinstance(pages, list) and pages and all(
        isinstance(page, dict) and page.get("source") == "ocr" and type(page.get("page")) is int
        and page["page"] == number for number, page in enumerate(pages, 1)), "ocr_evidence_missing")
    calls = value.get("generation", {}).get("calls")
    require(type(calls) is int and calls >= 2 and isinstance(value.get("lookup"), dict),
            "model_or_ledger_evidence_missing")
    require(value.get("disposition") in ("pay", "not_pay"), "invalid_disposition")
    require(fits(value.get("extraction"), schema, schema["$defs"]), "invalid_extraction")
    return value


def store(path, raw):
    require(not path.is_symlink(), "symlink_output")
    with tempfile.NamedTemporaryFile(dir=path.parent) as staged:
        staged.write(raw)
        staged.flush()
        try:
            os.link(staged.name, path)
        except FileExistsError:
            require(regular(path, path.parent).read_bytes() == raw, "output_exists_with_different_content")


def collect(args):
    dataset = args.dataset.resolve(strict=True)
    manifest_path = args.manifest.resolve(strict=True)
    rows = args.rows.resolve(strict=True)
    if (rows / "rows").is_dir():
        rows = (rows / "rows").resolve(strict=True)
    output = args.output.resolve()
    require(all(output != item and item not in output.parents
                for item in (dataset, rows)) and output != manifest_path, "output_overlaps_inputs")
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    ledger_hash = sha256(regular(dataset / "elsinore.sqlite", dataset))
    schema_path = regular(dataset / "extraction.schema.json", dataset)
    require(sha256(schema_path) == SCHEMA_SHA256, "unexpected_competition_schema")
    schema = parse_json(schema_path.read_bytes())
    manifest_bytes = manifest_path.read_bytes()
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    manifest = parse_json(manifest_bytes)
    require(manifest.get("version") == 1 and manifest.get("ledger_sha256") == ledger_hash, "manifest_mismatch")
    docs = manifest["documents"]
    expected = {"train": set(), "test": set()}
    for doc in docs:
        split, row_id = doc["split"], doc["id"]
        require(split in expected and ID.fullmatch(row_id) and row_id not in expected[split], "invalid_manifest_id")
        expected[split].add(row_id)
    template = csv_rows(dataset, "submission.csv")
    labels = {row["id"]: row for row in csv_rows(dataset, "train.csv")}
    require(len(template) == 200 and expected["test"] == {row["id"] for row in template}
            and expected["test"] == {path.stem for path in (dataset / "test").glob("*.pdf")}
            and all(row["extraction"] == row["disposition"] == "" for row in template),
            "manifest_test_set_mismatch")
    require(expected["train"] <= labels.keys() and expected["train"].isdisjoint(expected["test"]),
            "manifest_train_set_mismatch")
    accepted = {"train": {}, "test": {}}
    failures = {"train": Counter(), "test": Counter()}
    for split, ids in expected.items():
        found = {path.stem for path in (rows / split).glob("*.json")}
        require(found <= ids, "unexpected_row_id_in_checkpoint_directory")
    for doc in docs:
        split, row_id = doc["split"], doc["id"]
        pdf = regular(dataset / split / f"{row_id}.pdf", dataset)
        require(pdf.stat().st_size == doc["size"] and sha256(pdf) == doc["sha256"], "local_pdf_manifest_mismatch")
        path = rows / split / f"{row_id}.json"
        if not path.exists():
            failures[split]["missing"] += 1
            continue
        try:
            regular(path, rows)
            require(path.stat().st_size <= 1_048_576, "oversized_checkpoint")
            accepted[split][row_id] = verified_row(parse_json(path.read_bytes()), doc, ledger_hash, manifest_hash, schema)
        except (UnicodeError, json.JSONDecodeError, TypeError, KeyError, AttributeError, OverflowError, RecursionError):
            failures[split]["malformed_checkpoint"] += 1
        except ValueError as error:
            failures[split][str(error)] += 1

    class_count, correct = Counter(), Counter()
    extraction_points = 0.0
    for row_id in sorted(expected["train"]):
        truth = labels[row_id]
        require(truth["disposition"] in ("pay", "not_pay"), "invalid_training_label")
        class_count[truth["disposition"]] += 1
        result = accepted["train"].get(row_id)
        if result:
            printed = parse_json(truth["extraction"])
            extraction_points += score_fields(printed, result["extraction"], schema["$defs"]["ExtractedAddress"]["properties"])
            correct[truth["disposition"]] += int(truth["disposition"] == result["disposition"])
    recalls = {label: correct[label] / n for label, n in class_count.items()}
    sw = extraction_points / sum(class_count.values()) if class_count else None
    balanced = sum(recalls.values()) / len(recalls) if recalls else None
    report = {
        "model": MODEL, "revision": REVISION, "manifest_sha256": manifest_hash,
        "ledger_sha256": ledger_hash, "schema_sha256": SCHEMA_SHA256,
        "expected": {split: len(ids) for split, ids in expected.items()},
        "accepted": {split: len(values) for split, values in accepted.items()},
        "failures": failures,
        "train_controls": {"scope": "All selected labeled controls. Missing and rejected rows score zero.",
                           "class_counts": class_count, "recall": recalls, "weighted_extraction": sw,
                           "balanced_accuracy": balanced, "product": sw * balanced if class_count else None},
        "submission_sha256": None,
    }
    if len(accepted["test"]) == 200:
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in template:
            record = accepted["test"][row["id"]]
            writer.writerow({"id": row["id"], "extraction": json.dumps(record["extraction"], allow_nan=False,
                             separators=(",", ":"), ensure_ascii=False), "disposition": record["disposition"]})
        raw = buffer.getvalue().encode("utf-8")
        store(output / "submission.csv", raw)
        report["submission_sha256"] = hashlib.sha256(raw).hexdigest()
    raw = (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    store(output / f"audit-{hashlib.sha256(raw).hexdigest()[:16]}.json", raw)
    print(raw.decode().rstrip())
    return 0 if report["submission_sha256"] else 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("dataset", "manifest", "rows", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    raise SystemExit(collect(parser.parse_args()))
