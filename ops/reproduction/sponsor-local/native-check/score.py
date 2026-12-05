"""Score one frozen focused prediction against the separately stored first authored rehearsal invoice."""
import argparse
import csv
from decimal import Decimal
from hashlib import sha256
from io import StringIO
import json
import logging
import os
from pathlib import Path
import re
import stat
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory


FIXTURE = {
    "schema_version": 1, "cohort": "known_authored_brev_first", "rows": 1, "selected_index": 0,
    "generator_commit": "9586f8755f720bfc46225e9a8bd5a8d44106b5798b16792ee305664db7bff327",
    "historical_source_commit": "3a7f5d2e0da44034139cb1fc1f45c631f8b5ab9305bd651914102ffb029be264",
    "historical_receipt_commit": "449166d878258f9d228ca4ead975358371d79cdab1ba65f28217d21b408cecec",
    "generator_sha256": "4183f78be471f5758118ba5955a4c207c523696fd4e93ca7b0992bbb35ebba0c",
    "historical_receipt_sha256": "3b43b1f3d7eb499293e1cb9bc3d1d24f75d0e388dab54fb76d55dca206a1e025",
    "original_fixture_manifest_sha256": "93ec83a94b5b74940e3c16e5fd9c7202b37796f35b1afc9af334ee3acec511b6",
    "original_expected_sha256": "b37b6bbddb140fe51aabe358ba189006cd84b98c17073a300569679c10c4a387",
    "original_ids_sha256": "eec23ef5743d3d8957b7847a70c25c51d5ea641c7d42a365a69347595484871c",
    "original_template_sha256": "3c92d2010f03576c80b5a0697071f3388e2166f9b6d4576f1529264077e064c7",
    "ledger_sha256": "80f5d8eb111eb9e69c4383dd740f6f0e1cf59de4d6a1e4fb4eb544065a084f57",
}
SOURCES = {
    "utils/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "utils/constants.py": "a9c6ed1dae19c83fe8b09a627d70eef1aa7eff3d45f02cd31679b1ca2a0cf40a",
    "utils/models.py": "aae68c3aa3eb1ca7bd6b601d67b63ec545f5406ebcabaf34f8f1633f3bbbba3d",
    "utils/metric.py": "f4e65f2fa0896f0ee6ed68edfd360850b0f39c7b45bc6871b5e207140c24d463",
    "offline/ledger.py": "b1b7aad33183782e48f96a8a1218beaa508d0d66ff1dffed57dcfe51188a2b44",
}
HEADER = ("id", "extraction", "disposition")
PATHS = ("payment.iban", "total", "currency", "payment.reference", "issuer.name", "number",
         "due_on", "issuer.uid", "issued_on", "subtotal", "issuer.address.street",
         "issuer.address.house_number", "issuer.address.zip", "issuer.address.city", "issuer.address.country")
PRODUCER = {
    "schema": 1, "method": "sponsor_local_focused_8b", "baseline": "single_r8_fresh_extraction",
    "model": "swiss-ai/Apertus-v1.5-8B", "revision": "1519de0ae7f3d114879291810a58259966f64c99",
    "native_profile": {"device": "Tesla T4", "quantization": "NF4-double", "dtype": "float32"},
    "rows": 1, "accepted": 1,
}


def require(condition):
    if not condition:
        raise ValueError("Measurement input failed verification.")


def digest(data):
    return sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def unique(pairs):
    result = dict(pairs)
    require(len(pairs) == len(result))
    return result


def checked_read(path, expected, limit=1 << 20):
    require(isinstance(expected, str) and re.fullmatch("[0-9a-f]{64}", expected))
    path = path.absolute()
    require(path.resolve(strict=True) == path)
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW), "rb") as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode) and 0 <= info.st_size <= limit)
        data = stream.read(info.st_size + 1)
    require(len(data) == info.st_size and digest(data) == expected)
    return data


def one_csv(data, columns):
    rows = list(csv.reader(StringIO(data.decode("utf-8"), newline=""), strict=True))
    require(len(rows) == 2 and rows[0] == list(columns) and len(rows[1]) == len(columns))
    encoded = StringIO(newline="")
    csv.writer(encoded, lineterminator="\n").writerows(rows)
    require(encoded.getvalue().encode() == data)
    return dict(zip(columns, rows[1], strict=True))


def scalar_fields(raw):
    obj = json.loads(raw, parse_int=Decimal, parse_float=Decimal, object_pairs_hook=unique)
    def leaves(item, prefix=""):
        for key, value in item.items():
            require(isinstance(key, str) and "." not in key)
            path = prefix + key
            if type(value) is dict:
                require(value and path in ("payment", "issuer", "issuer.address"))
                yield from leaves(value, path + ".")
            else:
                require(value is None or (isinstance(value, Decimal) and value.is_finite()) or type(value) is str)
                yield path, value
    result = dict(leaves(obj))
    require(result.keys() == set(PATHS))
    return result


def fixed_fields(item, fields):
    require(type(item) is dict and all(key in item and canonical(item[key]) == canonical(value)
                                        for key, value in fields.items()))


def bound_inputs(args):
    # Capture the previously frozen prediction and its artifacts before opening the private answer.
    receipt_data = checked_read(args.focused_dir / "receipt.json", args.receipt_sha256)
    receipt = json.loads(receipt_data, object_pairs_hook=unique)
    fixed_fields(receipt, PRODUCER)
    require(canonical(receipt) + b"\n" == receipt_data)
    predictions = checked_read(args.focused_dir / "predictions.csv", receipt["predictions_sha256"])
    records = checked_read(args.focused_dir / "records.jsonl", receipt["records_sha256"])
    pred = one_csv(predictions, HEADER)
    record = json.loads(records, object_pairs_hook=unique)
    require(set(record) == {"id", "pdf_sha256", "extraction_sha256", "ledger_sha256", "disposition"}
            and records == canonical(record) + b"\n")
    extracted = json.loads(pred["extraction"], object_pairs_hook=unique)
    encoded = canonical(extracted)
    require(encoded == pred["extraction"].encode() and digest(encoded) == record["extraction_sha256"]
            and pred["disposition"] in ("pay", "not_pay") and pred["disposition"] == record["disposition"])
    fixture = json.loads(checked_read(args.fixture_manifest, args.fixture_sha256), object_pairs_hook=unique)
    fixed_fields(fixture, FIXTURE)
    ids = one_csv(checked_read(args.ids, fixture["manifest_sha256"]), ("id",))
    require(ids["id"] == "doc-c00000000001" and ids["id"] == pred["id"] == record["id"]
            and args.pdf.name == ids["id"] + ".pdf" and record["pdf_sha256"] == fixture["pdf_sha256"]
            and receipt["manifest_sha256"] == fixture["manifest_sha256"]
            and receipt["ledger_sha256"] == fixture["ledger_sha256"])
    checked_read(args.pdf, fixture["pdf_sha256"], 32 << 20)
    ledger_bytes = checked_read(args.ledger, fixture["ledger_sha256"], 64 << 20)
    return receipt, fixture, pred, record, extracted, ledger_bytes


def official_measure(truth_row, pred_row, reference):
    import pandas as pd
    import pydantic
    from utils.metric import Scorer, SubmissionReader
    require(pd.__version__ == "2.3.3" and pydantic.__version__ == "2.14.4")
    truth, = SubmissionReader.read_ground_truths(pd.DataFrame([truth_row], columns=HEADER))
    pred, = SubmissionReader.read_predictions(pd.DataFrame([pred_row], columns=HEADER))
    require(pred.extraction is not None and pred.disposition is not None)
    fields = Scorer.score_extraction(truth.extraction, pred.extraction)
    measured = Scorer.run([truth], [pred], only_submitted=False)
    normalized = {}
    for path in PATHS:
        if path.startswith("issuer.address."):
            name = path.rsplit(".", 1)[1]
            correct = Scorer._match_values(getattr(truth.extraction.issuer.address, name),
                                          getattr(pred.extraction.issuer.address, name))
        else:
            correct = fields.field_scores[path]
        require(correct in (0.0, 1.0))
        normalized[path] = bool(correct)
    require(measured.invoice_count == 1 and measured.extraction_score == fields.weighted_mean
            and fields.field_scores["issuer.address"] == sum(normalized[path] for path in PATHS[10:]) / 5
            and measured.classification_score == float(truth.disposition == pred.disposition))
    raw = scalar_fields(pred_row["extraction"])
    exact = {path: raw[path] == reference[path] for path in PATHS}
    present = [path for path in PATHS if reference[path] is not None]
    return {
        "raw_exact_by_field": exact, "normalized_match_by_field": normalized, "fields": len(PATHS),
        "raw_exact_matches": sum(exact.values()), "normalized_matches": sum(normalized.values()),
        "expected_nonnull_fields": len(present), "expected_null_fields": len(PATHS) - len(present),
        "raw_exact_nonnull_matches": sum(exact[path] for path in present),
        "normalized_nonnull_matches": sum(normalized[path] for path in present),
        "disposition_correct": truth.disposition == pred.disposition,
        "official": {"extraction_score": measured.extraction_score,
                     "classification_score": measured.classification_score,
                     "leaderboard_score": measured.leaderboard_score, "present_classes": 1},
    }


def score(args):
    receipt, fixture, pred, record, extracted, ledger_bytes = bound_inputs(args)
    # Import the archived scorer and ledger from the verified bytes in a clean package tree.
    with TemporaryDirectory() as directory:
        scratch = Path(directory)
        for name, checksum in SOURCES.items():
            dest = scratch / name
            dest.parent.mkdir(exist_ok=True)
            dest.write_bytes(checked_read(args.entry_root / name, checksum))
        sys.path[:0] = [str(scratch), str(scratch / "offline")]
        try:
            from ledger import Ledger
            ledger_file = scratch / "snapshot.sqlite"
            ledger_file.write_bytes(ledger_bytes)
            flags = Ledger(ledger_file).flags(extracted)
            require(digest(canonical(flags)) == record["ledger_sha256"])
            truth = one_csv(checked_read(args.expected, fixture["expected_sha256"]), HEADER)
            require(truth["id"] == pred["id"])
            metrics = official_measure(truth, pred, scalar_fields(truth["extraction"]))
        finally:
            del sys.path[:2]
    return {"schema_version": 1, "scope": FIXTURE["cohort"], "rows_scored": 1, **metrics,
            "source_file_sha256": SOURCES,
            "bindings": {"fixture_sha256": args.fixture_sha256, "focused_receipt_sha256": args.receipt_sha256,
                         "expected_sha256": fixture["expected_sha256"], "pdf_sha256": fixture["pdf_sha256"],
                         "ledger_sha256": fixture["ledger_sha256"], "manifest_sha256": fixture["manifest_sha256"],
                         "predictions_sha256": receipt["predictions_sha256"], "records_sha256": receipt["records_sha256"]}}


def publish(output, result):
    output = output.absolute()
    require(output == output.resolve() and output.parent.is_dir() and not os.path.lexists(output))
    with NamedTemporaryFile(dir=output.parent) as stage:
        stage.write(canonical(result) + b"\n")
        stage.flush()
        os.fsync(stage.fileno())
        os.link(stage.name, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ids", "pdf", "ledger", "expected", "focused-dir", "fixture-manifest", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--fixture-sha256", required=True)
    parser.add_argument("--receipt-sha256", required=True)
    parser.add_argument("--entry-root", type=Path, default=Path("/opt/foster"))
    args = parser.parse_args()
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    try:
        result = score(args)
        publish(args.output, result)
    except Exception:
        parser.exit(2, "Measurement failed. Check the frozen bindings, scorer dependencies and output path.\n")
    print(json.dumps({"rows_scored": result["rows_scored"], "measurement_sha256": digest(canonical(result) + b"\n")}))


if __name__ == "__main__":
    main()
