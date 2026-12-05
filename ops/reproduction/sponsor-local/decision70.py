"""Run one offline raw Apertus 70B decision per newly accepted sponsor invoice."""
import argparse
import builtins
import csv
import json
import os
from pathlib import Path
import re
import stat
import sys
from tempfile import TemporaryDirectory
from types import ModuleType

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sponsor_io import canonical, digest, publish


SERVICE_REVISION = "87ceb96ead6e67f059b17416b0d7fc2c673abb98e49b44fd7823282fc572ec1b"
SERVICE_FILES = {
    "model.py": "8a26c336dd69c5adef28235c8b3acfc680688723ebf022a66cfed95b91547998",
    "decision_inputs.py": "06472705fbd333a1362a95ae35d07b1e6e795215e44fe2812f0353462416c7b4",
    "decision_batch.py": "c472088a2e98321b9081de2b2a2ce71e75ffc6b4d9f9e3b6958ff0a01642b93f",
    "decision_protocol.json": "f539be8b581ed62c4ce65a7fb31b98c19244f56aed96cf01c0d82653be0d7d37",
    "checkpoint.json": "99c7c09754640712d14d20e453588a87d41c56c8a83428bd0d1ace5b6de5d40b",
}
LEDGER_MODULE = Path("/opt/foster/offline/ledger.py")
LEDGER_SOURCE_SHA = "b1b7aad33183782e48f96a8a1218beaa508d0d66ff1dffed57dcfe51188a2b44"
UPSTREAM_REVISION = "1519de0ae7f3d114879291810a58259966f64c99"
HEADER = b"id,extraction,disposition\n"
ANSWERS = {1078: "N", 1089: "Y"}
_loaded = {}


def require(condition, error):
    if not condition:
        raise ValueError(error)


def read_file(path, maximum):
    path = Path(path).absolute()
    require(path.resolve(strict=True) == path, "An input path contains a symbolic link.")
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as source:
        info = os.fstat(source.fileno())
        require(stat.S_ISREG(info.st_mode) and 0 < info.st_size <= maximum, "Unexpected input file size or type.")
        data = source.read(info.st_size + 1)
        require(len(data) == info.st_size, "Input file changed size while it was read.")
        return data


def verified_module(path, source, siblings=None):
    # Execute only the previously hashed source bytes, never an unverified .pyc.
    mod = ModuleType(path.stem)
    mod.__file__ = str(path)
    if siblings:
        def resolve_import(name, globals=None, locals=None, fromlist=(), level=0):
            if level == 0 and name in siblings:
                return siblings[name]
            return builtins.__import__(name, globals, locals, fromlist, level)
        mod.__dict__["__builtins__"] = {**vars(builtins), "__import__": resolve_import}
    exec(compile(source, str(path), "exec"), mod.__dict__)
    return mod


def load_sources(source_dir, ledger_module_path=LEDGER_MODULE):
    source_dir = Path(source_dir).absolute()
    ledger_module_path = Path(ledger_module_path).absolute()
    code = {}
    for name, expected in SERVICE_FILES.items():
        code[name] = read_file(source_dir / name, 1 << 20)
        require(digest(code[name]) == expected, "Pinned 70B source or protocol differs.")
    ledger_code = read_file(ledger_module_path, 1 << 20)
    require(digest(ledger_code) == LEDGER_SOURCE_SHA, "Pinned ledger implementation differs.")
    key = source_dir, ledger_module_path
    if key not in _loaded:
        model = verified_module(source_dir / "model.py", code["model.py"])
        inputs = verified_module(source_dir / "decision_inputs.py", code["decision_inputs.py"])
        # The historical batch uses absolute sibling imports shared with the 8B runtime.
        batch = verified_module(source_dir / "decision_batch.py", code["decision_batch.py"],
                                {"model": model, "decision_inputs": inputs})
        ledger = verified_module(ledger_module_path, ledger_code)
        _loaded[key] = batch, inputs, ledger.Ledger
    return _loaded[key]


def upstream_receipt(raw):
    receipt = json.loads(raw)
    require(type(receipt) is dict and type(receipt.get("schema")) is int and receipt["schema"] == 1
            and receipt.get("method") == "sponsor_local_focused_8b"
            and receipt.get("baseline") == "single_r8_fresh_extraction"
            and receipt.get("model") == "swiss-ai/Apertus-v1.5-8B" and receipt.get("revision") == UPSTREAM_REVISION
            and receipt.get("native_profile") == {"device": "Tesla T4", "quantization": "NF4-double", "dtype": "float32"},
            "Expected an accepted sponsor-local focused 8B receipt.")
    require(type(receipt.get("rows")) is int and 1 <= receipt["rows"] <= 400
            and type(receipt.get("accepted")) is int and receipt["accepted"] == receipt["rows"],
            "Expected 1 to 400 accepted upstream rows.")
    for field in ("manifest_sha256", "ledger_sha256", "predictions_sha256", "records_sha256"):
        require(re.fullmatch("[0-9a-f]{64}", receipt.get(field, "")) is not None, "Invalid upstream digest.")
    return receipt


def verified_row(line, record_line, pdf_dir, ledger, inputs, prepare=None):
    record = json.loads(record_line)
    require(canonical(record) == record_line and type(record) is dict and
            record.keys() == {"id", "pdf_sha256", "disposition", "extraction_sha256", "ledger_sha256"},
            "Malformed upstream invoice record.")
    invoice_id, encoded, disposition = next(csv.reader([line.decode("utf-8")], strict=True))
    require(re.fullmatch(r"doc-[0-9a-f]{12}", invoice_id) and record["id"] == invoice_id and
            disposition == record["disposition"] and disposition in ("pay", "not_pay"), "Invoice identity differs.")
    extraction = json.loads(encoded)
    if inputs is not None:
        inputs.validate_extraction(extraction)
    flags = ledger.flags(extraction)
    if inputs is not None:
        inputs.validate_ledger(flags)
    pdf = read_file(pdf_dir / (invoice_id + ".pdf"), 32 << 20)
    require(canonical(extraction) == encoded.encode("utf-8") and digest(pdf) == record["pdf_sha256"]
            and digest(canonical(flags)) == record["ledger_sha256"]
            and digest(canonical(extraction)) == record["extraction_sha256"], "Invoice evidence differs.")
    prefix, comma, tail = line.rpartition(b",")
    require(comma and tail == disposition.encode("ascii"), "Expected a plain final disposition cell.")
    native_row = {"id": invoice_id, "extraction": extraction, "ledger": flags, "pdf_sha256": record["pdf_sha256"],
                  "extraction_sha256": record["extraction_sha256"], "flags_sha256": record["ledger_sha256"]}
    if prepare is not None:
        native_row["prompt"] = prepare(encoded, flags)
    return prefix + comma, native_row


def verified_rows(focused_dir, pdf_dir, ledger_path, inputs, ledger_class, expected_receipt=None, *, prepare=None):
    require(inputs is not None or prepare is not None, "A decision input validator is required.")
    raw = read_file(focused_dir / "receipt.json", 1 << 20)
    receipt_sha = digest(raw)
    require(expected_receipt is None or receipt_sha == expected_receipt, "Expected focused receipt digest differs.")
    receipt = upstream_receipt(raw)
    predictions = read_file(focused_dir / "predictions.csv", 32 << 20)
    records = read_file(focused_dir / "records.jsonl", 2 << 20)
    ledger_bytes = read_file(ledger_path, 64 << 20)
    require(digest(predictions) == receipt["predictions_sha256"] and digest(records) == receipt["records_sha256"]
            and digest(ledger_bytes) == receipt["ledger_sha256"], "Upstream file digest differs.")
    csv_lines, record_lines = predictions.split(b"\n"), records.split(b"\n")
    require(csv_lines[0] + b"\n" == HEADER and csv_lines[-1] == record_lines[-1] == b""
            and len(csv_lines) == receipt["rows"] + 2 and len(record_lines) == receipt["rows"] + 1,
            "Upstream records differ from the declared CSV order or row count.")
    with TemporaryDirectory() as work:
        capture = Path(work) / "ledger.sqlite"
        capture.write_bytes(ledger_bytes)
        ledger = ledger_class(capture)
        rows = [verified_row(line, record, pdf_dir, ledger, inputs, prepare)
                for line, record in zip(csv_lines[1:-1], record_lines[:-1], strict=True)]
    require(len({row["id"] for _, row in rows}) == len(rows), "Duplicate input invoice.")
    return HEADER, rows, receipt_sha


def verify_forecast(row, forecast, batch, protocol):
    require(all(forecast[key] == row[key] for key in batch.REFERENCES)
            and forecast["prompt_sha256"] == digest(canonical(batch.messages_for(row, protocol)))
            and forecast["forecast_sha256"] == digest(canonical({k: v for k, v in forecast.items()
                                                                if k != "forecast_sha256"})),
            "Native forecast provenance differs.")
    token = forecast["generated_token_id"]
    require(type(token) is int and token in ANSWERS and ANSWERS[token] == forecast["native_answer"]
            and protocol["tokens"][ANSWERS[token]] == forecast["disposition"]
            and forecast["completion_tokens"] == forecast["native_calls"] == 1,
            "Expected exactly one native constrained answer.")


def run(args):
    require(not os.path.lexists(args.output_dir), "Choose a new output directory.")
    batch, inputs, ledger_class = load_sources(args.source)
    protocol = batch.read_bound(args.source / "decision_protocol.json", batch.PROTOCOL_SHA)
    header, rows, receipt_sha = verified_rows(args.focused_dir, args.pdf_dir, args.ledger, inputs, ledger_class,
                                             getattr(args, "focused_receipt_sha256", None))
    native = batch.NativeModel(args.snapshot, "cpu-bf16", 24)
    answers = batch.answer_ids(native.tokenizer, protocol)
    require(answers == ANSWERS, "Pinned native answer token IDs differ.")
    predictions = bytearray(header)
    records = bytearray()
    for prefix, row in rows:
        forecast = batch.generate_one(native, row, protocol, answers)
        verify_forecast(row, forecast, batch, protocol)
        predictions.extend(prefix + forecast["disposition"].encode("ascii") + b"\n")
        records.extend(canonical(forecast) + b"\n")
    receipt = {"schema": 1, "method": "sponsor_local_raw_70b", "upstream_receipt_sha256": receipt_sha,
               "rows": len(rows), "native_calls": len(rows), "source_revision": SERVICE_REVISION,
               "model": batch.MODEL, "revision": batch.REVISION, "checkpoint_manifest_sha256": batch.MANIFEST_SHA,
               "protocol_sha256": batch.PROTOCOL_SHA, "profile": "cpu-bf16", "threads": 24,
               "answer_token_ids": {"Y": 1089, "N": 1078}, "predictions_sha256": digest(predictions),
               "records_sha256": digest(records)}
    publish(args.output_dir, {"predictions.csv": bytes(predictions), "records.jsonl": bytes(records),
                              "receipt.json": canonical(receipt) + b"\n"})
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("focused-dir", "pdf-dir", "ledger", "snapshot", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--source", type=Path, default=Path("/opt/foster70-source"))
    parser.add_argument("--focused-receipt-sha256", help="Independent SHA-256 of the accepted 8B receipt.")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        receipt = run(args)
    except Exception:
        parser.exit(2, "70B review failed. Check input receipts, pinned sources, BF16 hardware and output path.\n")
    print(json.dumps({"rows": receipt["rows"], "predictions_sha256": receipt["predictions_sha256"]}))


if __name__ == "__main__":
    main()
