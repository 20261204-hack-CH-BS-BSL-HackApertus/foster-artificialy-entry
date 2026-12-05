"""Apply the released Foster-One residual to accepted sponsor-local invoices for human review."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from decision70 import LEDGER_MODULE, LEDGER_SOURCE_SHA, read_file, require, verified_module, verified_rows
from sponsor_io import canonical, digest, publish


SOURCE_REVISION = "d83f8ad32a53ef0aedd3f340412627b3445abda6a4320d233af4627428358e50"
HUB_REVISION = "1f28be7efe9697707d856f32a9e059b1c0295251"
PROMPT_SOURCE = {
    "candidate.py": "0de29309e8c1d00697f57ec75f4089bb5b3ed5010785a91274e1853486d79de1",
    "native.py": "2282001cd49915805e0da8a74b819df095f0364886b840616fe2ffb29d03d557",
}
HUB_FILES = {
    "predict.py": "b6c0061fd8bebb28a80f822c414fa7ce2751609db1ada9f5cded680ecab16a2e",
    "adaptation.py": "abb082801e8767f8f156e0bea09fdd45fbc6de1676a8bc0b66e77b67822fbc08",
    "nf4_runtime.py": "5e0aea20384738efce11af6e71f412b25e2a416445fac6a66b35fb262bf92fa7",
    "base-manifest.json": "267c7c5bc55ea0b30c6f2148bf0a8c172143524ee112d8cec6fa9ebbb59705e4",
    "adapters/t4-nf4.safetensors": "4f0034171203ac9eee497b414473ac1ae2af77d9fb94eb4a50713474e918601f",
}
PROFILE = {"device": "Tesla T4", "quantization": "NF4-double", "dtype": "float32",
           "manifest_sha256": HUB_FILES["base-manifest.json"]}


def checked(path, expected):
    raw = read_file(path, 1 << 20)
    require(digest(raw) == expected, "Release source, weights or manifest fingerprint differs.")
    return raw


@contextmanager
def released_prompt(source):
    # The frozen helper resolves native.py next to itself. Give it only the two verified files.
    with TemporaryDirectory() as tmp:
        private = Path(tmp)
        for name, expected in PROMPT_SOURCE.items():
            (private / name).write_bytes(checked(source / name, expected))
        candidate = private / "candidate.py"
        yield verified_module(candidate, candidate.read_bytes())


@contextmanager
def released_forward(bundle, snapshot):
    files = {name: checked(bundle / name, expected) for name, expected in HUB_FILES.items()}
    with TemporaryDirectory() as tmp:
        private = Path(tmp)
        for name in ("base-manifest.json", "adapters/t4-nf4.safetensors"):
            target = private / name
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(files[name])
        adaptation = verified_module(bundle / "adaptation.py", files["adaptation.py"])
        runtime = verified_module(bundle / "nf4_runtime.py", files["nf4_runtime.py"])
        loader = verified_module(bundle / "predict.py", files["predict.py"],
                                 {"adaptation": adaptation, "nf4_runtime": runtime})
        weights = loader.read_head(private, "t4-nf4")
        native = loader.load_backbone(snapshot, private / "base-manifest.json", "t4-nf4")
        require(all(native.metadata.get(key) == value for key, value in PROFILE.items()),
                "Expected the registered Tesla T4 NF4 and FP32 profile.")
        def forward(prompt):
            result = loader.predict(native, weights, "t4-nf4", prompt)
            return result["base_margin"], result["margin"], result["input_tokens"], result["forward_seconds"]
        yield forward


def run(args):
    require(not os.path.lexists(args.output_dir), "Choose a fresh output directory.")
    require(isinstance(args.focused_receipt_sha256, str) and re.fullmatch("[0-9a-f]{64}", args.focused_receipt_sha256),
            "Supply the trusted focused receipt SHA-256.")
    ledger = verified_module(LEDGER_MODULE, checked(LEDGER_MODULE, LEDGER_SOURCE_SHA))
    with released_prompt(args.source) as candidate:
        # Construct each prompt from the verified PDF, original CSV extraction and recomputed as-of flags.
        header, rows, receipt_sha = verified_rows(args.focused_dir, args.pdf_dir, args.ledger, None, ledger.Ledger,
                                                  args.focused_receipt_sha256, prepare=candidate.head_prompt)
        predictions = bytearray(header)
        records = bytearray()
        tokens = 0
        with candidate.native.quiet_native(), released_forward(args.bundle, args.snapshot) as forward:
            for prefix, row in rows:
                result = candidate.native.predict({"sponsor": [(row["pdf_sha256"], row["prompt"])]}, receipt_sha, forward)
                require(result["native_forward_count"] == 1, "Expected one forward per invoice.")
                forecast = result["cohorts"]["sponsor"][0]
                record = {key: row[key] for key in ("id", "pdf_sha256", "extraction_sha256", "flags_sha256")}
                record.update({key: forecast[key] for key in ("prompt_sha256", "raw", "adapter")})
                records.extend(canonical(record) + b"\n")
                predictions.extend(prefix + forecast["adapter"].encode("ascii") + b"\n")
                tokens += result["prompt_tokens"]
        receipt = {"schema": 1, "method": "sponsor_local_trained_foster_one", "rows": len(rows),
                   "native_calls": len(rows), "prompt_tokens": tokens, "upstream_receipt_sha256": receipt_sha,
                   "source_revision": SOURCE_REVISION, "model": candidate.native.MODEL, "revision": candidate.native.REVISION,
                   "adapter_repository": "winsortf/foster-one", "adapter_revision": HUB_REVISION,
                   "adapter_sha256": candidate.native.WEIGHTS, "native_profile": PROFILE,
                   "predictions_sha256": digest(predictions), "records_sha256": digest(records)}
        publish(args.output_dir, {"predictions.csv": predictions, "records.jsonl": records,
                                  "receipt.json": canonical(receipt) + b"\n"})
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("focused-dir", "pdf-dir", "ledger", "snapshot", "source", "bundle", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--focused-receipt-sha256", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        receipt = run(args)
    except Exception:
        parser.exit(2, "Foster-One review failed. Check focused receipt, model files, hardware and output path.\n")
    print(json.dumps({"rows": receipt["rows"], "predictions_sha256": receipt["predictions_sha256"]}))


if __name__ == "__main__":
    main()
