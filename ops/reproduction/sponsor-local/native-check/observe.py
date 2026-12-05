"""Observe one real, offline focused8 run without changing its model, prompts or decisions."""
import argparse
from contextlib import contextmanager
from hashlib import file_digest, sha256
import json
from math import isclose, isfinite
import os
from pathlib import Path
import socket
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import monotonic


LOCAL = Path(__file__).resolve().parents[1]
COUNTERS = ("calls", "eos_stops", "length_stops", "prompt_tokens", "generated_tokens", "generation_s")
MODEL_FIELDS = ("model", "revision", "manifest_sha256", "native_class", "device", "dtype", "quantization",
                "context_tokens", "quantized_language_projections", "checked_finite_logits", "load_s")


def check(value):
    if not value:
        raise ValueError("Native observation condition failed.")


def subset(mapping, keys):
    return {key: mapping[key] for key in keys}


def file_sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def network_state(require_loopback):
    interfaces = sorted(name for _, name in socket.if_nameindex())
    check(interfaces and all(name.isascii() and name.isprintable() and len(name) <= 15 for name in interfaces))
    only_lo = interfaces == ["lo"]
    check(not require_loopback or only_lo)
    return {"interfaces": interfaces, "loopback_only": only_lo,
            "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE") == "1",
            "hf_hub_disable_telemetry": os.environ.get("HF_HUB_DISABLE_TELEMETRY") == "1"}


def verify_partition(total, pieces):
    for key in COUNTERS:
        values = [p[key] for p in [total, *pieces]]
        if key == "generation_s":
            check(all(type(v) in (float, int) and isfinite(v) and v >= 0 for v in values))
            check(isclose(values[0], sum(values[1:]), rel_tol=1e-10, abs_tol=1e-8))
        else:
            check(all(type(v) is int and v >= 0 for v in values) and values[0] == sum(values[1:]))


def instrument(row, native, production, start, end):
    base = row["focused"]["baseline"]
    result = row["focused"]["result"]
    check(row["status"] == result["status"] == "accepted" and base["generation"]["calls"] >= 2)
    check(1 <= len(base["pages"]) <= 30 and all(page == {"page": number, "source": "ocr"}
          for number, page in enumerate(base["pages"], 1)))
    base_gen = subset(base["generation"], COUNTERS)
    focused_gen = subset(result["generation"], COUNTERS)
    decision = subset(result["decision"]["generation"], COUNTERS)
    for part in (base_gen, focused_gen, decision):
        production.verify_generation(part, positive=True)
    fields = {}
    for key in production.FIELDS:
        review = result["field_review"][key]
        check(review["status"] in ("retained", "selected", "abstained"))
        calls = review["model_calls"]
        generation = subset(review["generation"], COUNTERS) if calls else dict.fromkeys(COUNTERS, 0)
        check(calls == generation["calls"] and (calls == 0) == (review["status"] == "retained"))
        if calls:
            production.verify_generation(generation, positive=True)
        fields[key] = {"status": review["status"], "generation": generation, "model_calls": calls}
    verify_partition(focused_gen, [decision, *(field["generation"] for field in fields.values())])
    observed = production.generation_delta(start, end, COUNTERS, settled=True)
    verify_partition(observed, [base_gen, focused_gen])
    production.verify_generation(observed, positive=True)
    memory = native.metadata["peak_gpu_allocated_bytes"]
    check(type(memory) is int and memory > 0)
    return {"source_pdf_sha256": row["pdf_sha256"], "baseline_extraction_sha256": row["baseline_extraction_sha256"],
            "final_extraction_sha256": result["decision"]["extraction_sha256"], "ledger_flags_sha256": result["flags_sha256"],
            "pages_ocr": len(base["pages"]), "peak_gpu_allocated_bytes": memory, "r8_generation": base_gen,
            "focused_generation": focused_gen, "focused_decision_generation": decision, "field_reviews": fields,
            "focused_field_calls": sum(field["model_calls"] for field in fields.values()), "total_generation": observed}


def publish_file(path, raw):
    parent = path.parent
    with NamedTemporaryFile(dir=parent, prefix=".native-observation-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
            os.link(temporary, path, follow_symlinks=False)
        finally:
            temporary.unlink(missing_ok=True)
    directory = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def run(args, state):
    started = monotonic()

    def progress(phase):
        print(json.dumps({"status": "progress", "phase": phase, "elapsed_seconds": round(monotonic() - started, 3)}),
              file=sys.stderr, flush=True)

    network = network_state(args.require_loopback_only)
    state["stage"] = "preflight"
    paths = (args.pdf_dir, args.ids, args.ledger, args.snapshot, args.output_dir, args.observation)
    check(all(path.is_absolute() and path.resolve() == path for path in paths))
    check(not os.path.lexists(args.observation) and args.observation.parent.is_dir()
          and not os.path.lexists(args.output_dir) and args.observation != args.output_dir)
    sys.path.insert(0, str(LOCAL))
    import sponsor_batch
    import focused

    open_predictor = focused.open_predictor
    if args.sealed_checkpoint_files:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from sealed_snapshot import open_predictor

    report = {"schema": 1, "method": "single_real_sponsor_local_focused8", "network": network,
              "snapshot_backing": "sealed_memfd_shards" if args.sealed_checkpoint_files else "regular_files",
              "source_sha256": {name: file_sha(path) for name, path in (
                  ("observe.py", Path(__file__)), ("focused.py", LOCAL / "focused.py"),
                  ("sponsor_batch.py", LOCAL / "sponsor_batch.py"))}}
    with TemporaryDirectory() as temp:
        manifest = Path(temp) / "ids.csv"
        ids_sha = sponsor_batch.snapshot(args.ids, manifest, 1 << 20)
        docs = sponsor_batch.select_docs(manifest, args.pdf_dir, test=False)
        check(len(docs) == 1)
        args.ids, args.template = manifest, None

        @contextmanager
        def observed_predictor(snapshot):
            state["stage"] = "model_load"
            progress("pre_load")
            load_start = monotonic()
            with open_predictor(snapshot) as predict:
                production, _, first, focused_reader = predict.args
                native = first.native
                check(type(native) is production.NativeModel and focused_reader.native is native
                      and first.client is focused_reader.client and native.device.type == "cuda")
                meta = subset(native.metadata, MODEL_FIELDS)
                check(all(meta[k] == v for k, v in focused.PROFILE.items())
                      and meta["native_class"] == type(native.model).__name__ == "Apertus1p5ForConditionalGeneration"
                      and meta["checked_finite_logits"] is True and meta["quantized_language_projections"] > 0
                      and 0 < meta["load_s"] < float("inf"))
                report["model"], report["model_context_open_seconds"] = meta, monotonic() - load_start
                progress("model_ready")

                def observe(*invoice):
                    state["stage"] = "inference"
                    check("invoice" not in report and invoice[0] == docs[0][0])
                    before = production.counters(native)
                    check(all(v == 0 for v in before.values()))
                    invoice_start = monotonic()
                    row = predict(*invoice)
                    invoice_elapsed = monotonic() - invoice_start
                    check(not first.client.request_gate.poisoned)
                    state["stage"] = "accounting"
                    report["invoice"] = instrument(row, native, production, before, production.counters(native))
                    report["invoice_wall_seconds"] = invoice_elapsed
                    progress("invoice_complete")
                    return row

                yield observe

        receipt = sponsor_batch.score_inputs(args, observed_predictor)
    state["stage"] = "publication"
    check(receipt["rows"] == receipt["accepted"] == 1 and receipt["manifest_sha256"] == ids_sha)
    disk_receipt = (args.output_dir / "receipt.json").read_bytes()
    check(json.loads(disk_receipt) == receipt and "invoice" in report)
    for filename, field in (("predictions.csv", "predictions_sha256"), ("records.jsonl", "records_sha256")):
        check(file_sha(args.output_dir / filename) == receipt[field])
    report["batch"] = subset(receipt, ("rows", "accepted", "manifest_sha256", "ledger_sha256",
                                        "predictions_sha256", "records_sha256"))
    report["batch_receipt_sha256"] = sha256(disk_receipt).hexdigest()
    progress("batch_scored")
    report["elapsed_seconds"] = monotonic() - started
    raw = sponsor_batch.canonical(report) + b"\n"
    publish_file(args.observation, raw)
    return sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("pdf-dir", "ids", "ledger", "snapshot", "output-dir", "observation"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--require-loopback-only", action="store_true")
    parser.add_argument("--sealed-checkpoint-files", action="store_true",
                        help="Verify six locked Linux memfds staged by the managed test guest.")
    args = parser.parse_args()
    os.umask(0o077)
    state = {"stage": "network"}
    try:
        digest = run(args, state)
    except Exception:
        parser.exit(2, json.dumps({"status": "failed", "stage": state["stage"]}) + "\n")
    print(json.dumps({"status": "completed", "observation_sha256": digest}))


if __name__ == "__main__":
    main()
