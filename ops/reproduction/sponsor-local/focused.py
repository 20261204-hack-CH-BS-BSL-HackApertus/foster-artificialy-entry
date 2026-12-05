"""Run a fresh R8-style first stage and the historical focused reader on local invoices."""
from contextlib import contextmanager
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys
from threading import Thread
from types import SimpleNamespace


REPRODUCTION = Path(__file__).resolve().parent.parent
ENTRY = Path("/opt/foster")
SELFHOST = Path("/opt/selfhost")
EVIDENCE = REPRODUCTION / "focused-source/evidence"
PROMPT_LOCK = REPRODUCTION / "focused-production/prompt/expected.json"
TEMPLATE = REPRODUCTION / "focused-production/restore/combined_run.py.tmpl"
LOCK_SHA = "92502deec876ef71c940ce69d14a74550c1d6bac7e1c755067ee0efd0e4fe203"
TEMPLATE_SHA = "b75371cb35cacb6dbf66c80ea140bd537fd40d9e1a76d884272215a4d78483fd"
BASE_FILES = (
    "offline/run.py", "offline/runner_client.py", "service/server.py", "selfhost/job.py",
    "worker/grounded.py", "worker/dates.py", "worker/date_recovery.py", "worker/short_years.py",
    "worker/currency_evidence.py", "worker/currency_review.py", "worker/payable_markers.py",
    "worker/currency_final.py", "worker/date_options.py", "worker/invoice_date.py",
)
BASE_SHA = "ac2e2ba832f71de336973f1d7fc360c11ceb075a49ddd4d1395c7ef0f63b23c3"
PROFILE = {
    "model": "swiss-ai/Apertus-v1.5-8B",
    "revision": "1519de0ae7f3d114879291810a58259966f64c99",
    "manifest_sha256": "267c7c5bc55ea0b30c6f2148bf0a8c172143524ee112d8cec6fa9ebbb59705e4",
    "device": "Tesla T4", "quantization": "NF4-double", "dtype": "float32", "context_tokens": 4096,
}


def source_path(relative):
    path = Path(relative)
    if path.parts[:2] == ("ops", "reproduction"):
        return REPRODUCTION.joinpath(*path.parts[2:])
    if path.parts[0] == "selfhost":
        return SELFHOST.joinpath(*path.parts[1:])
    return ENTRY / path


def verify_sources():
    raw = PROMPT_LOCK.read_bytes()
    if sha256(raw).hexdigest() != LOCK_SHA or sha256(TEMPLATE.read_bytes()).hexdigest() != TEMPLATE_SHA:
        raise ValueError("Focused production source lock changed.")
    for path, digest in json.loads(raw)["entry_file_sha256"].items():
        if sha256(source_path(path).read_bytes()).hexdigest() != digest:
            raise ValueError("Installed focused inference source changed.")
    baseline = {p: sha256(source_path(p).read_bytes()).hexdigest() for p in BASE_FILES}
    encoded = json.dumps(baseline, sort_keys=True, separators=(",", ":")).encode()
    if sha256(encoded).hexdigest() != BASE_SHA:
        raise ValueError("Installed first-stage inference source changed.")


def load_pipeline():
    verify_sources()
    # The runtime's historical modules use absolute, top-level imports.
    sys.path[:0] = list(map(str, (EVIDENCE, ENTRY / "worker", ENTRY / "offline", ENTRY / "service", SELFHOST)))
    # Import the frozen template as a library. Its three location placeholders occur solely
    # in the unused Azure dispatch path. Its inference and row verification need no replacement.
    production = SimpleNamespace(**runpy.run_path(str(TEMPLATE), run_name="_sponsor_focused_production"))
    from batch import predict, select_field_r7

    return production, predict, select_field_r7


def predict_document(production, first_predict, first, focused, doc_id, pdf, pdf_sha256, ledger, scratch):
    gate = first.client.request_gate
    if gate.poisoned:
        raise RuntimeError("An earlier native request is unsettled.")
    start = production.counters(first.native)
    first.history.clear()
    extraction, disposition, status, pages, flags, uid = first_predict(first, ledger, pdf, scratch)
    if status != "accepted" or disposition not in production.DECISIONS or gate.poisoned:
        raise ValueError("First-stage invoice inference did not complete.")
    generation = production.generation_delta(start, production.counters(first.native), production.COUNTERS, settled=True)
    production.verify_generation(generation, positive=True)
    if generation["calls"] < 2 or not pages or any(page != {"page": n, "source": "ocr"}
                                                   for n, page in enumerate(pages, 1)):
        raise ValueError("First-stage OCR or native accounting is incomplete.")
    if (production.validate_extraction(extraction) != extraction
            or production.canonical(flags) != production.canonical(ledger.flags(extraction))):
        raise ValueError("First-stage extraction or ledger evidence is inconsistent.")

    baseline = {"id": doc_id, "pdf_sha256": pdf_sha256, "extraction": extraction, "disposition": disposition,
                "pages": pages, "lookup": flags, "supplier_uid": uid, "generation": generation,
                "recovery": list(first.history)}
    item = {"id": doc_id, "split": "sponsor", "pdf_sha256": pdf_sha256,
            "source_checkpoint_sha256": production.digest(production.canonical(baseline))}
    row = production.predict_one(item, extraction, pdf, scratch, production.FIELDS, ledger, focused)
    return {"id": doc_id, "pdf_sha256": pdf_sha256, "status": row["status"], "extraction": row["extraction"],
            "disposition": row["disposition"], "ledger": ledger.flags(row["extraction"]),
            "baseline_extraction_sha256": production.digest(production.canonical(extraction)),
            "focused": {"baseline": baseline, "result": row}}


@contextmanager
def open_predictor(snapshot):
    production, first_predict, selector = load_pipeline()
    if any(path.is_symlink() or not path.is_file() for path in Path(snapshot).iterdir()):
        raise ValueError("Mount regular files for the official 8B snapshot.")
    native = production.NativeModel(Path(snapshot), already_verified=False)
    if any(native.metadata.get(k) != v for k, v in PROFILE.items()):
        raise ValueError("The local model differs from the focused T4 profile.")
    with production.make_batch_server(native) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = production.BatchApertus(server, production.MODEL_ID)
            first = production.RecoveringApertus(client, native, field_selector=selector)
            focused = production.RecoveringApertus(client, native)
            yield partial(predict_document, production, first_predict, first, focused)
        finally:
            if not server.request_gate.poisoned:
                server.shutdown()
                thread.join()
