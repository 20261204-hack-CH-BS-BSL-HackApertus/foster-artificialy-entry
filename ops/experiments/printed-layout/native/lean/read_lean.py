"""Reread a printed invoice number and issue date with the registered Apertus selector."""

import argparse
from hashlib import sha256
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
SOURCE_SHA256 = {
    "lean.py": "1f3968106bb17045cd396f325d352d7a3db643d659c9342056b26fae7f76e72a",
    "role_geometry.py": "9e04f3a3726fa113e01759c0cb23cbd15a5c768409863f81e03f09e4a21b7d77",
}
for filename, expected in SOURCE_SHA256.items():
    if sha256((HERE / filename).read_bytes()).hexdigest() != expected:
        raise ValueError(f"Frozen lean source differs in {filename}.")

sys.path.insert(0, str(HERE.parent))
import read_invoice
from model_forward import PromptBudgetError

sys.path.insert(0, str(HERE))
import lean


def select_document(doc, prior, forward):
    key = doc["id"]
    index = {key: doc}
    plans = lean.production_plan(index, geometry="registered")
    votes = []
    for plan in plans:
        prompt = plan["prompt"]
        fingerprint = lean.fingerprint(prompt)
        try:
            vote = forward(prompt, len(plan["order"]))
        except PromptBudgetError:
            votes.append({"prompt_sha256": fingerprint, "status": "prompt_budget"})
        else:
            votes.append({**vote, "prompt_sha256": fingerprint})
    selected, audits = lean.apply_predictions(index, {key: prior}, plans, votes, geometry="registered")
    return selected[key], audits[key]


def run(pdf, baseline, snapshot, output):
    if os.path.lexists(output):
        raise FileExistsError("Output already exists.")
    pdf_raw = read_invoice.read_bytes(pdf, read_invoice.extract.MAX_BYTES)
    pdf_hash = sha256(pdf_raw).hexdigest()
    baseline_raw = read_invoice.read_bytes(baseline, 2 << 20)
    prior = read_invoice.read_baseline(baseline_raw, pdf_hash)
    with TemporaryDirectory(prefix=".lean-page-", dir=output.parent) as folder:
        document = read_invoice.capture_document(pdf_raw, Path(folder))
    forward, model = read_invoice.open_forward(snapshot)
    selected, audit = select_document(document, prior, forward)
    if read_invoice.validate_extraction(selected) != selected:
        raise ValueError("Native selection produced an invalid invoice extraction.")
    ballots = [vote for field in audit.values() for vote in field["forwards"]]
    chosen = sum(field["action"] == "selected_printed_value" for field in audit.values())
    sources = dict(read_invoice.SOURCES)
    for name, value in SOURCE_SHA256.items():
        sources[(HERE / name).relative_to(read_invoice.ENTRY).as_posix()] = value
    read_invoice.write_private_result(output, {
        "format": "foster-printed-layout-lean-v1", "pdf_sha256": pdf_hash,
        "baseline_sha256": sha256(baseline_raw).hexdigest(), "source_sha256": sources,
        "model": model, "fields": list(lean.FIELDS), "geometry": "registered",
        "extraction": selected, "audit": audit, "metrics": {
            "pages": document["pages"], "ocr_lines": len(document["lines"]), "forwards": len(ballots),
            "prompt_tokens": sum(vote["prompt_tokens"] for vote in ballots),
            "selected_fields": chosen, "retained_fields": len(audit) - chosen,
        },
    })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", required=True, type=Path, help="source PDF")
    parser.add_argument("--baseline", required=True, type=Path, help="native extraction checkpoint for this PDF")
    parser.add_argument("--snapshot", required=True, type=Path, help="verified local model directory")
    parser.add_argument("--output", required=True, type=Path, help="new private audit and extraction JSON")
    args = parser.parse_args(argv)
    try:
        run(args.pdf, args.baseline, args.snapshot, args.output)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
