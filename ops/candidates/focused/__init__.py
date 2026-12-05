"""Reread missing supplier UID and creditor IBAN from the original, visible invoice."""

from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
ENTRY = HERE.parents[2]
FOCUSED_SOURCE = ENTRY / "ops" / "reproduction" / "focused-source"
EVIDENCE = FOCUSED_SOURCE / "evidence"
SOURCE_DIGEST = "f8868980172fea3867c943e221a28251f713bca2a648516bcfdd2340e2eac05f"
RUNTIME_FILES = {
    "offline/config.py": "0c160299b86f99ee48272737e5cfe4bc3f05f503042341f2b4bc64ebb55e937c",
    "offline/adapter.py": "a9fa8f58fffc35a8d2bb4fe878ea94201a363bcf91c84f07c08e0900cc1667c0",
    "offline/ledger.py": "b1b7aad33183782e48f96a8a1218beaa508d0d66ff1dffed57dcfe51188a2b44",
    "offline/pages.py": "db3b13b0a0e2869c413b0324b917d7e221eaa59c22c5e6f9b3249bf6250d3d1d",
    "offline/runner_client.py": "39b43582d0978c8409dda5c83c73edd3b279bf19d0f281518b6d6904744010ed",
    "offline/supplier_uid.py": "e898599a6920447cd05962f6fe10767fd840bc72d8a480d4d3e5951396f2e1c6",
    "offline/run.py": "e72d835324330018f7d57506a4b3e0a47aa1ba24f2cd235142700388709776ef",
    "worker/dates.py": "f97d64fc5ede1f5528e51c26866d9f8ab9964f118755040506a7d3231d228939",
    "worker/grounded.py": "16020c2a0c356d318f058b25d481fd6f686fbe0a6759d1522a5153d5c0b2dc30",
    "worker/date_recovery.py": "a05bd5d5cbacaf7bfb48f2a924ffd422763dd5d83570999160a28347cedc1c9c",
    "worker/short_years.py": "bca2e45a519a0c1b2a6ed0f29a2efe83536fa87aeb6ca733cc12872e9be24e7e",
    "worker/date_review.py": "a8e23ef60befffd7f9a8760073b5cd6bee6fe33ee2395595230062242f0d23b1",
}


def source_fingerprints():
    """Verify the registered readers and their local offline and native dependencies."""
    inventory = FOCUSED_SOURCE / "source-inventory.json"
    source = json.loads(inventory.read_bytes())
    files = source["files"]
    canonical = json.dumps(files, separators=(",", ":"), sort_keys=True).encode()
    if source["source_sha256"] != SOURCE_DIGEST or sha256(canonical).hexdigest() != SOURCE_DIGEST:
        raise ValueError("Focused source inventory differs from the registered release.")
    expected = {ENTRY / name: value for name, value in RUNTIME_FILES.items()}
    for name in ("geometry_roles.py", "printed_candidates.py", "adjudicate.py", "render_export.py"):
        expected[EVIDENCE / name] = files[name]
    for path, fingerprint in expected.items():
        if sha256(path.read_bytes()).hexdigest() != fingerprint:
            raise ValueError(f"Unexpected focused reader source for {path.name}.")
    return {path.relative_to(ENTRY).as_posix(): fingerprint for path, fingerprint in expected.items()}


def _load_frozen_modules(sources):
    # Original image modules use bare imports. Bind them only during single-threaded startup.
    missing = object()
    previous, modules = {}, {}
    try:
        for relative in sources:
            path = ENTRY / relative
            name = path.stem
            current = sys.modules.get(name)
            if current is None or getattr(current, "__file__", None) != str(path):
                previous[name] = sys.modules.get(name, missing)
                spec = spec_from_file_location(name, path)
                if spec is None or spec.loader is None:
                    raise ValueError(f"Cannot load frozen module {path.name}.")
                current = module_from_spec(spec)
                sys.modules[name] = current
                spec.loader.exec_module(current)
            if Path(current.__file__).resolve() != path:
                raise ValueError(f"Unexpected origin for {path.name}.")
            modules[name] = current
    finally:
        for name, original in previous.items():
            if original is missing:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original
    return modules["adjudicate"], modules["render_export"], modules["pages"].MAX_PDF_BYTES


SOURCES = source_fingerprints()
adjudicate, render_export, MAX_PDF_BYTES = _load_frozen_modules(SOURCES)


def select_fields(pdf_bytes, baseline, native, scratch, *, invoice_id):
    """Review the two registered fields. Return the canonical extraction and row-private receipt."""
    if not isinstance(invoice_id, str) or not re.fullmatch(r"doc-[a-f0-9]{12}", invoice_id):
        raise ValueError("Expected an organizer-format invoice ID.")
    if not isinstance(pdf_bytes, bytes) or not 0 < len(pdf_bytes) <= MAX_PDF_BYTES:
        raise ValueError("Expected a nonempty bounded source PDF.")
    pdf_hash = sha256(pdf_bytes).hexdigest()
    with TemporaryDirectory(dir=Path(scratch).resolve(strict=True), prefix="focused-") as temporary:
        folder = Path(temporary)
        pdf = folder / "input.pdf"
        with pdf.open("xb") as handle:
            handle.write(pdf_bytes)
        capture = render_export.render_evidence(pdf, folder)
    if capture["pdf_sha256"] != pdf_hash or capture["qr_status"] != "unexamined":
        raise ValueError("Focused capture differs from its registered PDF or reading mode.")
    revised, reviews = adjudicate.adjudicate_fields(native, baseline, capture)
    read_crops = {
        (page["page"], tuple(cell["crop_box"]))
        for page in capture["pages"] for rows in page["modes"].values()
        for row in rows for cell in row["segments"]
        if cell["crop_status"] in {"read", "unreadable", "read_failure"}
    }
    fields = {}
    generation = dict.fromkeys(adjudicate.COUNTERS, 0)
    for field, review in reviews.items():
        metering = review.get("generation", {})
        if metering and (metering["prompt_tokens"] <= 0 or metering["generation_s"] <= 0):
            raise ValueError("Incomplete native focused-field metering.")
        for counter, value in metering.items():
            generation[counter] += value
        fields[field] = {
            "status": review["status"], "verdict": review["verdict"], "calls": review["model_calls"],
            "candidate_count": review["candidate_count"],
            "evidence_sha256": adjudicate.digest(review["evidence"]) if review["evidence"] else None,
        }
    return revised, {
        "fields": fields, "page_count": capture["page_count"], "crop_count": len(read_crops),
        "capture_sha256": adjudicate.digest(capture), "qr_status": capture["qr_status"],
        "native_calls": generation["calls"], "generation": generation,
    }
