"""Run the registered R8 disposition on one revised extraction and the supplied ledger."""

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from threading import Thread


ENTRY = Path(__file__).resolve().parents[2]
SOURCE_SHA256 = {
    "offline/adapter.py": "a9fa8f58fffc35a8d2bb4fe878ea94201a363bcf91c84f07c08e0900cc1667c0",
    "offline/config.py": "0c160299b86f99ee48272737e5cfe4bc3f05f503042341f2b4bc64ebb55e937c",
    "offline/ledger.py": "b1b7aad33183782e48f96a8a1218beaa508d0d66ff1dffed57dcfe51188a2b44",
    "service/model.py": "6955a3d817b90b080a720802aa2f219cdcdca496b20818ecad2804874a5d8a41",
    "service/server.py": "43afa505588ad500e4836f7db932bec44e7b42894007a96b92f33d3ca5dfdb57",
    "worker/batch_transport.py": "6a1cd3aff940f52c798dc0e7cb14b4fffe6dc7ae2735c6707dfb6b2c7d12696d",
    "worker/recovery.py": "3dc6e1a2cd4c6bead9cea6032cf3404fe0e0ea9e3bc4b4a0a350d58fde296d97",
}


def verify_sources():
    for name, expected in SOURCE_SHA256.items():
        if sha256((ENTRY / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Registered R8 source differs for {name}.")


verify_sources()
sys.path[:0] = [str(ENTRY / part) for part in ("offline", "service", "worker")]
from adapter import validate_extraction
from batch_transport import BatchApertus, generation_delta, make_batch_server
from ledger import Ledger
from model import MANIFEST_SHA256, MODEL_ID, REVISION, NativeModel
from recovery import RecoveringApertus

for _name in SOURCE_SHA256:
    if Path(sys.modules[Path(_name).stem].__file__).resolve() != ENTRY / _name:
        raise ImportError(f"Unexpected loaded module for {_name}.")


COUNTERS = ("calls", "eos_stops", "length_stops", "prompt_tokens", "generated_tokens", "generation_s")
POLICY = "original-r8"
MODEL_PROFILE = {
    "model": MODEL_ID, "revision": REVISION, "manifest_sha256": MANIFEST_SHA256,
    "device": "Tesla T4", "quantization": "NF4-double", "dtype": "float32",
}
OPTIONAL_FLAGS = {"paid_before_invoice_issue", "printed_uid_matches_vendor",
                  "printed_name_matches_vendor", "printed_iban_matches_vendor"}
LEDGER_LIMIT = 64 << 20


def wire_sha256(value):
    raw = json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return sha256(raw.encode("utf-8")).hexdigest()


def _validate_flags(flags):
    if (type(flags) is not dict or set(flags) != OPTIONAL_FLAGS | {"vendor_match_count", "blacklist_match"}
            or type(flags["vendor_match_count"]) is not int or flags["vendor_match_count"] < 0
            or type(flags["blacklist_match"]) is not bool
            or any(flags[key] is not None and type(flags[key]) is not bool for key in OPTIONAL_FLAGS)):
        raise ValueError("Expected typed flags from the invoice ledger.")


def verify_fresh(receipt, extraction, flags):
    """Bind a settled generation to the exact typed extraction and independently computed flags."""
    normalized = validate_extraction(extraction)
    _validate_flags(flags)
    if (type(receipt) is not dict or set(receipt) != {
            "disposition", "generation", "policy_id", "extraction_sha256", "flags_sha256"}
            or receipt["policy_id"] != POLICY or receipt["disposition"] not in ("pay", "not_pay")
            or wire_sha256(normalized) != wire_sha256(extraction)
            or receipt["extraction_sha256"] != wire_sha256(extraction)
            or receipt["flags_sha256"] != wire_sha256(flags)):
        raise ValueError("Fresh disposition does not bind the registered extraction, flags and policy.")
    measured = receipt["generation"]
    if type(measured) is not dict or set(measured) != set(COUNTERS):
        raise ValueError("Fresh disposition is missing its generation counters.")
    checked = generation_delta(dict.fromkeys(COUNTERS, 0), measured, COUNTERS, settled=True)
    if any(checked[key] <= 0 for key in ("calls", "prompt_tokens", "generated_tokens", "generation_s")):
        raise ValueError("Fresh disposition requires positive measured generation.")


@contextmanager
def decision_session(native):
    """Serve one in-process native model through the frozen loopback R8 recovery client."""
    with make_batch_server(native) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield RecoveringApertus(BatchApertus(server, MODEL_ID), native)
        finally:
            if not server.request_gate.poisoned:
                server.shutdown()
                thread.join(timeout=10)
                if thread.is_alive():
                    raise RuntimeError("R8 loopback server did not stop.")


def fresh_decision(r8, ledger, revised):
    """Generate once for this branch, including the registered native recovery on malformed JSON."""
    if wire_sha256(validate_extraction(revised)) != wire_sha256(revised):
        raise ValueError("The disposition requires the complete canonical extraction.")
    flags = ledger.flags(revised)
    _validate_flags(flags)
    before = {key: r8.native.metadata[key] for key in COUNTERS}
    r8.history.clear()
    outcome = r8.decide(revised, flags)
    settled = not r8.client.request_gate.poisoned
    if not settled:
        raise ValueError("R8 disposition generation did not settle.")
    delta = generation_delta(before, r8.native.metadata, COUNTERS, settled=settled)
    receipt = {"disposition": outcome, "generation": delta, "policy_id": POLICY,
               "extraction_sha256": wire_sha256(revised), "flags_sha256": wire_sha256(flags)}
    verify_fresh(receipt, revised, flags)
    return flags, receipt


def verified_ledger(path, expected_sha256, workdir):
    """Materialize the exact authorized SQLite main file before reading its in-memory indexes."""
    path = Path(path)
    if (not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256)
            or not path.is_file() or not 0 < path.stat().st_size <= LEDGER_LIMIT):
        raise ValueError("A bounded SQLite ledger and its SHA-256 are required.")
    with path.open("rb") as source:
        raw = source.read(LEDGER_LIMIT + 1)
    if len(raw) > LEDGER_LIMIT or sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("The ledger does not match the authorized input digest.")
    with TemporaryDirectory(dir=workdir) as tmp:
        snapshot = Path(tmp) / "ledger.sqlite"
        snapshot.write_bytes(raw)
        snapshot.chmod(0o400)
        return Ledger(snapshot)


@dataclass(frozen=True)
class Runtime:
    native: NativeModel
    ledger: Ledger
    r8: RecoveringApertus
    model_profile: dict
    ledger_sha256: str


@contextmanager
def open_runtime(snapshot, ledger_path, *, expected_ledger_sha256, workdir):
    ledger = verified_ledger(ledger_path, expected_ledger_sha256, workdir)
    native = NativeModel(snapshot, manifest=ENTRY / "selfhost/checkpoint.json")
    if any(native.metadata.get(key) != value for key, value in MODEL_PROFILE.items()):
        raise ValueError("The registered run requires Apertus NF4 with FP32 compute on Tesla T4.")
    with decision_session(native) as r8:
        yield Runtime(native, ledger, r8, {"execution": "native_apertus", **MODEL_PROFILE}, expected_ledger_sha256)
