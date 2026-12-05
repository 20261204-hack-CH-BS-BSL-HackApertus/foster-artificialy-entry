"""Prepare the first previously rehearsed fictional invoice and its private answer on Linux."""
import argparse
import csv
import ctypes
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


GENERATOR_COMMIT = "9586f8755f720bfc46225e9a8bd5a8d44106b5798b16792ee305664db7bff327"
GENERATOR_SHA256 = "4183f78be471f5758118ba5955a4c207c523696fd4e93ca7b0992bbb35ebba0c"
HISTORICAL_SOURCE_COMMIT = "3a7f5d2e0da44034139cb1fc1f45c631f8b5ab9305bd651914102ffb029be264"
HISTORICAL_RECEIPT_COMMIT = "449166d878258f9d228ca4ead975358371d79cdab1ba65f28217d21b408cecec"
HISTORICAL_RECEIPT_SHA256 = "3b43b1f3d7eb499293e1cb9bc3d1d24f75d0e388dab54fb76d55dca206a1e025"
ORIGINAL_IDS = ("doc-c00000000001", "doc-c00000000002")
ANSWER_HEADER = ["id", "extraction", "disposition"]


def digest(data):
    return sha256(data).hexdigest()


def checked_bytes(path, expected, label):
    data = path.read_bytes()
    if digest(data) != expected:
        raise ValueError(f"Historical digest mismatch for {label}.")
    return data


def csv_bytes(header, row):
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerows((header, row))
    return buffer.getvalue().encode("utf-8")


def write_file(path, data, mode=0o600):
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode), "wb") as stream:
        stream.write(data)


def publish(staged, destination):
    # RENAME_NOREPLACE keeps two preparers from overwriting each other's snapshot.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.renameat2(-100, os.fsencode(staged), -100, os.fsencode(destination), 1) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def prepare(generator, historical_receipt, output_dir):
    if not sys.platform.startswith("linux"):
        raise ValueError("Prepare the historical fixture on Linux with the rehearsal's SQLite build.")
    destination = output_dir.absolute()
    if destination != destination.resolve() or not destination.parent.is_dir() or os.path.lexists(destination):
        raise ValueError("Choose a fresh output directory beneath an existing resolved private directory.")

    source = checked_bytes(generator, GENERATOR_SHA256, "fixture generator")
    receipt = json.loads(checked_bytes(historical_receipt, HISTORICAL_RECEIPT_SHA256, "rehearsal receipt"))
    locks = receipt["fixtures"]
    with TemporaryDirectory(dir=destination.parent, prefix=".foster-fixture-") as temp:
        scratch = Path(temp)
        # Execute exactly the verified bytes. The authoring code and full answers never enter data/.
        pinned = scratch / "generator.py"
        write_file(pinned, source)
        original = scratch / "original"
        subprocess.run([sys.executable, "-I", "-B", str(pinned), "--output", str(original)],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        ledger = checked_bytes(original / "data/elsinore.sqlite", locks["ledger_sha256"], "original SQLite ledger")
        manifest = json.loads(checked_bytes(original / "fixture-manifest.json", locks["manifest_sha256"],
                                             "original two-invoice manifest"))
        hashes = manifest["sha256"]
        pdf_names = [f"data/test/{invoice_id}.pdf" for invoice_id in ORIGINAL_IDS]
        csv_locks = {"data/test/ids.csv": locks["ids_sha256"], "data/submission.csv": locks["template_sha256"],
                     "expected.csv": locks["expected_answers_sha256"], "data/elsinore.sqlite": locks["ledger_sha256"]}
        if (set(hashes) != set(pdf_names) | set(csv_locks)
                or any(hashes[name] != value for name, value in csv_locks.items())
                or sorted(hashes[name] for name in pdf_names) != sorted(locks["pdf_sha256"])):
            raise ValueError("Original two-invoice membership differs from the rehearsal.")
        originals = {name: checked_bytes(original / name, expected, "authored fixture member")
                     for name, expected in hashes.items() if name != "data/elsinore.sqlite"}
        ids = list(csv.reader(io.StringIO(originals["data/test/ids.csv"].decode(), newline="")))
        answers = list(csv.reader(io.StringIO(originals["expected.csv"].decode(), newline="")))
        if (ids != [["id"], *([invoice_id] for invoice_id in ORIGINAL_IDS)]
                or len(answers) != 3 or answers[0] != ANSWER_HEADER
                or [row[0] for row in answers[1:]] != list(ORIGINAL_IDS)):
            raise ValueError("Original answer and manifest order differ from the rehearsed cohort.")

        staged = scratch / "selected"
        staged.mkdir(mode=0o700)
        data = staged / "data"
        data.mkdir(mode=0o700)
        (data / "pdfs").mkdir(mode=0o700)
        (staged / "verify").mkdir(mode=0o700)
        selected_ids = csv_bytes(ids[0], ids[1])
        selected_expected = csv_bytes(answers[0], answers[1])
        selected_pdf = originals[pdf_names[0]]
        write_file(data / "ids.csv", selected_ids)
        write_file(data / "pdfs" / (ORIGINAL_IDS[0] + ".pdf"), selected_pdf)
        write_file(data / "ledger.sqlite", ledger)
        write_file(staged / "verify/expected.csv", selected_expected)
        fixture = {
            "schema_version": 1, "cohort": "known_authored_brev_first", "rows": 1, "selected_index": 0,
            "generator_commit": GENERATOR_COMMIT, "historical_source_commit": HISTORICAL_SOURCE_COMMIT,
            "historical_receipt_commit": HISTORICAL_RECEIPT_COMMIT,
            "generator_sha256": GENERATOR_SHA256, "historical_receipt_sha256": HISTORICAL_RECEIPT_SHA256,
            "original_fixture_manifest_sha256": locks["manifest_sha256"],
            "original_expected_sha256": locks["expected_answers_sha256"], "original_ids_sha256": locks["ids_sha256"],
            "original_template_sha256": locks["template_sha256"], "pdf_sha256": digest(selected_pdf),
            "ledger_sha256": locks["ledger_sha256"], "manifest_sha256": digest(selected_ids),
            "expected_sha256": digest(selected_expected),
        }
        write_file(staged / "fixture.json", (json.dumps(fixture, indent=2, sort_keys=True) + "\n").encode(), 0o644)
        publish(staged, destination)
    return fixture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generator", type=Path, required=True)
    parser.add_argument("--historical-receipt", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        fixture = prepare(args.generator, args.historical_receipt, args.output_dir)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        if isinstance(error, ValueError):
            parser.exit(1, f"{error}\n")
        parser.exit(1, "Fixture preparation failed. Check the local Python, SQLite and filesystem.\n")
    print(json.dumps({"rows": fixture["rows"], "manifest_sha256": fixture["manifest_sha256"]}, sort_keys=True))


if __name__ == "__main__":
    main()
