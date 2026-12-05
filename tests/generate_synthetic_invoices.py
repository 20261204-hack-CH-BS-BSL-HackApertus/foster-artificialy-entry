"""Generate two authored PDF invoices and a synthetic ledger on the Ubuntu proof host."""
import argparse
import csv
import hashlib
import json
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path


# The two supplier names originate in Foster's authored workbench controls.
# All identifiers, payment details and invoice layouts below are synthetic.
CASES = (
    ("doc-c00000000001", "Cobalt Thimble Works", "CHE-000.000.017", "CT-204",
     "2026-04-06", "2026-05-06", "72.00", "000000000041", "42001", "pay"),
    ("doc-c00000000002", "Maple Lantern Studio", "CHE-000.000.025", "ML-307",
     "2026-04-12", "2026-05-12", "48.00", "000000000042", "42002", "not_pay"),
)


def fixture_iban(account):
    # Swiss-format test accounts use an all-zero institution identifier.
    bban = "00000" + account
    check = 98 - int(bban + "121700") % 97
    return f"CH{check:02d}{bban}"


def pdf_bytes(lines):
    # All glyphs are printable ASCII in the built-in Helvetica font.
    def pdf_string(line):
        escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        return ("(" + escaped + ") Tj").encode("ascii")

    text = b"BT /F1 16 Tf 30 TL 48 738 Td\n" + b"\nT* ".join(map(pdf_string, lines)) + b"\nET\n"
    objects = (
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        f"<< /Length {len(text)} >>\nstream\n".encode("ascii") + text + b"endstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    )
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, obj in enumerate(objects, 1):
        offsets.append(len(pdf))
        pdf.extend(f"{number} 0 obj\n".encode("ascii") + obj + b"\nendobj\n")
    xref = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for offset in offsets:
        pdf.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    pdf.extend(f"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("ascii"))
    return bytes(pdf)


def write_csv(path, header, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def generate(destination):
    if destination.exists() or destination.is_symlink() or destination.parent.resolve(strict=True) != destination.parent:
        raise ValueError("Select a new output directory inside an existing resolved workspace.")
    with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
        base = Path(staging) / "fixtures"
        base.mkdir(mode=0o700)
        data = base / "data"
        data.mkdir()
        docs = data / "test"
        docs.mkdir()
        truth = []
        with closing(sqlite3.connect(data / "elsinore.sqlite")) as db, db:
            db.executescript("""
                CREATE TABLE vendors(vendor_key INTEGER, name TEXT, uid TEXT, iban TEXT);
                CREATE TABLE blacklist(name TEXT, uid TEXT, iban TEXT);
                CREATE TABLE paid_invoices(vendor_key INTEGER, invoice_number TEXT, paid_on TEXT);
            """)
            for key, case in enumerate(CASES, 1):
                doc, name, uid, number, issued, due, amount, account, reference, decision = case
                iban = fixture_iban(account)
                db.execute("INSERT INTO vendors VALUES (?, ?, ?, ?)", (key, name, uid, iban))
                if decision == "not_pay":
                    db.execute("INSERT INTO blacklist VALUES (?, ?, ?)", (name, uid, iban))
                printed = [
                    "INVOICE", f"Supplier: {name}", f"Supplier UID: {uid}", f"Invoice number: {number}",
                    f"Issue date: {issued}", f"Due date: {due}", "Currency: CHF",
                    f"Subtotal: CHF {amount}", f"Total: CHF {amount}", f"IBAN: {iban}",
                    f"Payment reference: {reference}",
                ]
                (docs / f"{doc}.pdf").write_bytes(pdf_bytes(printed))
                extraction = {
                    "number": number, "issued_on": issued, "due_on": due, "currency": "CHF",
                    "issuer": {"name": name, "uid": uid, "address": dict.fromkeys(
                        ("street", "house_number", "zip", "city", "country"))},
                    "subtotal": float(amount), "total": float(amount),
                    "payment": {"iban": iban, "reference": reference},
                }
                truth.append((doc, json.dumps(extraction, separators=(",", ":")), decision))
        header = ["id", "extraction", "disposition"]
        write_csv(docs / "ids.csv", ["id"], ((c[0],) for c in CASES))
        write_csv(data / "submission.csv", header, ((c[0], "", "") for c in CASES))
        write_csv(base / "expected.csv", header, truth)
        (base / "expected.csv").chmod(0o600)
        # Bind-mounted child paths must be readable by the image's UID 65534.
        for file in data.rglob("*"):
            file.chmod(0o755 if file.is_dir() else 0o444)
        data.chmod(0o755)
        hashes = {str(f.relative_to(base)): hashlib.sha256(f.read_bytes()).hexdigest()
                  for f in sorted(base.rglob("*")) if f.is_file()}
        info = {"source": "two independently authored synthetic invoices", "pdf_count": 2,
                "truth_counts": {"pay": 1, "not_pay": 1}, "sha256": hashes}
        (base / "fixture-manifest.json").write_text(json.dumps(info, sort_keys=True, indent=2) + "\n")
        base.rename(destination)
    print("Created two synthetic PDFs, one ledger, and separate input and expected CSVs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    generate(parser.parse_args().output.absolute())
