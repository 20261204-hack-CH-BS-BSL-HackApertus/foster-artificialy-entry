"""Exercise the portable reader on visible and painted-over PDF text."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


READER = Path(__file__).with_name("extract.py")
VIEWS = {"full-automatic", "full-sparse", "left-column", "right-column"}


def write_fictional_invoice(path):
    # The last rectangle covers the second reference in the rendered image.
    content = b"\n".join((
        b"BT /F1 22 Tf 48 735 Td (Orchard Paper Laboratory) Tj ET",
        b"BT /F1 18 Tf 48 660 Td (Invoice number: FCT-8206) Tj ET",
        b"BT /F1 16 Tf 48 560 Td (Total EUR 42.50) Tj ET",
        b"BT /F1 16 Tf 48 400 Td (Invoice number: HIDDEN-6049) Tj ET",
        b"0 g 38 388 350 35 re f",
    ))
    objects = (
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Count 1 /Kids [3 0 R] >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream",
    )
    document = bytearray(b"%PDF-1.4\n")
    offsets = []
    for index, obj in enumerate(objects, start=1):
        offsets.append(len(document))
        document.extend(f"{index} 0 obj\n".encode() + obj + b"\nendobj\n")
    start_xref = len(document)
    document.extend(f"xref\n0 {len(objects) + 1}\n".encode() + b"0000000000 65535 f \n")
    for offset in offsets:
        document.extend(f"{offset:010} 00000 n \n".encode())
    document.extend(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
                    f"startxref\n{start_xref}\n%%EOF\n".encode())
    path.write_bytes(document)


def read_invoice(pdf, destination):
    return subprocess.run(
        [sys.executable, str(READER), "--pdf", str(pdf), "--output", str(destination)],
        capture_output=True, timeout=180, text=True,
    )


class PrintedLayoutCommand(unittest.TestCase):
    def test_visible_reference_has_page_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pdf, destination = root / "fictional.pdf", root / "candidates.json"
            write_fictional_invoice(pdf)
            command = read_invoice(pdf, destination)
            self.assertEqual(command.returncode, 0, command.stderr)
            result = json.loads(destination.read_text(encoding="utf-8"))
            self.assertEqual(result["pages"], 1)
            self.assertEqual(len(result["views"]), 4)
            self.assertEqual(set(result["views"]), VIEWS)
            first = result["candidates"]["number"][0]
            self.assertEqual(first["value"], "FCT-8206")
            self.assertTrue(any("invoice number" in proof["text"].casefold()
                                for proof in first["evidence"]))
            for proof in first["evidence"]:
                self.assertEqual(proof["page"], 1)
                self.assertIn(proof["view"], VIEWS)
                left, top, right, bottom = proof["box"]
                self.assertTrue(0 <= left < right <= 1000)
                self.assertTrue(0 <= top < bottom <= 1000)
            self.assertNotIn("HIDDEN-6049", destination.read_text(encoding="utf-8"))
            self.assertEqual(set(root.iterdir()), {pdf, destination})

    def test_existing_output_remains_intact(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pdf, destination = root / "fictional.pdf", root / "existing.json"
            write_fictional_invoice(pdf)
            destination.write_bytes(b"preserve previous capture\n")
            command = read_invoice(pdf, destination)
            self.assertNotEqual(command.returncode, 0)
            self.assertEqual(destination.read_bytes(), b"preserve previous capture\n")
            self.assertEqual(set(root.iterdir()), {pdf, destination})


if __name__ == "__main__":
    unittest.main()
