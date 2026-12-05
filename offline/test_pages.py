"""End-to-end fixtures with invented text, including one real raster-only page."""

import re
import subprocess
import tempfile
import unittest
import zlib
from pathlib import Path

from pages import PageReadError, extract_pages


def stream(content, attributes=b""):
    return (b"<< " + attributes + b" /Length " + str(len(content)).encode()
            + b" >>\nstream\n" + content + b"\nendstream")


def fixture_pdf(path, raster=None, header=b"", overlay=b"", cropped=False):
    kids = "3 0 R 6 0 R" if raster else "3 0 R"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Count {2 if raster else 1} /Kids [{kids}] >>".encode(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 500 220] "
        + (b"/CropBox [0 90 500 220] " if cropped else b"")
        + b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        stream(b"BT /F1 22 Tf 25 155 Td (BASIL INVENTED INVOICE) Tj "
               b"0 -48 Td (Example supplier document) Tj ET\n" + overlay),
    ]
    if raster:
        width, height, pixels = raster
        attrs = (f"/Type /XObject /Subtype /Image /Width {width} /Height {height} "
                 "/ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode").encode()
        overlay = b"BT /F1 11 Tf 16 200 Td (" + header + b") Tj ET" if header else b""
        objects.extend([
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 500 220] "
            b"/Resources << /XObject << /I 7 0 R >> /Font << /F1 4 0 R >> >> /Contents 8 0 R >>",
            stream(zlib.compress(pixels), attrs),
            stream(b"q 500 0 0 220 0 0 cm /I Do Q\n" + overlay),
        ])
    data = bytearray(b"%PDF-1.4\n")
    offsets = []
    for index, obj in enumerate(objects, 1):
        offsets.append(len(data))
        data.extend(f"{index} 0 obj\n".encode() + obj + b"\nendobj\n")
    start = len(data)
    data.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for offset in offsets:
        data.extend(f"{offset:010} 00000 n \n".encode())
    data.extend(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode())
    path.write_bytes(data)


def seed_raster(root):
    text = root / "seed.pdf"
    fixture_pdf(text)
    subprocess.run(["pdftoppm", "-gray", "-r", "144", "-singlefile", str(text),
                    str(root / "seed")], check=True, timeout=20)
    pgm = (root / "seed.pgm").read_bytes()
    header = re.match(rb"P5\s+(\d+)\s+(\d+)\s+255\s", pgm)
    assert header is not None, "synthetic raster header missing"
    raster = (int(header[1]), int(header[2]), pgm[header.end():])
    assert len(raster[2]) == raster[0] * raster[1]
    return raster


class PageTests(unittest.TestCase):
    def test_mixed_pdf_uses_real_ocr_and_cleans_scratch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mixed = root / "mixed.pdf"
            fixture_pdf(mixed, seed_raster(root))
            scratch = root / "scratch"
            scratch.mkdir()
            pages = extract_pages(mixed, scratch)
            self.assertEqual([(p.number, p.method) for p in pages], [(1, "ocr"), (2, "ocr")])
            for page in pages:
                self.assertIn("BASIL", page.text.upper())
            self.assertEqual(list(scratch.iterdir()), [])

    def test_large_scan_below_native_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf = root / "overlay.pdf"
            fixture_pdf(pdf, seed_raster(root), header=b"Northside accounting summary and filing information")
            second = extract_pages(pdf, root)[1]
            self.assertEqual(second.method, "ocr")
            self.assertIn("BASIL", second.text.upper())
            self.assertIn("NORTHSIDE", second.text.upper())

    def test_covered_and_cropped_text_do_not_enter_page_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf = root / "redacted.pdf"
            fixture_pdf(pdf, cropped=True, overlay=(
                b"BT /F1 14 Tf 28 192 Td (CANARYALBATROSS 477119) Tj ET\n"
                b"0 g 20 184 340 26 re f\n"
                b"BT /F1 14 Tf 28 62 Td (UNPRINTEDTULIP 337788) Tj ET"
            ))
            # Confirm the underlying born-digital text is extractable in this invented fixture.
            native = subprocess.run(["pdftotext", str(pdf), "-"], capture_output=True,
                                    check=True, timeout=20).stdout
            self.assertIn(b"CANARYALBATROSS", native)
            self.assertIn(b"UNPRINTEDTULIP", pdf.read_bytes())
            page = extract_pages(pdf, root)[0]
            evidence = page.text.upper()
            self.assertEqual(page.method, "ocr")
            self.assertIn("BASIL", evidence)
            for hidden in ["CANARY", "ALBATROSS", "477119", "UNPRINTED", "TULIP", "337788"]:
                self.assertNotIn(hidden, evidence)

    def test_invalid_document_raises_and_cleans_scratch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf = root / "broken.pdf"
            pdf.write_bytes(b"synthetic invalid input")
            with self.assertRaises(PageReadError):
                extract_pages(pdf, root)
            self.assertEqual(list(root.iterdir()), [pdf])


if __name__ == "__main__":
    unittest.main()
