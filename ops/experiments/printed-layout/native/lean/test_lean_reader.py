"""Verify the registered two-field workflow using real raster OCR and test-only ballots."""

from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import read_lean

import read_invoice
from adapter import empty_extraction
from test_extract import VIEWS, write_fictional_invoice


class FixtureBallot:
    def __init__(self):
        self.prompts = []

    def __call__(self, prompt, count):
        self.prompts.append(prompt)
        options = json.loads(prompt.split("\nOPTIONS ", 1)[1])
        wanted = "FCT-8206" if "The field is number." in prompt else "2026-04-08"
        winners = [i for i, option in enumerate(options)
                   if option["kind"] == "printed" and option["value"] == wanted]
        if len(options) != count or len(winners) != 1:
            raise ValueError("Synthetic raster did not yield exactly one expected printed choice.")
        return {"logits": [2.0 if i == winners[0] else 0.0 for i in range(count)],
                "prompt_tokens": 1, "seconds": 0.01, "token_ids": list(range(100, 100 + count))}


class LeanReaderWorkflow(unittest.TestCase):
    def test_four_views_to_two_frozen_fields(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            pdf, baseline, output = (root / name for name in ("fictional.pdf", "prior.json", "result.json"))
            write_fictional_invoice(pdf)
            # Equal-width substitution keeps all PDF object offsets and the stream length intact.
            old, new = b"Orchard Paper Laboratory", b"Issue date: 08.04.2026"
            content = pdf.read_bytes()
            self.assertEqual(content.count(old), 1)
            self.assertLessEqual(len(new), len(old))
            pdf.write_bytes(content.replace(old, new.ljust(len(old))))
            prior = empty_extraction()
            prior["currency"] = "EUR"
            prior["due_on"] = "2026-05-06"
            baseline.write_text(json.dumps({"pdf_sha256": sha256(pdf.read_bytes()).hexdigest(),
                "model": read_invoice.MODEL_ID, "revision": read_invoice.REVISION, "extraction": prior}),
                encoding="utf-8")
            ballot = FixtureBallot()
            with patch.object(read_invoice, "open_forward", return_value=(
                    ballot, {"execution": "synthetic_fixture"})), patch.object(
                    read_invoice.extract, "read_view", wraps=read_invoice.extract.read_view) as read_view:
                read_lean.main(["--pdf", str(pdf), "--baseline", str(baseline),
                                "--snapshot", str(root), "--output", str(output)])
            result = json.loads(output.read_bytes())
            self.assertEqual(result["model"]["execution"], "synthetic_fixture")
            self.assertEqual(result["extraction"], {**prior, "number": "FCT-8206", "issued_on": "2026-04-08"})
            self.assertEqual(set(result["audit"]), {"number", "issued_on"})
            self.assertNotIn("disposition", result)
            self.assertEqual(result["metrics"]["forwards"], len(ballot.prompts))
            self.assertEqual(result["metrics"]["forwards"], 4)
            self.assertEqual(read_view.call_count, 4)
            for field, measured in result["audit"].items():
                self.assertEqual(measured["action"], "selected_printed_value")
                first, rotated = measured["forwards"]
                shift = (len(first["order"]) + 1) // 2
                self.assertEqual(rotated["order"], first["order"][shift:] + first["order"][:shift])
                prompts = [p for p in ballot.prompts if "The field is " + field + "." in p]
                self.assertEqual([v["prompt_sha256"] for v in (first, rotated)],
                                 [sha256(p.encode()).hexdigest() for p in prompts])
                accepted = measured["options"][int(measured["winner"][1:])]
                self.assertEqual(accepted["value"], result["extraction"][field])
                self.assertTrue(accepted["evidence"])
                for witness in accepted["evidence"]:
                    self.assertEqual(witness["page"], 1)
                    self.assertIn(witness["view"], VIEWS)
                    x0,y0,x1,y1 = witness["box"]
                    self.assertTrue(0 <= x0 < x1 <= 1000 and 0 <= y0 < y1 <= 1000)
            self.assertEqual(output.stat().st_mode & 0o777, 0o600)
            print("SYNTHETIC_LEAN_WORKFLOW", json.dumps({
                "native_model_calls": 0, "test_double_forwards": 4, "verified_printed_fields": 2,
                "verified_source_boxes": 2, "ocr_views": 4, "pages": 1, "private_output": True,
            }, sort_keys=True))


if __name__ == "__main__":
    unittest.main()
