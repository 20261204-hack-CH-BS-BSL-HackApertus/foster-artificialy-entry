"""Run the offline reader on one fictional PDF with deterministic test-only ballots."""

import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[3] / "offline"))

import read_invoice
import extract
from adapter import empty_extraction
from test_extract import VIEWS, write_fictional_invoice


class FictionalBallot:
    """Choose only the fixture's visible invoice number; choose ABSENT elsewhere."""

    def __init__(self):
        self.prompts = []

    def __call__(self, prompt, count):
        options = json.loads(prompt.split("\nOPTIONS ", 1)[1])
        assert len(options) == count
        matching = [i for i, item in enumerate(options)
                    if item["kind"] == "printed" and item["value"] == "FCT-8206"]
        number_question = "The field is number." in prompt
        index = matching[0] if number_question and matching else next(
            i for i, item in enumerate(options) if item["kind"] == "absent")
        self.prompts.append(prompt)
        scores = [0.0] * len(options)
        scores[index] = 2.0
        return {"logits": scores, "prompt_tokens": 1, "seconds": 0.01,
                "token_ids": list(range(100, 100 + count))}


class NativeReaderWorkflow(unittest.TestCase):
    def test_rendered_invoice_reaches_both_ballots_and_private_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            pdf = root / "fictional.pdf"
            baseline = root / "prior.json"
            snapshot = root / "empty-test-checkpoint"
            output = root / "result.json"
            snapshot.mkdir()
            write_fictional_invoice(pdf)
            prior = empty_extraction()
            prior["number"] = "PRIOR-0000"
            prior["issuer"]["address"]["city"] = "Example City"
            baseline.write_text(json.dumps({
                "pdf_sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
                "model": "swiss-ai/Apertus-v1.5-8B",
                "revision": "1519de0ae7f3d114879291810a58259966f64c99",
                "extraction": prior,
            }), encoding="utf-8")
            ballot = FictionalBallot()
            with patch.object(read_invoice, "open_forward", return_value=(
                    ballot, {"execution": "synthetic_fixture"})) as open_forward, \
                    patch.object(extract, "read_view", wraps=extract.read_view) as read_view:
                read_invoice.main(["--pdf", str(pdf), "--baseline", str(baseline),
                                   "--snapshot", str(snapshot), "--output", str(output)])
            open_forward.assert_called_once()
            self.assertEqual(read_view.call_count, 4)
            self.assertEqual({call.args[1] for call in read_view.call_args_list}, VIEWS)
            contents = output.read_text(encoding="utf-8")
            self.assertNotIn("HIDDEN-6049", contents)
            result = json.loads(contents)
            self.assertEqual(result["model"]["execution"], "synthetic_fixture")
            self.assertEqual(result["extraction"], {**prior, "number": "FCT-8206"})
            self.assertEqual(result["metrics"]["pages"], 1)
            self.assertEqual(result["metrics"]["selected_fields"], 1)
            self.assertEqual(result["metrics"]["retained_fields"], 8)
            self.assertEqual(result["metrics"]["forwards"], len(ballot.prompts))
            self.assertEqual(result["metrics"]["prompt_tokens"], len(ballot.prompts))
            number = result["audit"]["number"]
            self.assertEqual(number["action"], "selected_printed_value")
            votes = number["forwards"]
            self.assertEqual(len(votes), 2)
            self.assertNotEqual(votes[0]["order"], votes[1]["order"])
            self.assertEqual(set(votes[0]["order"]), set(votes[1]["order"]))
            number_prompts = [p for p in ballot.prompts if "The field is number." in p]
            self.assertEqual([v["prompt_sha256"] for v in votes],
                             [hashlib.sha256(p.encode()).hexdigest() for p in number_prompts])
            selected = next(x for x in number["options"] if x["value"] == "FCT-8206")
            self.assertTrue(selected["evidence"])
            for witness in selected["evidence"]:
                self.assertEqual(witness["page"], 1)
                self.assertIn(witness["view"], VIEWS)
                left, top, right, bottom = witness["box"]
                self.assertTrue(0 <= left < right <= 1000 and 0 <= top < bottom <= 1000)
            self.assertEqual(os.stat(output).st_mode & 0o777, 0o600)
            print("SYNTHETIC_BALLOT_WORKFLOW", json.dumps({
                "azure_cpu_test_only": True, "pages": 1, "ocr_views": read_view.call_count,
                "all_fake_forwards": len(ballot.prompts), "number_fake_forwards": len(votes),
                "selected_fields": 1, "retained_fields": 8, "number_page_box_verified": True,
            }, sort_keys=True))


if __name__ == "__main__":
    unittest.main()
