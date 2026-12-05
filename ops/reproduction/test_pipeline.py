"""Exercise private file mounts and the focused replay with invented, label-free inputs."""
from contextlib import ExitStack, redirect_stdout
from datetime import datetime
import io
import json
import os
from pathlib import Path
import shlex
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import replay_focused as replay


def digest(value):
    return replay.audit.sha(replay.canonical(value))


class SyntheticModel:
    """Replace the GPU forward. Require the decision to consume both fixture inputs."""
    instances = []

    def __init__(self, weights, *, already_verified):
        if already_verified or (weights / "synthetic-snapshot").read_bytes() != b"fictional":
            raise ValueError("unexpected synthetic model mount")
        self.metadata = dict.fromkeys(("calls", "length_stops", "eos_stops", "generated_tokens",
                                       "prompt_tokens", "generation_s"), 0)
        self.metadata.update(model=replay.audit.MODEL, revision=replay.audit.REVISION,
                             manifest_sha256=replay.audit.SNAPSHOT, device="Tesla T4",
                             quantization="NF4-double", dtype="float32")
        self.evidence = []
        self.instances.append(self)

    def generate(self, messages, max_tokens):
        evidence = json.loads(messages[-1]["content"])
        if (max_tokens != 48 or evidence["printed"]["issuer"]["name"] != "Fictional Example Ltd"
                or evidence["ledger"]["vendor_match_count"] != 1
                or evidence["ledger"]["printed_iban_matches_vendor"] is not True):
            raise ValueError("final decision lost its printed or ledger evidence")
        self.evidence.append(evidence)
        for key, amount in (("calls", 1), ("length_stops", 0), ("eos_stops", 1),
                            ("generated_tokens", 4), ("prompt_tokens", 48), ("generation_s", 0.01)):
            self.metadata[key] += amount
        return '{"disposition":"pay"}', "stop", 48, 4


def lightweight_prediction(item, extraction, pdf, scratch, fields, ledger, model):
    """Skip repeat OCR for 208 cases. Keep the warmed client and real final-decision path."""
    if replay.audit.sha(pdf.read_bytes()) != item["pdf_sha256"] or tuple(fields) != replay.FIELDS:
        raise ValueError("wrong document or focused fields")
    if not scratch.is_dir():
        raise ValueError("missing per-document scratch folder")
    flags = ledger.flags(extraction)
    decision = model.decide(extraction, flags)
    flags_hash = digest(flags)
    return dict(**item, status="accepted", extraction=extraction, disposition=decision, flags_sha256=flags_hash,
                generation={"calls": 1}, decision={"method": "fresh_native_ledger_disposition",
                "model": replay.audit.MODEL, "revision": replay.audit.REVISION, "flags_sha256": flags_hash,
                "extraction_sha256": digest(extraction), "disposition_sha256": digest(decision),
                "generation": {"calls": 1}})


class ReplayPipeline(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        old_cwd = Path.cwd()
        os.chdir(self.root)
        self.stack.callback(os.chdir, old_cwd)
        self.mount = self.root / "mounted"
        self.dataset, self.seal = self.root / "data", self.root / "seal"
        self.objects, self.weights = self.seal / "objects", self.mount / "weights"
        self.output, self.reference = self.mount / "out", self.root / "historical.csv"
        for folder in (self.root / "data/train", self.root / "data/test", self.objects, self.output, self.weights):
            folder.mkdir(parents=True)
        self.native = replay.load_runtime()
        from test_pages import fixture_pdf
        fictional_pdf = self.root / "invented.pdf"
        fixture_pdf(fictional_pdf)
        self.pdf_bytes = fictional_pdf.read_bytes()
        (self.weights / "synthetic-snapshot").write_bytes(b"fictional")
        self.ledger_path = self.dataset / "elsinore.sqlite"
        db = sqlite3.connect(self.ledger_path)
        try:
            db.executescript("""
                CREATE TABLE vendors(vendor_key TEXT, name TEXT, uid TEXT, iban TEXT);
                CREATE TABLE blacklist(name TEXT, uid TEXT, iban TEXT);
                CREATE TABLE paid_invoices(vendor_key TEXT, invoice_number TEXT, paid_on TEXT);
                INSERT INTO vendors VALUES ('invented-key','Fictional Example Ltd','fictional-uid','fictional-iban');
            """)
            db.commit()
        finally:
            db.close()
        os.link(self.ledger_path, self.mount / "ledger.sqlite")
        ledger_hash = replay.audit.sha(self.ledger_path.read_bytes())
        self.stack.enter_context(patch.object(replay.audit, "LEDGER", ledger_hash))
        self.stack.enter_context(patch.object(self.native, "LEDGER_SHA", ledger_hash))
        self.stack.enter_context(patch.object(replay, "MOUNT", self.mount))
        self.stack.enter_context(patch.object(self.native, "NativeModel", SyntheticModel))
        self.stack.enter_context(patch.object(SyntheticModel, "instances", []))
        self.docs, self.cases, self.items = [], [], []
        for n in range(208):
            fixture_id = "doc-" + replay.audit.sha(f"invented-{n}".encode())[:12]
            split = "train" if n < 8 else "test"
            pdf = self.pdf_bytes + f"\n% fictional fixture {n}\n".encode()
            path = self.dataset / split / (fixture_id + ".pdf")
            path.write_bytes(pdf)
            os.link(path, self.mount / f"invoice-{n}.pdf")
            self.docs.append(dict(id=fixture_id, split=split, sha256=replay.audit.sha(pdf), size=len(pdf)))
        manifest = replay.canonical(dict(version=1, ledger_sha256=ledger_hash, documents=self.docs))
        self.manifest_sha = replay.audit.sha(manifest)
        self.stack.enter_context(patch.object(replay.audit, "MANIFEST", self.manifest_sha))
        (self.objects / self.manifest_sha).write_bytes(manifest)
        os.link(self.objects / self.manifest_sha, self.mount / "manifest.json")
        ledger = self.native.Ledger(self.ledger_path)
        proposed = []
        for n, doc in enumerate(self.docs):
            extraction = self.native.validate_extraction({"number": f"FICTION-{n}", "issued_on": "2001-04-11",
                        "currency": "CHF", "issuer": {"name": "Fictional Example Ltd", "uid": "fictional-uid"},
                        "payment": {"iban": "fictional-iban"}, "total": 12.5})
            item = dict(id=doc["id"], split=doc["split"], pdf_sha256=doc["sha256"])
            before = dict(**item, ledger_sha256=ledger_hash, manifest_sha256=self.manifest_sha,
                          model=replay.audit.MODEL, revision=replay.audit.REVISION, status="accepted",
                          extraction=extraction, disposition="not_pay", lookup=ledger.flags(extraction),
                          generation={"calls": 2}, pages=[{"page": 1, "source": "ocr"}])
            raw = replay.canonical(before)
            source_sha = replay.audit.sha(raw)
            (self.objects / source_sha).write_bytes(raw)
            os.link(self.objects / source_sha, self.mount / f"original-{n}.json")
            self.items.append(dict(**item, source_checkpoint_sha256=source_sha))
            self.cases.append(dict(**item, position=n, checkpoint_sha256=source_sha))
            if doc["split"] == "test":
                proposed.append(dict(id=doc["id"], extraction=extraction, disposition="pay"))
        self.order = [p["id"] for p in reversed(proposed)]
        header = replay.audit.csv_line(replay.audit.COLUMNS)
        template = header + b"".join(replay.audit.csv_line((key, "", "")) for key in self.order)
        (self.dataset / "submission.csv").write_bytes(template)
        os.link(self.dataset / "submission.csv", self.mount / "template.csv")
        self.stack.enter_context(patch.object(replay.audit, "TEMPLATE", replay.audit.sha(template)))
        self.reference.write_bytes(header + b"".join(replay.projected_line(p) for p in reversed(proposed)))
        self.mapfile, self.planfile = self.seal / "case-map.json", self.root / "plan.json"
        self.mapfile.write_bytes(replay.canonical(dict(version=1, candidate_sha256=replay.BASELINE_CSV,
                                                       cases=self.cases)))
        self.planfile.write_bytes(replay.canonical(dict(version=1, phase="focused_candidate",
                 image="registry.example/workbench/competition-combined-extraction@sha256:" + replay.IMAGE_DIGEST,
                 fields=list(replay.FIELDS), shards=18, manifest_sha256=self.manifest_sha, ledger_sha256=ledger_hash,
                 bindings={"runtime_source_sha256": replay.RUNTIME}, documents=self.items)))
        os.link(self.mapfile, self.mount / "map.json")
        os.link(self.planfile, self.mount / "plan.json")
        self.args = SimpleNamespace(plan=self.planfile, seal=self.seal, dataset=self.dataset, snapshot=self.weights,
                    position=[8], shard=None, output=self.output, reference=self.reference,
                    reference_sha256=replay.audit.sha(self.reference.read_bytes()),
                    map_sha256=replay.audit.sha(self.mapfile.read_bytes()),
                    plan_sha256=replay.audit.sha(self.planfile.read_bytes()))

    def reread(self, stats):
        folder = self.output / "focused-native"
        expected = stats["completion_sha256"]
        receipt = (folder / "complete.json").read_bytes()
        self.assertEqual(replay.audit.sha(receipt), expected)
        data = replay.audit.parse(receipt)
        self.assertLessEqual(datetime.fromisoformat(data["started_utc"]), datetime.fromisoformat(data["finished_utc"]))
        self.args.run = [(folder, expected)]
        capture = io.StringIO()
        with redirect_stdout(capture):
            self.assertEqual(replay.compare(self.args), 0)
        return folder, data, json.loads(capture.getvalue())

    def test_one_native_pipeline_and_gates(self):
        command = io.StringIO()
        with redirect_stdout(command):
            replay.commands(self.args)
        argv = shlex.split(command.getvalue())
        self.assertIn("--network=none", argv)
        self.assertIn("--read-only", argv)
        mounts = [argv[n + 1] for n, token in enumerate(argv) if token == "--mount"]
        pdf_mounts = [m for m in mounts if ".pdf," in m]
        self.assertEqual(len(pdf_mounts), 1)
        self.assertIn(f"dst={self.mount}/invoice-8.pdf,readonly", pdf_mounts[0])
        self.assertFalse(any("historical.csv" in m for m in mounts))
        stats = replay.run(self.args)
        folder, receipt, compared = self.reread(stats)
        self.assertEqual((stats["accepted"], len(SyntheticModel.instances), len(SyntheticModel.instances[0].evidence)), (1, 1, 1))
        self.assertEqual(receipt["positions"], [8])
        self.assertEqual((compared["test_exact"], compared["selected_test"], compared["selected_train"]), (1, 1, 0))
        self.assertNotIn("whole_csv_exact", compared)
        self.assertFalse((folder / "replayed.csv").exists())
        packet = json.loads((folder / "8.json").read_bytes())
        self.assertEqual(packet["document"]["disposition"], "pay")
        self.assertEqual(packet["document"]["decision"]["extraction_sha256"], digest(packet["document"]["extraction"]))
        self.assertEqual(packet["document"]["flags_sha256"], digest(packet["lookup"]))
        self.assertEqual(packet["document"]["generation"]["calls"], 1)
        self.assertEqual(set(r["status"] for r in packet["document"]["field_review"].values()), {"retained"})
        self.assertEqual(SyntheticModel.instances[0].evidence[0], dict(printed=packet["document"]["extraction"],
                                                                       ledger=packet["lookup"]))
        self.args.reference_sha256 = replay.audit.sha(b"incorrect historical bytes")
        with self.assertRaises(ValueError):
            replay.compare(self.args)
        with self.assertRaises((FileExistsError, ValueError)):
            replay.run(self.args)
        self.assertEqual(len(SyntheticModel.instances), 1)

    def test_full_synthetic_pipeline(self):
        self.args.position = []
        with patch.object(self.native, "predict_one", lightweight_prediction):
            stats = replay.run(self.args)
        folder, receipt, compared = self.reread(stats)
        self.assertEqual(len(SyntheticModel.instances), 1)
        model_forwards = len(SyntheticModel.instances[0].evidence)
        self.assertEqual((model_forwards, stats["accepted"], stats["test"]), (208, 208, 200))
        self.assertEqual(len(receipt["rows"]), 208)
        self.assertEqual((folder / "replayed.csv").read_bytes(), self.reference.read_bytes())
        self.assertTrue(compared["whole_csv_exact"])
        self.assertEqual((compared["test_exact"], compared["selected_train"]), (200, 8))
        print("FOCUSED_INTEGRATION " + json.dumps(dict(model_forwards=model_forwards, test_exact=compared["test_exact"],
              train=compared["selected_train"]), sort_keys=True, separators=(",", ":")))

    def test_rejected_baseline_digest(self):
        checkpoint = self.mount / "original-8.json"
        checkpoint.write_bytes(checkpoint.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "digest"):
            replay.run(self.args)
        self.assertEqual(sum(len(m.evidence) for m in SyntheticModel.instances), 0)
        self.assertFalse((self.output / "focused-native/complete.json").exists())


if __name__ == "__main__":
    unittest.main()
