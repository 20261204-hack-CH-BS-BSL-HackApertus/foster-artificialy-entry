"""Synthetic native-comparison checks; no GPU, model, sponsor files or Docker required."""
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rerun_native as native


class TestNativeEvidence(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.out = self.root / "output"
        self.digest = "sha256:" + native.audit.sha(b"synthetic worker")
        self.directory = self.out / self.digest.split(":")[1]
        self.directory.mkdir(parents=True)
        self.args = SimpleNamespace(position=[0], map_sha256=native.audit.sha(b"synthetic map"))
        self.image = {"image": "example.invalid/fixture@" + self.digest, "decoder": None, "revision": "baseline"}
        self.doc = {"id": "fixture", "split": "train", "sha256": native.audit.sha(b"synthetic PDF")}
        self.row = {"id": "fixture", "split": "train", "status": "accepted", "pdf_sha256": self.doc["sha256"],
                    "ledger_sha256": native.audit.LEDGER, "manifest_sha256": native.audit.MANIFEST,
                    "model": native.audit.MODEL, "revision": native.audit.REVISION,
                    "started_utc": "2030-01-01T01:00:00+00:00", "finished_utc": "2030-01-01T01:00:01+00:00",
                    "disposition": "pay", "extraction": {"label": "synthetic"}, "pages": [{"page": 1, "source": "ocr"}],
                    "lookup": {}, "generation": {"calls": 2}}
        archived = dict(self.row, started_utc="2020-01-01T01:00:00Z", finished_utc="2020-01-01T01:00:01Z")
        self.archived = native.audit.canonical(archived)
        self.case = {"position": 0, "image_sha256": self.digest, "split": "train", "id": "fixture",
                     "pdf_sha256": self.doc["sha256"], "checkpoint_sha256": native.audit.sha(self.archived),
                     "prediction": native.audit.projection(archived)[1], "accepted_attempt": 0}
        self.runtime = {"image": self.image["image"], "map_sha256": self.args.map_sha256,
                        "model": native.audit.MODEL, "revision": native.audit.REVISION,
                        "manifest_sha256": native.audit.SNAPSHOT, "context_tokens": 4096, "quantization": "NF4-double",
                        "decoding": "greedy with first output token constrained to opening JSON brace",
                        "device": "synthetic GPU", "device_capability": [7, 5], "dtype": "float32",
                        "torch": "2.7.0+cu128", "cuda_runtime": "12.8", "started_utc": "2030-01-01T00:59:59Z"}
        profiles = {"images": {self.digest: self.image}, "model": {"inference": {"context_tokens": 4096}}}
        source = (self.root, None, self.out, {"cases": [self.case]}, profiles, [self.doc])
        host = patch.object(native, "host_inputs", return_value=source)
        host.start()
        self.addCleanup(host.stop)
        self.row_path = self.directory / "0.json"
        self.runtime_path = self.directory / "runtime.json"
        self.row_path.write_bytes(native.audit.canonical(self.row))
        self.runtime_path.write_bytes(native.audit.canonical(self.runtime))

    def compare(self):
        with redirect_stdout(io.StringIO()):
            return native.compare(self.args)

    def test_new_measurement_with_same_prediction_matches(self):
        self.assertEqual(self.compare(), 0)
        report_path, = self.out.glob("compare-*.json")
        item = native.audit.parse(report_path.read_bytes())["per_case"][0]
        self.assertEqual(item["runtime_sha256"], native.audit.sha(self.runtime_path.read_bytes()))
        self.assertEqual(item["replay_checkpoint_sha256"], native.audit.sha(self.row_path.read_bytes()))
        self.assertTrue(item["csv_record_match"])

    def test_copied_or_reserialized_old_checkpoint_fails(self):
        for raw, message in ((self.archived, "archived checkpoint"), (self.archived + b" ", "predates")):
            with self.subTest(message=message):
                self.row_path.write_bytes(raw)
                with self.assertRaisesRegex(native.audit.AuditError, message):
                    self.compare()
        self.assertFalse(list(self.out.glob("compare-*.json")))

    def test_runtime_must_exist_and_remain_in_scoped_directory(self):
        self.runtime_path.unlink()
        with self.assertRaisesRegex(native.audit.AuditError, "missing or invalid native runtime"):
            self.compare()
        self.runtime_path.symlink_to(self.root / "other-receipt")
        with self.assertRaisesRegex(native.audit.AuditError, "indirect"):
            self.compare()
        self.row_path.unlink()
        self.assertEqual(self.compare(), 2)

    def test_runtime_identity_configuration_device_and_utc(self):
        changes = {"image": "changed", "map_sha256": "changed", "model": "another-model", "revision": "changed",
                   "manifest_sha256": "changed", "context_tokens": 42, "quantization": "changed", "decoding": "changed",
                   "dtype": "unknown", "device_capability": [True, 5], "device": " ", "torch": "", "cuda_runtime": "None",
                   "started_utc": "2030-01-01T00:59:59"}
        for field, changed in changes.items():
            with self.subTest(field=field):
                self.runtime_path.write_bytes(native.audit.canonical({**self.runtime, field: changed}))
                with self.assertRaises(native.audit.AuditError):
                    self.compare()


if __name__ == "__main__":
    unittest.main()
