"""Exercise the archive trust boundary with generated documents, signatures and simulated decisions."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from ops.candidates import replay as archive
from ops.candidates import test_collect as fixtures
from ops.candidates.test_collect import extraction, fake_decision, schema_node


class HistoricalArchiveFixture(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.objects = self.root / "objects"
        self.objects.mkdir()
        base = fixtures.CandidateCollectionFixture("runTest")
        base.setUp()
        self.addCleanup(base.doCleanups)
        self.ledger, self.ledger_path = base.ledger, base.ledger_path
        self.schema = {**schema_node("invoice", extraction(0)), "$defs": {}}
        self.schema_path = self.root / "schema.json"
        self.schema_path.write_bytes(archive.wire(self.schema))
        self.signing = Ed25519PrivateKey.generate()
        public = self.signing.public_key()
        self.key = public.public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
        der = public.public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
        self.signer = archive.sha(der)
        self.pins = {"LEDGER": base.ledger_sha, "SCHEMA": archive.sha(self.schema_path.read_bytes()),
                     "SNAPSHOT": self.put({"repository": archive.original.MODEL, "revision": archive.original.REVISION})}

    def put(self, obj):
        raw = obj if isinstance(obj, bytes) else archive.wire(obj)
        key = archive.sha(raw)
        (self.objects / key).write_bytes(raw)
        return key

    def make_registration(self, count, paired):
        split, cohort = ("train", "confirmation37") if paired else ("test", "candidate200")
        manifest_docs = []
        docs = []
        for i in range(count):
            raw = f"fictional page {i}".encode()
            item = {"id": "doc-" + archive.sha(raw)[:12], "split": split, "size": len(raw), "sha256": archive.sha(raw)}
            manifest_docs.append(item)
            docs.append({"id": item["id"], "split": split, "bytes": len(raw), "pdf_sha256": item["sha256"],
                         "focused": None, "lineage": None})
        manifest = self.put({"version": 1, "ledger_sha256": self.pins["LEDGER"], "documents": manifest_docs})
        for i, d in enumerate(docs):
            value = extraction(i)
            d["baseline_sha256"] = self.put({"id": d["id"], "split": split, "pdf_sha256": d["pdf_sha256"],
                "status": "accepted", "model": archive.original.MODEL, "revision": archive.original.REVISION,
                "ledger_sha256": self.pins["LEDGER"], "manifest_sha256": manifest,
                "extraction": value, "lookup": self.ledger.flags(value), "pages": [{"page": 1, "source": "ocr"}],
                "disposition": "not_pay", "generation": {"calls": 2}})
        scope = self.put({"format": "foster-lean-scope-v1", "documents": docs})
        lean = archive.sha(b"fictional lean package")
        release = self.put({"format": "foster-lean-rollout-source-v1", "files": {**archive.RUNTIME, "lean-fields/release.json": lean}})
        approval = {"format": "foster-lean-approval-v1", "decision_policy": "original-r8", "reuse_mode": "always-fresh",
                    "cohort": cohort, "source_run": str(uuid4()), "run_id": str(uuid4()), "scope_sha256": scope,
                    "release_sha256": release, "source_manifest_sha256": manifest, "ledger_sha256": self.pins["LEDGER"],
                    "image": "fictional-image@sha256:" + archive.sha(b"fictional")}
        index = {"format": "foster-candidate-archive-index-v1", "approval_sha256": self.put(approval), "scope_sha256": scope,
                 "manifest_sha256": manifest, "ledger_sha256": self.pins["LEDGER"], "snapshot_sha256": self.pins["SNAPSHOT"],
                 "release_sha256": release, "public_key_sha256": self.put(self.key),
                 "signature_sha256": self.put(self.signing.sign(archive.wire(approval))),
                 "comparator_release_sha256": archive.sha(b"fictional paired release") if paired else None,
                 "documents": []}
        return docs, approval, index, lean

    def emit(self, kind, identity, payload):
        return self.put({"format": kind, "identity": identity, "payload": payload})

    def sample(self, paired, mutation=None):
        docs, approval, index, lean = self.make_registration(37 if paired else 200, paired)
        rows, receipts = [], []
        for i, d in enumerate(docs):
            identity = archive.row_identity(approval, index, d)
            geo = {"id": d["id"], "sha256": d["pdf_sha256"], "pages": 1, "lines": [], "candidates": {}}
            capture = self.emit("foster-lean-capture-v1", identity, {"geometry": geo, "focused_capture": None})
            before = extraction(i)
            focus = {"method": "fresh_focused", "values": {k: archive.get_value(before, k) for k in archive.FOCUSED}}
            value = deepcopy(before)
            value["number"] = f"FICTIONAL-REVIEW-{i}"
            if mutation == "mask" and i == 0:
                value["currency"] = "EUR"
            flags = self.ledger.flags(value)
            decision = fake_decision(value, flags, "not_pay")
            if mutation == "stale" and i == 0:
                decision["extraction_sha256"] = archive.fingerprint(before)
            fields = {"identity": {"id": d["id"], "split": d["split"], "pdf_sha256": d["pdf_sha256"],
                      "source_checkpoint_sha256": d["baseline_sha256"], "original_extraction_sha256": archive.fingerprint(before),
                      "geometry_sha256": archive.fingerprint(geo), "lean_release_sha256": lean,
                      "broad_release_sha256": archive.BROAD, "focused_source_sha256": archive.FOCUS},
                      "extraction": value, "changed": ["number"], "focus": focus}
            ctx = {**identity, "capture_sha256": capture, "ledger_sha256": index["ledger_sha256"],
                   "policy_id": "original-r8", "reuse_mode": "always-fresh"}
            infer = self.emit("foster-lean-infer-v1", ctx, {"fields": fields, "decision": decision, "mode": "fresh_native",
                              "flags": flags, "changed": ["number"]})
            focused = None
            if paired:
                sub = {**identity, "cohort": approval["cohort"], "capture_sha256": capture, "lean_infer_sha256": infer,
                       "focused_evidence_sha256": archive.fingerprint(focus), "comparator_release_sha256": index["comparator_release_sha256"],
                       "comparator_image": approval["image"], "focused_source_sha256": archive.FOCUS,
                       "policy_id": "original-r8", "ledger_sha256": index["ledger_sha256"]}
                flags0 = self.ledger.flags(before)
                decision0 = fake_decision(before, flags0, "pay")
                if mutation == "paired" and i == 0:
                    decision0["flags_sha256"] = archive.sha(b"wrong signed lookup")
                focused = self.emit("foster-focused-comparator-v1", sub, {"mode": "fresh_native", "extraction": before,
                                    "flags": flags0, "decision": decision0})
            index["documents"].append({"id": d["id"], "baseline_sha256": d["baseline_sha256"],
                                       "capture_sha256": capture, "infer_sha256": infer, "focused_sha256": focused})
            rows.append({"id": d["id"], "extraction": value, "disposition": "not_pay"})
            receipts.append({"id": d["id"], "sha256": infer})
        frozen = {"format": "foster-lean-joint-v1", "run_id": approval["run_id"], "cohort": approval["cohort"],
                  "scope_sha256": index["scope_sha256"], "approval_sha256": index["approval_sha256"],
                  "release_sha256": index["release_sha256"], "decision_policy": "original-r8", "rows": rows, "receipts": receipts}
        index["joint_sha256"] = self.put(frozen)
        template = ("id,extraction,disposition\n" + "".join(d["id"] + ",,\n" for d in docs)).encode()
        template_path = self.root / "template.csv"
        template_path.write_bytes(template)
        self.pins.update(TEMPLATE=archive.sha(template), MANIFEST=index["manifest_sha256"])
        args = SimpleNamespace(index=self.objects / self.put(index), index_sha256=self.put(index), signer_sha256=self.signer,
                objects=self.objects, ledger=self.ledger_path, schema=self.schema_path,
                template=template_path, focused_output=self.root / "focused.csv" if paired else None,
                reference_sha256=archive.sha(archive.csv_bytes(rows)))
        return args

    def test_signed_paired_37_and_joint_200_round_trip(self):
        for paired, size in ((True, 37), (False, 200)):
            with self.subTest(paired=paired):
                args = self.sample(paired)
                with self.assertRaises(ValueError):
                    archive.replay(args, self.root)
                with patch.multiple(archive.original, **self.pins):
                    joint, focused = archive.replay(args, self.root)
                self.assertEqual(len(archive.csv_table(joint)), size)
                self.assertEqual(archive.sha(joint), args.reference_sha256)
                self.assertEqual(focused is not None, paired)
                if paired:
                    self.assertTrue(all(row["disposition"] == "pay" for row in archive.csv_table(focused)))
        print("ARCHIVE_REPLAY_FIXTURE 37 paired and 200 joint simulated documents; signed test inputs only")

    def test_authentication_field_mask_and_stale_decisions(self):
        for mutation in ("signer", "index", "mask", "stale", "paired", "reference"):
            with self.subTest(mutation=mutation):
                args = self.sample(True, mutation)
                if mutation == "signer":
                    args.signer_sha256 = archive.sha(b"untrusted signer")
                if mutation == "index":
                    args.index_sha256 = archive.sha(b"untrusted receipt inventory")
                if mutation == "reference":
                    args.reference_sha256 = archive.sha(b"unrelated CSV")
                with patch.multiple(archive.original, **self.pins), self.assertRaises(ValueError):
                    archive.replay(args, self.root)
