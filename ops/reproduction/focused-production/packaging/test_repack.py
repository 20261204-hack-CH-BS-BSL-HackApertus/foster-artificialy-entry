"""Synthetic archive witnesses for the focused candidate's offline CSV repacker."""
import csv
import io
import json
import unittest
from unittest.mock import patch

import repack


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def fingerprint(value):
    return repack.audit.sha(canonical(value))


def csv_bytes(rows):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(("id", "extraction", "disposition"))
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def source_item(ordinal):
    return {"id": f"doc-{ordinal:012x}", "split": "train" if ordinal < 8 else "test",
            "pdf_sha256": fingerprint(["fictional-pdf", ordinal]),
            "source_checkpoint_sha256": fingerprint(["fictional-checkpoint", ordinal])}


def accepted_row(item):
    extraction = {"payment": {"iban": None}, "issuer": {"uid": None, "name": 'Fictif, "Été"'},
                  "number": item["id"].replace("doc-", "fiction-")}
    disposition = "not_pay" if item["split"] == "train" else "pay"
    lookup = {"vendor_match_count": 0}
    decision = {"method": "fresh_native_ledger_disposition", "model": repack.audit.MODEL,
                "revision": repack.audit.REVISION, "extraction_sha256": fingerprint(extraction),
                "disposition_sha256": fingerprint(disposition), "flags_sha256": fingerprint(lookup),
                "generation": {"calls": 1}}
    document = {**item, "status": "accepted", "extraction": extraction, "disposition": disposition,
                "flags_sha256": fingerprint(lookup), "generation": {"calls": 2}, "decision": decision,
                "field_review": {"issuer.uid": {"status": "retained"}, "payment.iban": {"status": "retained"}}}
    return document, lookup


class Archive:
    def __init__(self, recovered=None):
        self.recovered = recovered
        self.items = [source_item(i) for i in range(208)]
        self.plan = {"version": 1, "phase": "focused_candidate", "shards": 18, "documents": self.items,
                     "fields": ["issuer.uid", "payment.iban"], "ledger_sha256": repack.audit.LEDGER,
                     "manifest_sha256": repack.audit.MANIFEST,
                     "image": "registry.example/workbench/competition-combined-extraction@sha256:" + repack.focus.IMAGE_DIGEST,
                     "bindings": {"runtime_source_sha256": repack.focus.RUNTIME, "worker_sha256": repack.WORKER}}
        self.release = {"version": 1, "phase": self.plan["phase"], "count": 208, "shards": 18,
                        "plan_sha256": fingerprint(self.plan), "image": self.plan["image"],
                        "runtime_source_sha256": repack.focus.RUNTIME, "worker_sha256": repack.WORKER,
                        "qualification_sha256": fingerprint("synthetic-qualification")}
        self.stamp = self.make_stamp()
        self.rows, self.fresh = [], []
        self.shards = self.make_shards()
        self.envelopes = [self.add_row(i, item) for i, item in enumerate(self.items)]
        tests = [self.envelopes[i]["document"] for i in range(207, 7, -1)]
        self.template = csv_bytes((d["id"], "", "") for d in tests)
        self.expected = csv_bytes((d["id"], canonical(d["extraction"]).decode(), d["disposition"]) for d in tests)
        self.freeze = {**self.stamp, "shards": self.shards, "rows": self.rows,
                       "qualification_sha256": self.release["qualification_sha256"],
                       "formal_confirmation_status": "inconclusive", "frozen_utc": "2001-01-02T03:04:05.000000Z"}
        self.audit = self.make_audit()

    def make_stamp(self):
        return {"version": 1, "phase": self.plan["phase"], "plan_sha256": self.release["plan_sha256"],
                "image": self.plan["image"], "manifest_sha256": repack.audit.MANIFEST,
                "ledger_sha256": repack.audit.LEDGER, "model": repack.audit.MODEL,
                "revision": repack.audit.REVISION, "snapshot_manifest_sha256": repack.audit.SNAPSHOT,
                "worker_sha256": repack.WORKER, "runtime_source_sha256": repack.focus.RUNTIME,
                "release_sha256": fingerprint(self.release), "authorization_sha256": fingerprint("synthetic-auth")}

    def make_shards(self):
        shards = [{"shard": i, "execution": f"synthetic-run-{i}", "status": "Succeeded",
                   "image": self.plan["image"], "worker_sha256": repack.WORKER,
                   "plan_sha256": self.release["plan_sha256"]} for i in range(self.plan["shards"])]
        if self.recovered is not None:
            shard = shards[self.recovered % self.plan["shards"]]
            shard["recovery"] = {"plan_sha256": fingerprint("synthetic-recovery-plan"),
                                 "authorization_sha256": fingerprint("synthetic-recovery-authorization"),
                                 "missing": [self.recovered]}
        return shards

    def add_row(self, ordinal, item):
        shard = ordinal % self.plan["shards"]
        document, lookup = accepted_row(item)
        envelope = {**self.stamp, "shard": shard, "attempt": 0, "document": document, "lookup": lookup}
        if ordinal == self.recovered:
            recovery = self.shards[shard]["recovery"]
            envelope.update(attempt=1, recovery_sha256=recovery["plan_sha256"],
                            recovery_authorization_sha256=recovery["authorization_sha256"])
        self.fresh.append(canonical(envelope))
        self.rows.append({**item, "ordinal": ordinal, "shard": shard, "etag": f'"0x{ordinal + 1:016X}"',
                          "checkpoint_sha256": repack.audit.sha(self.fresh[-1])})
        return envelope

    def make_audit(self):
        ordered, controls = [], []
        for row, envelope in zip(self.rows, self.envelopes):
            document = envelope["document"]
            ordered.append([row["ordinal"], row["split"], row["id"], row["source_checkpoint_sha256"],
                            row["checkpoint_sha256"], row["etag"], envelope["attempt"],
                            envelope.get("recovery_sha256"), envelope.get("recovery_authorization_sha256")])
            if row["split"] == "train":
                projected = {key: document[key] for key in ("extraction", "disposition", "flags_sha256")}
                controls.append([row["id"], row["checkpoint_sha256"], fingerprint(projected)])
        return {"version": 1, "phase": self.plan["phase"], "purpose": "tournament_exploratory",
                "formal_confirmation_status": "inconclusive", "coverage": {"test": 200, "train": 8},
                "fresh_native_decision_calls": {"test": 200, "train": 8}, "freeze_sha256": fingerprint(self.freeze),
                "recovered_checkpoints": {"test": int(self.recovered is not None and self.recovered >= 8),
                                          "train": int(self.recovered is not None and self.recovered < 8)},
                "ordered_original_and_fresh_checkpoints_sha256": fingerprint(ordered),
                "fresh_control_projections_sha256": fingerprint(controls), "reference_r8_csv_sha256": repack.focus.BASELINE_CSV,
                "release_sha256": self.stamp["release_sha256"], "authorization_sha256": self.stamp["authorization_sha256"],
                "qualification_sha256": self.release["qualification_sha256"], "submission_sha256": repack.audit.sha(self.expected),
                "schema_sha256": repack.audit.SCHEMA, "organizer_template_sha256": repack.audit.sha(self.template)}

    def rebuild(self):
        def read_row(item, witness):
            ordinal = witness["ordinal"]
            if item != self.items[ordinal]:
                raise AssertionError("wrong source requested")
            return self.fresh[ordinal]

        with patch.object(repack.audit, "TEMPLATE", repack.audit.sha(self.template)), \
             patch.object(repack, "RELEASE_SHA", fingerprint(self.release)), \
             patch.object(repack, "PLAN_SHA", fingerprint(self.plan)):
            return repack.rebuild(self.release, self.plan, self.freeze, self.audit, self.template, read_row)


class FrozenRepackTests(unittest.TestCase):
    def test_official_reversed_order_and_exact_utf8_quoting(self):
        for recovered in (None, 27):
            with self.subTest(recovered=recovered):
                fixture = Archive(recovered)
                raw = fixture.rebuild()
                self.assertEqual(raw, fixture.expected)
                self.assertEqual(len(raw.splitlines()), 201)
                self.assertIn("Été".encode("utf-8"), raw)
                self.assertIn(b'""issuer""', raw)
                self.assertNotIn(b"\r", raw)

    def test_wrong_audited_output_hash(self):
        fixture = Archive()
        fixture.audit["submission_sha256"] = fingerprint("different-submission")
        with self.assertRaises(ValueError):
            fixture.rebuild()

    def test_changed_checkpoint_bytes(self):
        fixture = Archive()
        fixture.fresh[20] += b" "
        with self.assertRaises(ValueError):
            fixture.rebuild()

    def test_recovery_authority_bound_despite_rehashed_witnesses(self):
        fixture = Archive(recovered=27)
        envelope = fixture.envelopes[27]
        envelope["recovery_authorization_sha256"] = fingerprint("unrelated-recovery-authorization")
        fixture.fresh[27] = canonical(envelope)
        fixture.rows[27]["checkpoint_sha256"] = repack.audit.sha(fixture.fresh[27])
        fixture.audit = fixture.make_audit()
        with self.assertRaises(ValueError):
            fixture.rebuild()

    def test_missing_training_witness(self):
        fixture = Archive()
        del fixture.rows[0]
        fixture.audit["freeze_sha256"] = fingerprint(fixture.freeze)
        with self.assertRaises(ValueError):
            fixture.rebuild()


if __name__ == "__main__":
    unittest.main()
