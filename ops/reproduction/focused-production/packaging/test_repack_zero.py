"""Synthetic tests for the mixed primary and zero-survivor focused archive."""
import unittest
from unittest.mock import patch

import repack_zero
from test_repack import Archive, canonical, fingerprint


PHASE = "focused_zero_repair"
PRIMARY = "fixture/primary"
REPAIR = "fixture/replacement"
SHARD = 12
MISSING = list(range(SHARD, 208, 18))
PSTART = "2001-01-02T03:00:00Z"
PWRITE = "2001-01-02T03:01:00Z"
PEND = "2001-01-02T03:02:00Z"
OBSERVED = "2001-01-02T03:03:00Z"
RSTART = "2001-01-02T03:04:00Z"
RWRITE = "2001-01-02T03:05:00Z"
REND = "2001-01-02T03:06:00Z"
LINKS = ("shard", "plan_sha256", "release_sha256", "authorization_sha256")
REPAIR_LINKS = ("repair_phase", "repair_registration_sha256", "recovery_sha256", "recovery_authorization_sha256")


def object_ref(pin, byte_count=1, etag='"0xAAAAAAAA"', utc=PWRITE):
    return {"sha256": pin, "size": byte_count, "etag": etag, "created_utc": utc, "written_utc": utc}


def arm(execution, status, start, end):
    return {"execution": execution, "status": status, "started_utc": start, "finished_utc": end}


def registration(base):
    return {"version": 1, "phase": PHASE, "primary_release_sha256": base.stamp["release_sha256"],
            "primary_authorization_sha256": base.stamp["authorization_sha256"],
            "primary_plan_sha256": base.stamp["plan_sha256"], "primary_output_prefix": PRIMARY,
            "output_prefix": REPAIR, "image": base.release["image"], "caveat": "Synthetic history caveat.",
            "predecessor_registration_sha256": fingerprint("synthetic-predecessor"),
            "qa_receipt_sha256": fingerprint("synthetic-cpu"), "source_lock_sha256": fingerprint("synthetic-sources"),
            "worker_sha256": fingerprint("synthetic-repair-worker"), "bootstrap_sha256": fingerprint("synthetic-boot")}


class MixedArchive:
    def __init__(self):
        self.base = Archive()
        self.reg = registration(self.base)
        self.reg_pin = fingerprint(self.reg)
        self.proposal = fingerprint("synthetic-zero-plan")
        self.permission = fingerprint("synthetic-zero-authorization")
        self.scopes = [self.scope(i) for i in range(18)]
        self.objects = self.other_objects()
        for ordinal in range(208):
            self.bind_native_row(ordinal)
        self.frozen = self.freeze()
        self.base.freeze = self.frozen
        self.report = self.report_for_current_rows()

    def scope(self, shard):
        before = arm(f"fixture-primary-{shard}", "Succeeded", PSTART, PEND)
        status = f"{PRIMARY}/outputs/status/{shard}.json"
        if shard == SHARD:
            before = dict(before, status="Failed", finished_utc=None)
            fresh = arm("fixture-replacement", "Succeeded", RSTART, REND)
            return {"shard": shard, "original": before, "repair": fresh, "resolution": "zero_survivors_repaired",
                    "retained": [], "missing": list(MISSING), "terminal_observed_utc": OBSERVED,
                    "repair_plan_sha256": self.proposal, "repair_authorization_sha256": self.permission,
                    "status_or_closure_key": f"{REPAIR}/shards/{SHARD}/status.json"}
        return {"shard": shard, "original": before, "repair": None, "resolution": "primary_completed",
                "retained": list(range(shard, 208, 18)), "missing": [], "status_or_closure_key": status}

    def other_objects(self):
        result = {f"{REPAIR}/registration.json": object_ref(self.reg_pin, len(canonical(self.reg))),
                  f"{REPAIR}/worker.zip": object_ref(self.reg["worker_sha256"])}
        base = f"{REPAIR}/shards/{SHARD}"
        for name, digest in (("plan", self.proposal), ("authorization", self.permission), ("intent", fingerprint("intent")),
                             ("ack", fingerprint("ack")), ("started", fingerprint("started"))):
            result[f"{base}/{name}.json"] = object_ref(digest, utc=RSTART)
        for s in self.scopes:
            t = REND if s["shard"] == SHARD else PEND
            result[s["status_or_closure_key"]] = object_ref(fingerprint(["status", s["shard"]]), utc=t)
        return result

    def bind_native_row(self, ordinal):
        row, env = self.base.rows[ordinal], self.base.envelopes[ordinal]
        scope = self.scopes[row["shard"]]
        recovered = ordinal in MISSING
        event = scope["repair" if recovered else "original"]
        stem = row["split"] + "/" + row["id"] + ".json"
        if recovered:
            env.update(attempt=1, repair_phase=PHASE, recovery_sha256=self.proposal,
                       recovery_authorization_sha256=self.permission, repair_registration_sha256=self.reg_pin,
                       repair_worker_sha256=self.reg["worker_sha256"])
            prefix = f"{REPAIR}/shards/{SHARD}"
            row_key, journal_key = f"{prefix}/rows/{stem}", f"{prefix}/journal/{ordinal}.json"
        else:
            row_key = f"{PRIMARY}/outputs/rows/{stem}"
            journal_key = f"{PRIMARY}/journal/{row['shard']}/{ordinal}.json"
        row.update(attempt=int(recovered), writer=event["execution"], writer_status=event["status"],
                   row_key=row_key, journal_key=journal_key)
        self.refresh(ordinal)

    def refresh(self, ordinal):
        row, env = self.base.rows[ordinal], self.base.envelopes[ordinal]
        raw = canonical(env)
        self.base.fresh[ordinal] = raw
        row["checkpoint_sha256"] = repack_zero.prior.audit.sha(raw)
        marker = {"version": 1, "ordinal": ordinal, "checkpoint_sha256": row["checkpoint_sha256"]}
        keys = LINKS + REPAIR_LINKS if row["attempt"] == 1 else LINKS
        marker.update({k: env[k] for k in keys if k in env})
        utc = RWRITE if ordinal in MISSING else PWRITE
        self.objects[row["row_key"]] = object_ref(row["checkpoint_sha256"], len(raw), row["etag"], utc)
        self.objects[row["journal_key"]] = object_ref(fingerprint(marker), len(canonical(marker)), utc=utc)

    def freeze(self):
        base = self.base
        return {"version": 1, "phase": PHASE, "purpose": "tournament_exploratory", "formal_confirmation_status": "inconclusive",
                "release_sha256": base.stamp["release_sha256"], "authorization_sha256": base.stamp["authorization_sha256"],
                "plan_sha256": base.release["plan_sha256"], "registration_sha256": self.reg_pin,
                "qualification_sha256": base.release["qualification_sha256"], "source_image": base.plan["image"],
                "primary_prefix": PRIMARY, "repair_prefix": REPAIR, "coverage": {"test": 200, "train": 8},
                "caveat": self.reg["caveat"], "repair_plan_sha256": self.proposal, "repair_authorization_sha256": self.permission,
                "rows": base.rows, "shards": self.scopes, "objects": self.objects}

    def report_for_current_rows(self):
        result = self.base.make_audit()
        for key in ("phase", "purpose", "registration_sha256", "caveat", "repair_plan_sha256", "repair_authorization_sha256"):
            result[key] = self.frozen[key]
        result["recovered_checkpoints"] = {"test": len(MISSING), "train": 0}
        result["shard_resolutions"] = [
            {k: s[k] for k in ("shard", "original", "repair", "resolution", "terminal_observed_utc") if k in s}
            for s in self.scopes]
        return result

    def rebuild(self):
        base = self.base
        def read_row(item, witness):
            ordinal = witness["ordinal"]
            if item != base.items[ordinal]:
                raise AssertionError("unbound synthetic source read")
            return base.fresh[ordinal]
        with patch.object(repack_zero.prior, "RELEASE_SHA", fingerprint(base.release)), \
             patch.object(repack_zero.prior, "PLAN_SHA", fingerprint(base.plan)), \
             patch.object(repack_zero.prior.audit, "TEMPLATE", repack_zero.prior.audit.sha(base.template)):
            return repack_zero.rebuild(base.release, base.plan, self.reg, self.frozen, self.report, base.template, read_row)


class MixedArchiveTests(unittest.TestCase):
    def test_rebuilds_197_primary_and_11_replacements_with_nullable_provider_end(self):
        fixture = MixedArchive()
        raw = fixture.rebuild()
        self.assertEqual(raw, fixture.base.expected)
        self.assertEqual(len(raw.splitlines()), 201)
        self.assertIn("Été".encode(), raw)
        self.assertEqual(sum(row["attempt"] == 0 for row in fixture.base.rows), 197)
        self.assertIsNone(fixture.scopes[SHARD]["original"]["finished_utc"])

    def test_missing_repair_registration_after_hashes_are_recommitted(self):
        fixture = MixedArchive()
        n = MISSING[0]
        del fixture.base.envelopes[n]["repair_registration_sha256"]
        fixture.refresh(n)
        fixture.report = fixture.report_for_current_rows()
        with self.assertRaises(ValueError):
            fixture.rebuild()

    def test_wrong_recorded_writer(self):
        fixture = MixedArchive()
        fixture.base.rows[MISSING[0]]["writer"] = fixture.scopes[0]["original"]["execution"]
        fixture.report = fixture.report_for_current_rows()
        with self.assertRaises(ValueError):
            fixture.rebuild()

    def test_failed_primary_cannot_be_reused_as_replacement(self):
        fixture = MixedArchive()
        scope = fixture.scopes[SHARD]
        scope["repair"]["execution"] = scope["original"]["execution"]
        for n in MISSING:
            fixture.base.rows[n]["writer"] = scope["original"]["execution"]
        fixture.report = fixture.report_for_current_rows()
        with self.assertRaises(ValueError):
            fixture.rebuild()

    def test_foreign_row_route(self):
        fixture = MixedArchive()
        row = fixture.base.rows[MISSING[0]]
        old = row["row_key"]
        row["row_key"] = f"{PRIMARY}/outputs/rows/{row['split']}/{row['id']}.json"
        fixture.objects[row["row_key"]] = fixture.objects.pop(old)
        fixture.report = fixture.report_for_current_rows()
        with self.assertRaises(ValueError):
            fixture.rebuild()

    def test_unrelated_approval_even_with_coherent_row_hash(self):
        fixture = MixedArchive()
        n = MISSING[1]
        fixture.base.envelopes[n]["recovery_authorization_sha256"] = fingerprint("different-approval")
        fixture.refresh(n)
        fixture.report = fixture.report_for_current_rows()
        with self.assertRaises(ValueError):
            fixture.rebuild()

    def test_incorrect_audited_physical_csv(self):
        fixture = MixedArchive()
        fixture.report["submission_sha256"] = fingerprint("different-physical-csv")
        with self.assertRaises(ValueError):
            fixture.rebuild()


if __name__ == "__main__":
    unittest.main()
