"""Synthetic fixtures for the focused offline replay and its byte comparison."""
import copy
import csv
import hashlib
import io
import json
import unittest
from unittest.mock import patch

import replay_focused as replay


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def csv_rows(rows):
    stream = io.StringIO(newline="")
    csv.writer(stream, lineterminator="\n").writerows(rows)
    return stream.getvalue().encode("utf-8")


def fixture():
    docs, cases, items = [], [], []
    for position in range(208):
        token = f"synthetic-position-{position}".encode()
        ident = "doc-" + sha(token)[:12]
        split = "train" if position < 8 else "test"
        pdf, row = sha(b"pdf-" + token), sha(b"row-" + token)
        docs.append(dict(id=ident, split=split, sha256=pdf, size=100 + position))
        cases.append(dict(id=ident, split=split, position=position,
                          pdf_sha256=pdf, checkpoint_sha256=row))
        items.append(dict(id=ident, split=split, pdf_sha256=pdf, source_checkpoint_sha256=row))
    plan = dict(version=1, phase="focused_candidate", manifest_sha256=replay.audit.MANIFEST,
                ledger_sha256=replay.audit.LEDGER, fields=list(replay.FIELDS), shards=18,
                bindings={"runtime_source_sha256": replay.RUNTIME}, documents=items,
                image="registry.example/workbench/competition-combined-extraction@sha256:" + replay.IMAGE_DIGEST)
    original = {"version": 1, "inputs": {"manifest_sha256": replay.audit.MANIFEST,
                 "ledger_sha256": replay.audit.LEDGER, "schema_sha256": replay.audit.SCHEMA,
                 "template_sha256": replay.audit.TEMPLATE, "snapshot_manifest_sha256": replay.audit.SNAPSHOT},
                "cases": cases}
    return plan, original, docs


def references():
    _, _, docs = fixture()
    order = [d["id"] for d in reversed(docs) if d["split"] == "test"]
    values = {"z": "Rôle, \"A\"", "a": {"print": "Málaga"}}
    json_cell = json.dumps(values, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    raw = csv_rows([replay.audit.COLUMNS, *((ident, json_cell, "not_pay") for ident in order)])
    return docs, order, values, raw


class Selection(unittest.TestCase):
    def test_full_and_sorted_partial(self):
        self.assertEqual(replay.select_positions(6, []), list(range(6)))
        self.assertEqual(replay.select_positions(6, [5, 0, 3]), [0, 3, 5])

    def test_eighteen_strided_shards_cover_every_position_once(self):
        shards = [replay.select_positions(208, [], shard=i) for i in range(18)]
        self.assertEqual(shards[3], list(range(3, 208, 18)))
        self.assertEqual(sorted(p for shard in shards for p in shard), list(range(208)))

    def test_reject_invalid_positions_and_shards(self):
        for positions, shard in (([-1], None), ([208], None), ([True], None), ([1, 1], None),
                                 (["2"], None), ([0], 0), ([], -1), ([], 18), ([], True)):
            with self.subTest(positions=positions, shard=shard), self.assertRaises(ValueError):
                replay.select_positions(208, positions, shard=shard)


class Alignment(unittest.TestCase):
    def test_full_matching_membership(self):
        plan, original, docs = fixture()
        replay.align(plan, original, docs)

    def test_cannot_swap_original_checkpoints_or_move_a_pdf(self):
        for target, key in (("cases", "checkpoint_sha256"), ("cases", "position"),
                            ("cases", "id"), ("documents", "pdf_sha256"), ("documents", "split")):
            plan, original, docs = fixture()
            container = original if target == "cases" else plan
            container[target][0][key] = container[target][8][key]
            with self.subTest(target=target, key=key), self.assertRaises(ValueError):
                replay.align(plan, original, docs)

    def test_method_ledger_and_source_are_pinned(self):
        plan, original, docs = fixture()
        mutations = {"phase": "other-method", "shards": 1, "fields": list(reversed(replay.FIELDS)),
                     "ledger_sha256": sha(b"another-ledger"), "manifest_sha256": sha(b"other-manifest"),
                     "bindings": {"runtime_source_sha256": sha(b"other-source")},
                     "image": "registry.example/workbench/competition-combined-extraction@sha256:" + sha(b"other-image")}
        for key, changed in mutations.items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                replay.align({**plan, key: changed}, original, docs)

    def test_incomplete_plan_and_unexpected_document_field(self):
        plan, original, docs = fixture()
        with self.assertRaises(ValueError):
            replay.align({**plan, "documents": plan["documents"][:-1]}, original, docs)
        extra = copy.deepcopy(plan)
        extra["documents"][10]["unexpected"] = True
        with self.assertRaises(ValueError):
            replay.align(extra, original, docs)


class OfficialCsv(unittest.TestCase):
    def test_physical_record_is_canonical_sorted_utf8_and_lf(self):
        sample = {"id": "fixture", "extraction": {"z": "é", "a": "A,B"}, "disposition": "pay"}
        self.assertEqual(replay.projected_line(sample), 'fixture,"{""a"":""A,B"",""z"":""é""}",pay\n'.encode())

    def test_template_order_comes_from_blank_csv(self):
        docs, order, _, _ = references()
        raw = csv_rows([replay.audit.COLUMNS, *((ident, "", "") for ident in order)])
        with patch.object(replay.audit, "TEMPLATE", sha(raw)):
            self.assertEqual(list(replay.template_order(raw, docs)), order)
            with self.assertRaises(ValueError):
                replay.template_order(raw + b"\n", docs)

    def test_substituted_membership_and_nonempty_template_rejected_even_when_hash_matches(self):
        docs, order, _, _ = references()
        rows = [(ident, "", "") for ident in order]
        for changed in ((order[1], "", ""), (docs[0]["id"], "", ""), (order[0], "{}", "")):
            raw = csv_rows([replay.audit.COLUMNS, changed, *rows[1:]])
            with self.subTest(changed=changed), patch.object(replay.audit, "TEMPLATE", sha(raw)), self.assertRaises(ValueError):
                replay.template_order(raw, docs)

    def test_complete_and_partial_replay_report_exact_physical_matches(self):
        _, order, values, raw = references()
        fresh = {key: replay.projected_line(dict(id=key, extraction=values, disposition="not_pay")) for key in order}
        selections = [fresh, {order[13]: fresh[order[13]]}, {order[13]: fresh[order[13]].replace(b"not_pay", b"pay")}]
        for selection, exact in zip(selections, (200, 1, 0)):
            with self.subTest(size=len(selection), exact=exact):
                result = replay.compare_bytes(raw, sha(raw), order, selection)
                self.assertEqual((result["selected_test"], result["test_exact"], result["test_total"]),
                                 (len(selection), exact, 200))
                self.assertEqual(result["reference_sha256"], sha(raw))

    def test_reference_digest_order_and_wire_representation(self):
        _, order, _, raw = references()
        wrong = raw.replace(b"\n", b"\r\n")
        for data, pin, template in ((raw, sha(b"wrong-reference"), order), (raw, sha(raw), order[::-1]),
                                    (wrong, sha(wrong), order)):
            with self.subTest(length=len(data), pin=pin), self.assertRaises(ValueError):
                replay.compare_bytes(data, pin, template, {})


if __name__ == "__main__":
    unittest.main()
