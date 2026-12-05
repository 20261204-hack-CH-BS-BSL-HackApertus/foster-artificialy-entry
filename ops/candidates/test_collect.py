"""Exercise the 200-receipt collector with generated invoices and simulated decisions."""

import csv
import io
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from offline.ledger import Ledger
from ops.candidates import collect
from ops.reproduction.reconstruct import MODEL, REVISION


NAME = 'Fictional Paper, "Étoile"'
UID = "CHE-000.000.000"
ACCOUNT = "FICTIONAL ACCOUNT"


def wire(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def digest(raw):
    return sha256(raw).hexdigest()


def extraction(index):
    address = dict.fromkeys(("street", "house_number", "zip", "city", "country"))
    return {"number": f"DRAFT-{index}", "issued_on": None, "due_on": None, "currency": "CHF",
            "issuer": {"name": NAME, "uid": UID if index % 2 == 0 else None, "address": address},
            "subtotal": None, "total": 18.25,
            "payment": {"iban": ACCOUNT if index % 3 == 1 else None, "reference": None}}


def schema_node(key, value):
    if isinstance(value, dict):
        return {"type": "object", "properties": {k: schema_node(k, v) for k, v in value.items()}}
    if key in ("total", "subtotal"):
        scalar = {"type": "number"}
    elif key in ("issued_on", "due_on"):
        scalar = {"type": "string", "format": "date"}
    else:
        scalar = {"type": "string"}
    return {"anyOf": [scalar, {"type": "null"}]}


def fake_decision(value, flags, label):
    return {"policy_id": "original-r8", "disposition": label,
            "generation": {"calls": 1, "eos_stops": 1, "length_stops": 0, "prompt_tokens": 30,
                           "generated_tokens": 4, "generation_s": 1.2},
            "extraction_sha256": digest(wire(value)), "flags_sha256": digest(wire(flags))}


class CandidateCollectionFixture(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.ledger_path = Path(scratch.name).resolve() / "fictional.sqlite"
        with closing(sqlite3.connect(self.ledger_path)) as conn:
            conn.executescript("CREATE TABLE vendors(vendor_key, name, uid, iban);"
                               "CREATE TABLE blacklist(name, uid, iban);"
                               "CREATE TABLE paid_invoices(vendor_key, invoice_number, paid_on);")
            conn.execute("INSERT INTO vendors VALUES (?,?,?,?)", (1, NAME, UID, ACCOUNT))
            conn.execute("INSERT INTO paid_invoices VALUES (?,?,?)", (1, "FINAL-0", "2026-03-01"))
            conn.commit()
        self.ledger = Ledger(self.ledger_path)
        self.ledger_sha = digest(self.ledger_path.read_bytes())
        self.source_sha = digest(b"fictional candidate source")
        self.schema_raw = wire({**schema_node("invoice", extraction(0)), "$defs": {}})

    def batch(self, method):
        docs, originals, receipts = [], {}, {}
        for index in range(200):
            pdf_sha = digest(f"Fictional opaque PDF witness {index}".encode())
            ident = "doc-" + pdf_sha[:12]
            before = extraction(index)
            original = wire({"model": MODEL, "revision": REVISION, "id": ident, "split": "test",
                             "status": "accepted", "pdf_sha256": pdf_sha, "ledger_sha256": self.ledger_sha,
                             "manifest_sha256": digest(b"fictional original manifest"),
                             "pages": [{"page": 1, "source": "ocr"}], "generation": {"calls": 2},
                             "lookup": {}, "extraction": before, "disposition": "not_pay"})
            doc = {"id": ident, "pdf_sha256": pdf_sha, "baseline_sha256": digest(original)}
            docs.append(doc)
            originals[doc["baseline_sha256"]] = original
            after = deepcopy(before)
            after["issuer"]["uid"] = UID
            after["payment"]["iban"] = ACCOUNT
            if method == "lean":
                after.update(number=f"FINAL-{index}", issued_on="2026-04-01")
            flags = self.ledger.flags(after)
            label = "not_pay" if flags["paid_before_invoice_issue"] is True else "pay"
            receipts[ident] = wire({"format": "foster-portable-candidate-row-v1", "method": method,
                                    "mode": "synthetic", **doc, "source_sha256": self.source_sha,
                                    "ledger_sha256": self.ledger_sha, "extraction": after, "flags": flags,
                                    "decision": fake_decision(after, flags, label)})
        stream = io.StringIO(newline="")
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("id", "extraction", "disposition"))
        writer.writerows((doc["id"], "", "") for doc in reversed(docs))
        sources = {"format": "foster-portable-candidate-sources-v1", "method": method,
                   "ledger_sha256": self.ledger_sha, "source_sha256": self.source_sha, "documents": docs}
        return stream.getvalue().encode(), sources, receipts, originals

    def validate(self, method, batch, *, fixture=True):
        template, sources, receipts, originals = batch
        return collect.validate_batch(method, template, self.schema_raw, wire(sources), receipts,
                                      originals, self.ledger_path, fixture=fixture)

    def test_order_types_both_masks_and_no_synthetic_release(self):
        for method in ("focused", "lean"):
            batch = self.batch(method)
            _, sources, receipts, _ = batch
            raw, aggregate = self.validate(method, batch)
            self.assertEqual((aggregate["rows"], aggregate["mode"], aggregate["fresh_native_decisions"]),
                             (200, "synthetic", 0))
            self.assertEqual(aggregate["submission_sha256"], digest(raw))
            reader = csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""), strict=True)
            self.assertEqual(reader.fieldnames, ["id", "extraction", "disposition"])
            records = list(reader)
            order = [doc["id"] for doc in reversed(sources["documents"])]
            self.assertEqual(len(records), 200)
            self.assertEqual([row["id"] for row in records], order)
            for row in records:
                receipt = json.loads(receipts[row["id"]])
                self.assertEqual(row["extraction"].encode(), wire(receipt["extraction"]))
                self.assertEqual(row["disposition"], receipt["decision"]["disposition"])
            first_source = json.loads(receipts[sources["documents"][0]["id"]])
            self.assertEqual(first_source["decision"]["disposition"], "pay" if method == "focused" else "not_pay")
            with self.assertRaisesRegex(ValueError, "official_template_schema_and_ledger_required"):
                self.validate(method, batch, fixture=False)
            doc = sources["documents"][0]
            # Exercise the native row-mode guard separately, under fictional baseline pins.
            with patch.object(collect.original, "LEDGER", self.ledger_sha), \
                 patch.object(collect.original, "MANIFEST", digest(b"fictional original manifest")), \
                 self.assertRaisesRegex(ValueError, "wrong_receipt_method_or_mode"):
                collect.validated_row(method, doc, sources, receipts[doc["id"]],
                                      batch[3][doc["baseline_sha256"]], json.loads(self.schema_raw),
                                      self.ledger, fixture=False)
        print("CANDIDATE_COLLECTION_FIXTURE", json.dumps({"synthetic_rows": 200, "methods": 2,
              "exact_organizer_order": True, "rejected_in_release_mode": True}, sort_keys=True))

    def test_incomplete_duplicate_or_replaced_sources_are_rejected(self):
        template, sources, receipts, originals = self.batch("lean")
        first, second = sources["documents"][:2]
        missing = receipts.copy()
        del missing[first["id"]]
        broken_sources = deepcopy(sources)
        broken_sources["documents"][1] = first
        wrong_originals = {**originals, first["baseline_sha256"]: originals[second["baseline_sha256"]]}
        for variant in ((template, sources, missing, originals), (template, broken_sources, receipts, originals),
                        (template, sources, receipts, wrong_originals)):
            with self.assertRaises(ValueError):
                self.validate("lean", variant)

    def test_disallowed_changes_stale_decisions_and_false_flags_are_rejected(self):
        for method in ("focused", "lean"):
            template, sources, receipts, originals = self.batch(method)
            ident = sources["documents"][0]["id"]
            original = json.loads(receipts[ident])
            mutations = ("overwritten_uid", "overwritten_iban", "currency", "stale_input", "false_flags",
                         "wrong_method", "untyped_total")
            if method == "focused":
                mutations += ("number",)
            for name in mutations:
                with self.subTest(method=method, mutation=name):
                    row = deepcopy(original)
                    target = ident
                    value = row["extraction"]
                    if name == "overwritten_uid":
                        value["issuer"]["uid"] = "DIFFERENT FICTIONAL UID"
                    elif name == "overwritten_iban":
                        target = sources["documents"][1]["id"]
                        row = json.loads(receipts[target])
                        value = row["extraction"]
                        value["payment"]["iban"] = "OTHER FICTIONAL ACCOUNT"
                    elif name == "currency":
                        value["currency"] = "EUR"
                    elif name == "number":
                        value["number"] = "UNREGISTERED-CHANGE"
                    elif name == "stale_input":
                        value["payment"]["iban"] = None
                    elif name == "wrong_method":
                        row["method"] = "focused" if method == "lean" else "lean"
                    elif name == "untyped_total":
                        value["total"] = "18.25"
                    flags = self.ledger.flags(value)
                    if name == "false_flags":
                        flags["blacklist_match"] = True
                    row["flags"] = flags
                    if name != "stale_input":
                        row["decision"] = fake_decision(value, flags, "pay")
                    changed = {**receipts, target: wire(row)}
                    with self.assertRaises(ValueError):
                        self.validate(method, (template, sources, changed, originals))


if __name__ == "__main__":
    unittest.main()
