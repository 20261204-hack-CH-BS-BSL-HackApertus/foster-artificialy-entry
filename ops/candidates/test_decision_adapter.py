"""Fictional SQLite and generated answers exercise the actual R8 loopback and receipt binding."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

import decision


class FictionalNative:
    def __init__(self):
        self.metadata = dict.fromkeys(decision.COUNTERS, 0)
        self.seen = []

    def generate(self, messages, max_tokens):
        if max_tokens != 48:
            raise AssertionError("Expected the registered disposition request.")
        evidence = json.loads(messages[1]["content"])
        self.seen.append(evidence)
        flags = evidence["ledger"]
        matched = flags["printed_iban_matches_vendor"] is True and flags["paid_before_invoice_issue"] is False
        answer = "pay" if matched else "not_pay"
        for key, value in dict(calls=1, eos_stops=1, prompt_tokens=20,
                               generated_tokens=4, generation_s=0.25).items():
            self.metadata[key] += value
        return json.dumps({"disposition": answer}), "stop", 20, 4


def synthetic_ledger(path):
    db = sqlite3.connect(path)
    try:
        db.executescript("""
            CREATE TABLE vendors(vendor_key, name, uid, iban);
            CREATE TABLE blacklist(name, uid, iban);
            CREATE TABLE paid_invoices(vendor_key, invoice_number, paid_on);
            INSERT INTO vendors VALUES('fixture-vendor','Fictional Supplier','fixture-uid','fixture-account');
            INSERT INTO paid_invoices VALUES('fixture-vendor','fixture-invoice','2090-03-01');
        """)
    finally:
        db.close()
    return sha256(path.read_bytes()).hexdigest()


class DecisionTest(unittest.TestCase):
    def test_two_fresh_calls_bind_separate_printed_extractions_and_recomputed_flags(self):
        original = decision.validate_extraction({"number": "fixture-invoice", "issued_on": "2090-02-01",
            "issuer": {"name": "Fictional Supplier", "uid": "fixture-uid"}})
        revised = deepcopy(original)
        revised["payment"]["iban"] = "fixture-account"
        native = FictionalNative()
        with TemporaryDirectory() as folder:
            path = Path(folder) / "input.sqlite"
            digest = synthetic_ledger(path)
            with self.assertRaises(ValueError):
                decision.verified_ledger(path, "0" * 64, folder)
            ledger = decision.verified_ledger(path, digest, folder)
            with decision.decision_session(native) as r8:
                first_flags, first = decision.fresh_decision(r8, ledger, original)
                second_flags, second = decision.fresh_decision(r8, ledger, revised)
        self.assertEqual(len(native.seen), 2)
        self.assertEqual([row["printed"] for row in native.seen], [original, revised])
        self.assertEqual([row["ledger"] for row in native.seen], [first_flags, second_flags])
        self.assertEqual([first["disposition"], second["disposition"]], ["not_pay", "pay"])
        self.assertEqual(first["generation"], second["generation"])
        self.assertEqual(first["generation"]["calls"], 1)
        self.assertIsNone(first_flags["printed_iban_matches_vendor"])
        self.assertIs(second_flags["printed_iban_matches_vendor"], True)
        self.assertIs(second_flags["paid_before_invoice_issue"], False)
        self.assertIs(ledger.flags({**revised, "issued_on": "2090-04-01"})["paid_before_invoice_issue"], True)
        with self.assertRaises(ValueError):
            decision.verify_fresh(first, revised, second_flags)
        with self.assertRaises(ValueError):
            decision.verify_fresh(second, revised, first_flags)
        for counts in ({**second["generation"], "length_stops": 1},
                       {**second["generation"], "generation_s": 0}):
            with self.assertRaises(ValueError):
                decision.verify_fresh({**second, "generation": counts}, revised, second_flags)


if __name__ == "__main__":
    unittest.main()
