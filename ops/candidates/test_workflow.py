"""Exercise both candidate paths with visible fictional print and synthetic numerical answers."""
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch


from ops.candidates import run
from adapter import empty_extraction
from ledger import Ledger
from model import MODEL_ID, REVISION

decision = run.decision
focused = run.focused


NAME = "Orchard Paper Laboratory"
UID = "CHE-222.444.665"
BBAN = "44226688224466882"
ACCOUNT = "CH" + str(98 - int(BBAN + "121700") % 97).zfill(2) + BBAN
NUMBER = "FCT-8206"
ISSUE = "2026-04-08"


def fictional_pdf():
    lines = ((735, NAME), (675, f"Supplier VAT {UID}"), (605, f"Invoice number: {NUMBER}"),
             (535, "Issue date: 08.04.2026"), (400, f"Creditor IBAN {ACCOUNT}"),
             (290, "Total CHF 42.50"))
    content = "\n".join(f"BT /F1 17 Tf 46 {y} Td ({value}) Tj ET" for y, value in lines).encode("ascii")
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Count 1 /Kids [3 0 R] >>",
               b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
               b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
               b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
               b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream"]
    raw = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for index, obj in enumerate(objects, start=1):
        offsets.append(len(raw))
        raw.extend(f"{index} 0 obj\n".encode() + obj + b"\nendobj\n")
    xref = len(raw)
    raw.extend(f"xref\n0 {len(offsets)}\n".encode() + b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        raw.extend(f"{offset:010d} 00000 n \n".encode())
    return bytes(raw) + f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()


def make_ledger(path):
    with closing(sqlite3.connect(path)) as db:
        db.executescript("CREATE TABLE vendors(vendor_key, name, uid, iban);"
                         "CREATE TABLE blacklist(name, uid, iban);"
                         "CREATE TABLE paid_invoices(vendor_key, invoice_number, paid_on);")
        db.execute("INSERT INTO vendors VALUES (?,?,?,?)", (1, NAME, UID, ACCOUNT))
        db.execute("INSERT INTO paid_invoices VALUES (?,?,?)", (1, NUMBER, "2026-04-03"))
        db.commit()
    return Ledger(path)


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


class NumericalFixture:
    def __init__(self):
        self.metadata = {k: 0 for k in ("calls", "eos_stops", "length_stops", "generated_tokens", "prompt_tokens")}
        self.metadata["generation_s"] = 0.0
        self.decision_evidence = []
        self.focused_choices = 0
        self.lean_votes = 0

    def count(self, stop, tokens):
        self.metadata["calls"] += 1
        self.metadata[stop] += 1
        self.metadata["prompt_tokens"] += 2
        self.metadata["generated_tokens"] += tokens
        self.metadata["generation_s"] += .001

    def focused(self, native, question, payload, count):
        assert native is self and len(payload["options"]) == count
        verdict = "confirm" if payload["scope"] == "confirm" else "supported"
        selected = [i for i, option in enumerate(payload["options"].values()) if option.get("verdict") == verdict]
        assert selected, "The fictional visible print did not supply a supported focused choice."
        self.focused_choices += 1
        self.count("length_stops", 1)
        return selected[0]

    def lean(self, prompt, count):
        options = json.loads(prompt.split("\nOPTIONS ", 1)[1])
        wanted = NUMBER if "The field is number." in prompt else ISSUE
        selected = [i for i, option in enumerate(options)
                    if option["kind"] == "printed" and option["value"] == wanted]
        assert len(options) == count and len(selected) == 1, "Expected one witnessed printed choice."
        self.lean_votes += 1
        return {"logits": [2.0 if i == selected[0] else 0.0 for i in range(count)],
                "token_ids": list(range(100, 100 + count)), "prompt_tokens": 2, "seconds": .001}

    def generate(self, messages, max_tokens):
        assert max_tokens == 48
        evidence = json.loads(messages[1]["content"])
        self.decision_evidence.append(evidence)
        self.count("eos_stops", 3)
        # Opposite fictional answers expose accidental inheritance across branches.
        label = "not_pay" if evidence["ledger"]["paid_before_invoice_issue"] is True else "pay"
        return json.dumps({"disposition": label}), "stop", 2, 3


def source_fixture(pdf, ledger_sha256):
    prior = empty_extraction()
    prior["issuer"]["name"] = NAME
    prior.update(currency="CHF", total=42.5)
    pdf_hash = sha256(pdf).hexdigest()
    ident = "doc-" + pdf_hash[:12]
    raw = canonical({"id": ident, "split": "test", "model": MODEL_ID, "revision": REVISION,
                     "status": "accepted", "pdf_sha256": pdf_hash, "ledger_sha256": ledger_sha256,
                     "manifest_sha256": sha256(b"fictional source manifest").hexdigest(),
                     "pages": [{"page": 1, "source": "ocr"}], "generation": {"calls": 2}, "lookup": {},
                     "extraction": prior, "disposition": "not_pay"})
    item = {"id": ident, "pdf_sha256": pdf_hash, "baseline_sha256": sha256(raw).hexdigest()}
    return raw, item, prior


class CandidateWorkflow(unittest.TestCase):
    def test_each_branch_decides_on_its_own_printed_extraction(self):
        with TemporaryDirectory() as directory:
            work = Path(directory)
            ledger_path = work / "fictional.sqlite"
            ledger = make_ledger(ledger_path)
            ledger_sha = sha256(ledger_path.read_bytes()).hexdigest()
            pdf = fictional_pdf()
            baseline, item, prior = source_fixture(pdf, ledger_sha)
            fake = NumericalFixture()
            rows = {}
            with decision.decision_session(fake) as r8, patch.object(focused.adjudicate, "decide", fake.focused), \
                    patch.object(run, "open_ballot", return_value=fake.lean):
                runtime = SimpleNamespace(native=fake, ledger=ledger, r8=r8, ledger_sha256=ledger_sha,
                                          model_profile={"execution": "synthetic_fixture"})
                for method in ("focused", "lean"):
                    scratch = work / method
                    scratch.mkdir(mode=0o700)
                    rows[method] = run.process_row(pdf_bytes=pdf, baseline_raw=baseline, item=item,
                        runtime=runtime, workdir=scratch, method=method, source_sha256=run.pipeline_fingerprint(),
                        execution="synthetic")
                with self.assertRaises(ValueError):
                    run.process_row(pdf_bytes=pdf, baseline_raw=baseline, item=item, runtime=runtime,
                        workdir=work, method="lean", source_sha256=run.pipeline_fingerprint(),
                        execution="fresh_native")

            focused_row, lean_row = rows["focused"], rows["lean"]
            focused_expected = json.loads(json.dumps(prior))
            focused_expected["issuer"]["uid"] = UID
            focused_expected["payment"]["iban"] = ACCOUNT
            lean_expected = {**focused_expected, "number": NUMBER, "issued_on": ISSUE}
            self.assertEqual([r["extraction"] for r in rows.values()], [focused_expected, lean_expected])
            self.assertEqual([r["mode"] for r in rows.values()], ["synthetic", "synthetic"])
            self.assertEqual(fake.decision_evidence,
                [{"printed": row["extraction"], "ledger": ledger.flags(row["extraction"])} for row in rows.values()])
            self.assertEqual([r["flags"]["paid_before_invoice_issue"] for r in rows.values()], [None, True])
            self.assertEqual([r["decision"]["disposition"] for r in rows.values()], ["pay", "not_pay"])
            for row in rows.values():
                self.assertEqual(row["decision"]["extraction_sha256"], sha256(canonical(row["extraction"])).hexdigest())
                self.assertEqual(row["decision"]["flags_sha256"], sha256(canonical(row["flags"])).hexdigest())
            self.assertEqual(fake.lean_votes, 4)
            self.assertGreaterEqual(fake.focused_choices, 8)
            self.verify_rollback(work, pdf, ledger, ledger_sha, item, baseline)
            print("CANDIDATE_WORKFLOW_FIXTURE", json.dumps({
                "fictional_pdfs": 1, "fictional_ledger_snapshots": 1, "branches": 2, "native_model_calls": 0,
                "focused_test_double_choices": fake.focused_choices, "lean_test_double_ballots": fake.lean_votes,
                "separate_decision_test_double_generations": len(fake.decision_evidence),
                "verified_focused_fields": 2, "verified_lean_fields": 4, "real_qr_decodes": 0,
                "distinct_recomputed_paid_before_issue_flags": 2, "rollback_fields_verified": 4,
                "release_mode_rejected_fixture_runtime": True, "rollback_test_double_generations": 1,
            }, sort_keys=True))

    def verify_rollback(self, work, pdf, ledger, ledger_sha, item, baseline):
        checkpoint = json.loads(baseline)
        prior = checkpoint["extraction"]
        prior["issuer"]["uid"] = "retained-uid"
        prior["payment"]["iban"] = "retained-account"
        prior.update(number="retained-number", issued_on=None)
        baseline = canonical(checkpoint)
        source = {**item, "baseline_sha256": sha256(baseline).hexdigest()}
        fake = NumericalFixture()
        def tied_ballot(prompt, count):
            vote = fake.lean(prompt, count)
            return {**vote, "logits": [0.0] * count}
        with decision.decision_session(fake) as r8, patch.object(run, "open_ballot", return_value=tied_ballot), \
                patch.object(focused.adjudicate, "decide", side_effect=AssertionError("Populated focused field reread")):
            runtime = SimpleNamespace(native=fake, ledger=ledger, r8=r8, ledger_sha256=ledger_sha,
                                      model_profile={"execution": "synthetic_fixture"})
            result = run.process_row(pdf_bytes=pdf, baseline_raw=baseline, item=source, runtime=runtime,
                workdir=work, method="lean", source_sha256=run.pipeline_fingerprint(), execution="synthetic")
        self.assertEqual(result["extraction"], prior)
        self.assertEqual(fake.lean_votes, 4)
        self.assertEqual(len(fake.decision_evidence), 1)
        self.assertEqual(fake.decision_evidence[0], {"printed": prior, "ledger": ledger.flags(prior)})


if __name__ == "__main__":
    unittest.main()
