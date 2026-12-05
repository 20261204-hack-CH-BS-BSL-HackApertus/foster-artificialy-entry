"""Validate structured recovery requests with fictional invoice evidence and a mocked model."""
import json
import unittest
from unittest.mock import Mock, patch

import structured
from config import ServiceError
from model import MODEL_ID


def invoice():
    return {
        "number": "DEMO-04", "issued_on": "2026-04-01", "due_on": None,
        "currency": "CHF", "subtotal": 12.5, "total": 12.5,
        "issuer": {"name": "Fictional supplier", "uid": None, "address": {
            "street": None, "house_number": None, "zip": None, "city": None, "country": None}},
        "payment": {"iban": None, "reference": "0004"},
    }


def ledger_flags():
    return {
        "vendor_match_count": 1, "blacklist_match": False, "paid_before_invoice_issue": False,
        "printed_uid_matches_vendor": None, "printed_name_matches_vendor": True,
        "printed_iban_matches_vendor": None,
    }


def page(number=1):
    return {"page": number, "method": "ocr", "text": f"Fictional invoice evidence on page {number}."}


def extraction_request(pages):
    return {"operation": "extract", "model": MODEL_ID, "pages": pages}


def decision_request():
    return {"operation": "decide", "model": MODEL_ID, "extraction": invoice(), "flags": ledger_flags()}


def wire(record):
    return json.dumps(record, separators=(",", ":")).encode("utf-8")


class RecoveryContractTests(unittest.TestCase):
    def test_only_complete_valid_wire_requests_are_accepted(self):
        extract = extraction_request([page(1), page(2)])
        decide = decision_request()
        for request in (extract, decide):
            with self.subTest(operation=request["operation"]):
                operation, _ = structured.read_recovery(wire(request))
                self.assertEqual(operation, request["operation"])
            for changed in ({k: v for k, v in request.items() if k != "model"},
                            {**request, "model": "another-model"}, {**request, "extra": "ignored"},
                            {**request, "operation": "something_else"}):
                with self.subTest(changed=changed), self.assertRaises(ValueError):
                    structured.read_recovery(wire(changed))

    def test_rejects_malformed_and_duplicate_json_at_both_levels(self):
        raw = wire(extraction_request([page()]))
        malformed = (b"{", b"[]", b"null", b"\xff",
                     raw.replace(b'"operation":"extract"', b'"operation":"extract","operation":"extract"'),
                     raw.replace(b'"page":1', b'"page":1,"page":1'))
        for body in malformed:
            with self.subTest(body=body), self.assertRaises(ValueError):
                structured.read_recovery(body)

    def test_rejects_misaligned_pages_and_invalid_ocr_evidence(self):
        invalid = ([], [page(2)], [page(), page()], [page(), page(3)],
                   [{**page(), "page": True}], [{**page(), "method": "text"}],
                   [{**page(), "text": 7}], [{"page": 1, "text": "Missing method"}],
                   [{**page(), "extra": "unexpected field"}])
        for pages in invalid:
            with self.subTest(pages=pages), self.assertRaises(ValueError):
                structured.read_recovery(wire(extraction_request(pages)))

    def test_rejects_missing_extra_and_mistyped_ledger_flags(self):
        flags = ledger_flags()
        invalid = (None, {k: v for k, v in flags.items() if k != "blacklist_match"},
                   {**flags, "unrequested": True}, {**flags, "vendor_match_count": True},
                   {**flags, "vendor_match_count": -1}, {**flags, "blacklist_match": None},
                   {**flags, "printed_name_matches_vendor": 1},
                   {**flags, "paid_before_invoice_issue": "false"})
        for item in invalid:
            with self.subTest(flags=item), self.assertRaises(ValueError):
                structured.read_recovery(wire({**decision_request(), "flags": item}))

    def test_rejects_invalid_extraction_structure_and_scalars(self):
        extraction = invoice()
        invalid = (None, {k: v for k, v in extraction.items() if k != "payment"},
                   {**extraction, "unexpected": "field"}, {**extraction, "total": True},
                   {**extraction, "issuer": [extraction["issuer"]]},
                   {**extraction, "due_on": "2026-02-31"})
        for item in invalid:
            with self.subTest(extraction=item), self.assertRaises(ValueError):
                structured.read_recovery(wire({**decision_request(), "extraction": item}))

    def test_recovery_extracts_from_original_pages_with_the_loaded_model(self):
        native = Mock()
        evidence = [page(), page(2)]
        operation, data = structured.read_recovery(wire(extraction_request(evidence)))
        with patch.object(structured, "RecoveringApertus") as build:
            build.return_value.extract.return_value = invoice()
            self.assertEqual(structured.recover(native, operation, data), invoice())
        build.assert_called_once()
        _, same_native = build.call_args.args
        self.assertIs(same_native, native)
        self.assertIs(build.call_args.kwargs["field_selector"], structured.select_field_r7)
        build.return_value.extract.assert_called_once()
        (pages,) = build.return_value.extract.call_args.args
        self.assertEqual([{"page": p.number, "method": p.method, "text": p.text} for p in pages], evidence)

    def test_decision_uses_the_loaded_model_and_original_ledger_evidence(self):
        native = Mock()
        request = decision_request()
        operation, data = structured.read_recovery(wire(request))
        with patch.object(structured, "constrained_decision", return_value="not_pay") as decide:
            self.assertEqual(structured.recover(native, operation, data), "not_pay")
        decide.assert_called_once_with(native, request["extraction"], request["flags"])

    def test_native_bridge_delivers_original_evidence_and_parses_the_completion(self):
        native = Mock()
        native.generate.return_value = ('{"reference":"0004"}', "stop", 20, 6)
        chat = structured._RecoveryChat(native)
        evidence = {"pages": [page()]}
        with patch("adapter.HTTPConnection", side_effect=AssertionError("unexpected HTTP connection")) as http:
            self.assertEqual(chat._chat("Read the reference.", evidence, 96), {"reference": "0004"})
        http.assert_not_called()
        native.generate.assert_called_once()
        messages, limit = native.generate.call_args.args
        self.assertEqual(limit, 96)
        self.assertEqual(messages[0], {"role": "system", "content": "Read the reference."})
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[1]["role"], "user")
        self.assertEqual(json.loads(messages[1]["content"]), evidence)

    def test_native_bridge_rejects_truncation_unknown_finish_and_non_json_content(self):
        native = Mock()
        chat = structured._RecoveryChat(native)
        for content, finish, error in (("{}", "length", structured.ModelError),
                                       ("{}", "unexpected", ServiceError),
                                       ("unstructured reply", "stop", structured.ModelError)):
            with self.subTest(finish=finish), self.assertRaises(error):
                native.generate.return_value = (content, finish, 12, 2)
                chat._chat("Read the reference.", {"pages": [page()]}, 96)
        self.assertEqual(native.generate.call_count, 3)


if __name__ == "__main__":
    unittest.main()
