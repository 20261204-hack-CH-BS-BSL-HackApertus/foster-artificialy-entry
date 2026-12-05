"""Invented visible OCR cases for supplier and customer UID attribution."""
import unittest
from unittest.mock import Mock, patch

from adapter import validate_extraction
from pages import Page
from run import predict
from supplier_uid import guard_supplier_uid


ALPINE = "Alpine Test AG"
UID = "CHE-123.456.789"
OTHER = "CHE-923.456.789"


def check(proposed, *texts, issuer=ALPINE):
    pages = [Page(index, text, "ocr") for index, text in enumerate(texts, 1)]
    return guard_supplier_uid(proposed, issuer, pages)


class SupplierUidTests(unittest.TestCase):
    def test_exact_supplier_labels_in_each_language(self):
        for label in ("Supplier VAT no.", "Lieferanten-UID", "IDE du fournisseur",
                      "IDI del fornitore", "UID fournisseur"):
            with self.subTest(label=label):
                value, audit = check("che123456789", f"{label}: {UID} TVA")
                self.assertEqual(value, UID + " TVA")
                self.assertEqual(audit, {"proposal": "che123456789", "reason": "supported", "page": 1, "line": 1})

    def test_retain_only_the_rendered_punctuation_case_and_suffix(self):
        for spelling in (UID, "che 123 456 789 iva", "CHE–123.456.789 TVA", "CHE123456789 MWST"):
            with self.subTest(spelling=spelling):
                self.assertEqual(check(UID + " VAT", f"Supplier UID: {spelling}")[0], spelling)

    def test_bounded_identity_evidence(self):
        for source in (f"Supplier: {ALPINE}\nUID: {UID}", f"Supplier: {ALPINE}\n{UID}",
                       f"Supplier: {ALPINE}\nDetails\n{ALPINE}\nMWST-Nr.: {UID}",
                       f"Supplier: {ALPINE}\n{ALPINE} UID: {UID}",
                       f"Supplier UID:\n{UID}"):
            with self.subTest(source=source):
                self.assertEqual(check(UID, source)[0], UID)

    def test_unlabelled_government_number_in_customer_block_and_absent_proposal(self):
        customer = f"Supplier: {ALPINE}\nBill to: Elm Test SA\n{UID}"
        rejected, audit = check(UID, customer)
        self.assertIsNone(rejected)
        self.assertEqual(audit["reason"], "buyer_evidence")
        self.assertEqual((audit["page"], audit["line"]), (1, 3))
        absent, audit = check(None, customer)
        self.assertIsNone(absent)
        self.assertEqual(audit, {"proposal": None, "reason": "not_proposed", "page": None, "line": None})

    def test_customer_markers_override_predicted_issuer_name(self):
        for buyer in ("Cliente", "Kunden-UID", "Rechnungsempfänger", "Destinataire",
                      "P. IVA cliente", "UID du client", "Elsinore Research AG", "Customer",
                      "Rechnung an", "Sold to"):
            with self.subTest(buyer=buyer):
                val, audit = check(UID, f"{buyer}: {ALPINE}\nUID: {UID}")
                self.assertIsNone(val)
                self.assertEqual(audit["reason"], "buyer_evidence")
        val, audit = check(UID, f"Customer: {ALPINE}", f"{ALPINE} UID: {UID}")
        self.assertIsNone(val)
        self.assertEqual(audit["reason"], "unattributed")

    def test_buyer_identifier_elsewhere_vetoes_supplier_claim(self):
        source = f"Supplier UID: {UID}\n\nBill to: Elm Test SA\nUID: {UID}"
        value, audit = check(UID, source)
        self.assertIsNone(value)
        self.assertEqual((audit["reason"], audit["line"]), ("buyer_evidence", 4))

    def test_conflicting_columns_or_issuers_stay_null(self):
        for source in (f"Supplier: {ALPINE} | Kunde Elm Test SA | UID: {UID}",
                       f"Supplier UID: {UID} | {OTHER}",
                       f"Supplier UID: {UID}\nSupplier UID: {OTHER}"):
            with self.subTest(source=source):
                value, audit = check(UID, source)
                self.assertIsNone(value)
                self.assertEqual(audit["reason"], "ambiguous_supplier")

    def test_unrelated_numbers_and_cross_page_anchors_do_not_establish_supplier(self):
        cases = (
            (f"PO reference: {UID}",),
            (f"Supplier: {ALPINE}\nPurchase reference: {UID}",),
            (f"Supplier: {ALPINE}\n\nUID: {UID}",),
            (f"Supplier: {ALPINE}\nService period\nUID: {UID}",),
            (f"Supplier: {ALPINE}", f"UID: {UID}"),
            (f"UID: {UID}",),
            (f"{ALPINE}\nUID: {UID}",),
        )
        for pages in cases:
            with self.subTest(pages=pages):
                value, audit = check(UID, *pages)
                self.assertIsNone(value)
                self.assertEqual(audit["reason"], "unattributed")

    def test_no_substring_or_character_guessing(self):
        for visible in ("CHE-123.456.7890", "CHE-123.456.789.1", "CHE-123.456.789 2", "CHE-123.456.７８９",
                        "CHE-123.456.78O", "XCHE123456789", "CHE123456789B"):
            with self.subTest(visible=visible):
                value, audit = check(UID, f"Supplier UID: {visible}")
                self.assertIsNone(value)
                self.assertEqual(audit["reason"], "not_visible")
        for invalid in ("CHE-123.456.78O", "123456789", UID + " AG"):
            with self.subTest(invalid=invalid):
                self.assertEqual(check(invalid, f"Supplier UID: {UID}")[1]["reason"], "invalid_format")

    def test_other_country_identifier_needs_exact_print_and_explicit_supplier_uid(self):
        value = "DE123456789"
        self.assertEqual(check(value, f"Supplier VAT: {value}")[0], value)
        self.assertIsNone(check(value, f"{ALPINE}\nVAT: {value}")[0])
        self.assertIsNone(check(value, "Supplier VAT: DE 123 456 789")[0])
        self.assertIsNone(check(value, f"Customer VAT: {value}")[0])
        self.assertEqual(check(value, f"Supplier VAT: {value}\nSupplier VAT: DE987654321")[1]["reason"],
                         "ambiguous_supplier")

    def test_private_proposal_does_not_reach_ledger_or_decision(self):
        model, ledger = Mock(), Mock()
        model.extract.return_value = validate_extraction({"issuer": {"name": ALPINE, "uid": UID}})
        ledger.flags.return_value = {"printed_uid_matches_vendor": None}
        model.decide.return_value = "pay"
        pages = [Page(1, f"Supplier: {ALPINE}\nCustomer UID: {UID}", "ocr")]
        with patch("run.extract_pages", return_value=pages):
            extraction, decision, status, sources, flags, audit = predict(model, ledger, None, None)
        self.assertIsNone(extraction["issuer"]["uid"])
        ledger.flags.assert_called_once_with(extraction)
        model.decide.assert_called_once_with(extraction, flags)
        self.assertNotIn(UID, str(model.decide.call_args))
        self.assertEqual((decision, status, sources), ("pay", "accepted", [{"page": 1, "source": "ocr"}]))
        self.assertEqual(audit, {"proposal": UID, "reason": "buyer_evidence", "page": 1, "line": 2})
