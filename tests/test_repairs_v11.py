"""Unit tests for Wave 11-13 grounding repairs and VAT summary table fraud detection."""

from __future__ import annotations

from top1_pipeline.repairs_v11 import (
    complete_wrapped_rf_reference,
    detect_explicit_vat_summary_fraud_v11,
    extract_explicit_net_subtotal_v11,
    parse_money_float,
    resolve_iban_with_text_fallback,
    split_street_house_v11,
)


def test_split_street_house_v11_preserves_eszett_and_accents() -> None:
    assert split_street_house_v11("Stadtstraße 14", None) == ("Stadtstraße", "14")
    assert split_street_house_v11("Place du Marché", "8") == ("Place du Marché", "8")
    assert split_street_house_v11("Schützenstrasse12", "12") == ("Schützenstrasse", "12")
    assert split_street_house_v11("Avenue Jean Jaurès 5", None) == ("Avenue Jean Jaurès", "5")
    assert split_street_house_v11("Ruede Lausanne 4", None) == ("Rue de Lausanne", "4")
    assert split_street_house_v11("Viaal Lago 9", None) == ("Via al Lago", "9")
    assert split_street_house_v11("HauptstrasseNord", "3") == ("Hauptstrasse Nord", "3")


def test_extract_explicit_net_subtotal_v11_guards_column_header_and_french_inverted() -> None:
    table_text = "COD. DESCRIZIONE PREZZO UN. IMPONIBILE 5.05\nTotale fattura 149'538.78"
    assert extract_explicit_net_subtotal_v11(table_text, current_total=149538.78) is None

    swiss_dash = "%0 464'700.- 0.-\n2.6% 15'750.- 409.50\nTotale escl.IVA Fr.480'450.-\nTotale fattura Fr.480'859.50"
    assert extract_explicit_net_subtotal_v11(swiss_dash, current_total=480859.50) == 480450.0

    french_hors_tva = "Montant hors TVA 11 223,00 €\nTVA 8,1 % de 11 052,00 895,21\nMontant total 12 118,21 €"
    assert extract_explicit_net_subtotal_v11(french_hors_tva, current_total=12118.21) == 11223.0

    inverted = "Fr. 195,137.69\nTotal before VAT\nFr. 210,897.61\nTotal due"
    assert extract_explicit_net_subtotal_v11(inverted, current_total=210897.61) == 195137.69


def test_resolve_iban_with_text_fallback_recovers_dropped_char_and_short_tail_groups() -> None:
    ocr_text = "Account (IBAN): CH9300762011623B52957 UID: CHE-105.805.649"
    dropped_model_iban = "CH930076201162352957"
    assert resolve_iban_with_text_fallback(dropped_model_iban, ocr_text) == "CH9300762011623852957"

    nl_spaced = "Kindly remit EUR 1,250.00 to NL91 ABNA 0417 1643 00 by 02/12/2025."
    assert resolve_iban_with_text_fallback(None, nl_spaced) == "NL91ABNA0417164300"


def test_complete_wrapped_rf_reference_verifies_mod97() -> None:
    # RF18539007547034 is ISO-11649 Mod-97 valid
    wrapped_footer = "Causale: RF18 5390\nWeb www.example.ch 0754 7034\nSede legale"
    assert complete_wrapped_rf_reference("RF185390", wrapped_footer) == "RF18539007547034"


def test_detect_explicit_vat_summary_fraud_v11_handles_two_dot_ocr_and_rate_guard() -> None:
    assert parse_money_float("71.627.50") == 71627.50
    two_dot_fr = (
        "TOTAL HORS TAXES 71.627.50\n"
        "TVAA8,1%SUR65.905.00 5.338,31\n"
        "TVAA2,6%SUR5.880.00 152,88\n"
        "TOTAL 77.276,19"
    )
    anoms_fr = detect_explicit_vat_summary_fraud_v11(two_dot_fr, 71627.50, 77276.19, "FR")
    assert "PLUS_VAT_SUM_MISMATCH" in anoms_fr

    # OCR missing decimal in '810%' must NOT match trailing '10%'
    noisy_rate = "810% 1000.00 81.00 Total 1081.00"
    assert detect_explicit_vat_summary_fraud_v11(noisy_rate, 1000.00, 1081.00, "CH") == []

    two_col = (
        "Recapitulatif TVA Total HT 23'031.30\n"
        "8.10% 22'606.50 1'831.13\n"
        "0.00% 424.80 0.00 Montanttotal EUR 23'031.30"
    )
    anoms_2 = detect_explicit_vat_summary_fraud_v11(two_col, 23031.30, 23031.30, "CH")
    assert "VAT_TABLE_TOTAL_MISMATCH" in anoms_2
