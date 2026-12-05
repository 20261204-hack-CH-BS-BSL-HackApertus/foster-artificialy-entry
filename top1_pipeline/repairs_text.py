"""Deterministic repairs for issuer UID, verbatim name/accents, and 17-country address grounding."""

from __future__ import annotations

import re
import unicodedata

from top1_pipeline.checksums import (
    SWISS_UID_CANDIDATE_RE,
    format_swiss_uid,
    normalize_swiss_uid,
    normalize_whitespace,
    scan_eu_vat_ids,
    strip_accents_preserve_eszett,
)
from top1_pipeline.config import COUNTRY_SYNONYMS, VALID_COUNTRIES
from top1_pipeline.repairs_codes import (
    clean_scalar_str,
    is_buyer_address,
    is_buyer_name,
    is_buyer_uid,
)
from top1_pipeline.schemas import PerceptionBundle

POSTAL_CITY_SPLIT_RE = re.compile(r"^(?:([A-Z]{1,2})[-\s])?(\d{4,5})\s+(.+)$")
COUNTRY_PREFIX_POSTAL_RE = re.compile(r"^([A-Z]{1,2})[-\s](\d{4,5})$")
STREET_TRAILING_NUM_RE = re.compile(r"^([A-Za-zÄÖÜäöüéèêëàâîïôûùçß.\-\s']{3,}?)\s+(\d+[A-Za-z]?(?:[-/]\d+[A-Za-z]?)?)$")
STREET_LEADING_NUM_RE = re.compile(r"^(\d+[A-Za-z]?)\s*,?\s+((?:rue|avenue|av\.?|bd|boulevard|chemin|place|route|impasse|quai|cours)\b.+)$", re.IGNORECASE)


def restore_accents_verbatim(printed: str | None, reference: str | None) -> str | None:
    """Restore missing diacritics ONLY when NFKD-stripped lowercase & NFC length match exactly.

    Preserves 'ß' vs 'ss' and printed typos ('Zürch', 'Auttomatisme Perret SA', 'Chein des Prés')
    verbatim because character counts or base letters differ.
    """
    if not printed or not reference:
        return printed
    p_nfc = unicodedata.normalize("NFC", normalize_whitespace(printed))
    r_nfc = unicodedata.normalize("NFC", normalize_whitespace(reference))
    if p_nfc == r_nfc:
        return p_nfc
    if len(p_nfc) != len(r_nfc):
        return p_nfc
    if strip_accents_preserve_eszett(p_nfc) != strip_accents_preserve_eszett(r_nfc):
        return p_nfc
    # Restore diacritic characters position-by-position while preserving original casing if matching
    out: list[str] = []
    for p_ch, r_ch in zip(p_nfc, r_nfc):
        if p_ch == r_ch:
            out.append(p_ch)
        elif strip_accents_preserve_eszett(p_ch) == strip_accents_preserve_eszett(r_ch):
            out.append(r_ch.upper() if p_ch.isupper() else (r_ch.lower() if p_ch.islower() else r_ch))
        else:
            return p_nfc
    return "".join(out)


def normalize_country_enum(raw_country: object) -> str | None:
    """Filter issuer.address.country strictly to the 17 valid Country enum codes (Bug 4 fix)."""
    s = clean_scalar_str(raw_country)
    if not s:
        return None
    up = s.upper()
    if up in VALID_COUNTRIES:
        return up
    key = strip_accents_preserve_eszett(s).rstrip(".")
    mapped = COUNTRY_SYNONYMS.get(key)
    if mapped and mapped in VALID_COUNTRIES:
        return mapped
    return None


def repair_issuer_uid(
    raw_uid: object,
    bundle: PerceptionBundle,
    full_text: str,
    repaired_codes: list[str],
) -> str | None:
    """R08-R09: Swiss UID Mod-11 / Ø->0 canonicalization + EU VAT ID preservation + buyer firewall."""
    u_str = clean_scalar_str(raw_uid)
    if u_str and is_buyer_uid(u_str):
        u_str = None
        repaired_codes.append("R04_BUYER_UID_STRIPPED")

    if u_str:
        swiss = normalize_swiss_uid(u_str, allow_ocr_zero_repair=True)
        if swiss and not is_buyer_uid(swiss):
            if swiss != u_str:
                repaired_codes.append("R08_SWISS_UID_CANONICAL")
            return swiss
        m_syn = SWISS_UID_CANDIDATE_RE.search(u_str)
        syn_digits = "".join(m_syn.groups()) if m_syn else ""
        if len(syn_digits) == 9 and syn_digits.isdigit() and not is_buyer_uid(syn_digits):
            syn_uid = format_swiss_uid(syn_digits)
            if syn_uid != u_str:
                repaired_codes.append("R08_SWISS_UID_SYNTHETIC_FORMAT")
            return syn_uid
        # Check EU VAT format if non-Swiss
        if not u_str.upper().startswith("CHE"):
            eu_cands = scan_eu_vat_ids(u_str)
            if eu_cands:
                return eu_cands[0]

    # Fallback to perception-verified Swiss UIDs (already excludes buyer UID)
    if bundle.spatial_hints.detected_uids:
        repaired_codes.append("R09_SWISS_UID_FROM_PERCEPTION")
        return bundle.spatial_hints.detected_uids[0]

    eu_all = scan_eu_vat_ids(full_text)
    if len(eu_all) == 1:
        repaired_codes.append("R09_EU_UID_FROM_TEXT")
        return eu_all[0]
    return None


def repair_issuer_name(
    raw_name: object,
    bundle: PerceptionBundle,
    matched_vendor_name: str | None,
    repaired_codes: list[str],
) -> str | None:
    """R10-R12: Buyer name firewall, sandwiched header rejoining, and safe accent restoration."""
    name = clean_scalar_str(raw_name)
    if name and is_buyer_name(name):
        name = None
        repaired_codes.append("R03_BUYER_NAME_STRIPPED")

    qr = bundle.qr_payload
    if name is None and qr and qr.creditor_name and not is_buyer_name(qr.creditor_name):
        name = qr.creditor_name
        repaired_codes.append("R10_NAME_FROM_QR")

    if name and bundle.spatial_hints.sandwiched_headers:
        norm_name = strip_accents_preserve_eszett(name)
        for header in bundle.spatial_hints.sandwiched_headers:
            if is_buyer_name(header):
                continue
            norm_hdr = strip_accents_preserve_eszett(header)
            if norm_name != norm_hdr and norm_name in norm_hdr and len(header.split()) <= len(name.split()) + 3:
                name = header
                repaired_codes.append("R11_SANDWICHED_HEADER_REJOIN")
                break

    # Guard vendor_name is None (76/140 vendors in elsinore.sqlite have name IS NULL!)
    if name and matched_vendor_name:
        restored = restore_accents_verbatim(name, matched_vendor_name)
        if restored != name:
            name = restored
            repaired_codes.append("R12_ACCENT_RESTORED_FROM_VENDOR")
    if name and qr and qr.creditor_name:
        restored_qr = restore_accents_verbatim(name, qr.creditor_name)
        if restored_qr != name:
            name = restored_qr
            repaired_codes.append("R12_ACCENT_RESTORED_FROM_QR")
    return name


def repair_issuer_address(
    raw_addr: dict | None,
    bundle: PerceptionBundle,
    full_text: str,
    issuer_uid: str | None,
    iban: str | None,
    repaired_codes: list[str],
) -> dict[str, str | None]:
    """R13-R16: Address normalization, PLZ/city split, buyer firewall, and 17-code Country filter."""
    addr = raw_addr if isinstance(raw_addr, dict) else {}
    street = clean_scalar_str(addr.get("street"))
    house_number = clean_scalar_str(addr.get("house_number"))
    postal = clean_scalar_str(addr.get("zip") if "zip" in addr else addr.get("postal_code"))
    city = clean_scalar_str(addr.get("city"))
    country = normalize_country_enum(addr.get("country"))
    inferred_cc_from_postal: str | None = None

    if street and house_number is None:
        m_lead = STREET_LEADING_NUM_RE.match(street)
        m_trail = STREET_TRAILING_NUM_RE.match(street)
        if m_lead:
            house_number, street = m_lead.group(1), m_lead.group(2).strip()
            repaired_codes.append("R13_SPLIT_HOUSE_NUMBER_FR")
        elif m_trail:
            street, house_number = m_trail.group(1).strip(), m_trail.group(2)
            repaired_codes.append("R13_SPLIT_HOUSE_NUMBER")

    if postal and city is None:
        m = POSTAL_CITY_SPLIT_RE.match(postal)
        if m:
            if m.group(1):
                inferred_cc_from_postal = normalize_country_enum(m.group(1))
            postal, city = m.group(2), m.group(3).strip()
            repaired_codes.append("R13_SPLIT_POSTAL_INTO_CITY")

    if city and postal is None:
        m = POSTAL_CITY_SPLIT_RE.match(city)
        if m:
            if m.group(1):
                inferred_cc_from_postal = normalize_country_enum(m.group(1))
            postal, city = m.group(2), m.group(3).strip()
            repaired_codes.append("R13_SPLIT_CITY_INTO_POSTAL")

    if postal:
        m_pre = COUNTRY_PREFIX_POSTAL_RE.match(postal.upper())
        if m_pre:
            inferred_cc_from_postal = normalize_country_enum(m_pre.group(1))
            postal = m_pre.group(2)
            repaired_codes.append("R14_STRIP_POSTAL_COUNTRY_PREFIX")

    if is_buyer_address(street, postal, city, full_text):
        street, house_number, postal, city, country = None, None, None, None, None
        repaired_codes.append("R05_BUYER_ADDRESS_STRIPPED")

    qr = bundle.qr_payload
    if qr and not is_buyer_name(qr.creditor_name):
        if street is None and qr.creditor_street:
            street = qr.creditor_street
            repaired_codes.append("R15_STREET_FROM_QR")
        if house_number is None and qr.creditor_building_or_line2:
            house_number = qr.creditor_building_or_line2
            repaired_codes.append("R15_HOUSE_NO_FROM_QR")
        if postal is None and qr.creditor_postal_code:
            postal = qr.creditor_postal_code
            repaired_codes.append("R15_POSTAL_FROM_QR")
        if city is None and qr.creditor_city:
            city = qr.creditor_city
            repaired_codes.append("R15_CITY_FROM_QR")
        elif city and qr.creditor_city:
            city = restore_accents_verbatim(city, qr.creditor_city)
        if country is None and qr.creditor_country:
            country = normalize_country_enum(qr.creditor_country)

    if city is None and street is None and postal is None and bundle.spatial_hints.dated_at_place:
        city = bundle.spatial_hints.dated_at_place[0][0]
        repaired_codes.append("R15_CITY_FROM_DATED_AT_PLACE")

    if country is None and inferred_cc_from_postal:
        country = inferred_cc_from_postal
    if country is None and (street or postal or city):
        if issuer_uid and issuer_uid.startswith("CHE-"):
            country = "CH"
            repaired_codes.append("R16_COUNTRY_FROM_SWISS_UID")
        elif iban and iban[:2] in VALID_COUNTRIES and postal and len(postal) == 4 and iban[:2] in ("CH", "LI"):
            country = iban[:2]
            repaired_codes.append("R16_COUNTRY_FROM_IBAN_PLZ")

    if addr.get("country") and country is None:
        repaired_codes.append("R16_INVALID_COUNTRY_DROPPED")

    return {
        "street": street,
        "house_number": house_number,
        "zip": postal,
        "city": city,
        "country": country,
    }
