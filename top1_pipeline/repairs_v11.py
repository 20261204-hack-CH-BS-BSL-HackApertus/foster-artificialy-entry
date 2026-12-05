"""Wave 11-13 deterministic grounding repairs, 350-DPI reconciliation, and VAT summary verification."""

from __future__ import annotations

import re

from top1_pipeline.checksums import clean_iban, iban_mod97_valid, rf_mod97_valid

MONEY_PAT = r"(?:\d{1,3}(?:['’., \u00a0\u202f]\d{3})+(?:[.,]\d{2}|\.-|,-)|\d+(?:[.,]\d{2}|\.-|,-))"
MONEY_TOKEN_RE = re.compile(MONEY_PAT)

EXPLICIT_NET_SUBTOTAL_V11_RE = re.compile(
    rf"(?:\btotale\s*escl\.?\s*iva|\btotale\s*imponibile|\bdettaglio\s*iva\s+imponibile"
    rf"|\brie?pilogo\s*iva\s+imponibile|^\s*imponibile|\btotale\s*netto|\bsumme\s*netto"
    rf"|\btotal\s*before\s*vat|\btotal\s*excl\.?\s*vat|\bsubtotal(?:\s*excl\.?\s*vat)?"
    rf"|\bzwischentotal|\bzwischensumme|\bnettobetrag|\btotal\s*ht(?:va)?|\bmontant\s*ht(?:va)?"
    rf"|\b(?:montant|total)\s*hors\s*(?:tva|taxes)|\bsous-?total|\bsubtotaal"
    rf"|\btotaal\s*excl\.?\s*btw|\bbase\s*imponible)"
    rf"[ \t]*[:.]?[ \t]*(?:chf|eur|fr\.?|sfr\.?|€)?[ \t]*({MONEY_PAT})",
    re.IGNORECASE | re.MULTILINE,
)

INVERTED_NET_SUBTOTAL_RE = re.compile(
    rf"(?:^|\n)[ \t]*(?:chf|eur|fr\.?|sfr\.?|€)?[ \t]*({MONEY_PAT})[ \t]*(?:chf|eur|fr\.?|sfr\.?|€)?[ \t]*"
    rf"\n[ \t]*(?:total\s*before\s*vat|total\s*excl\.?\s*vat|totale\s*escl\.?\s*iva"
    rf"|totale\s*netto|summe\s*netto|(?:montant|total)\s*hors\s*(?:tva|taxes))[ \t]*(?:\n|$)",
    re.IGNORECASE,
)

IBAN_LENGTH_BY_COUNTRY: dict[str, int] = {
    "AT": 20, "BE": 16, "CH": 21, "DE": 22, "DK": 18, "ES": 24,
    "FI": 18, "FR": 27, "GR": 27, "IE": 22, "IT": 27, "LI": 21,
    "LU": 20, "NL": 18, "PL": 28, "PT": 25, "SE": 24,
}
OCR_LETTER_TO_DIGITS: dict[str, tuple[str, ...]] = {
    "O": ("0",), "Q": ("0",), "D": ("0",), "I": ("1",), "L": ("1",),
    "Z": ("2",), "S": ("5",), "G": ("6",), "B": ("8",),
}


def parse_money_float(raw: str) -> float | None:
    s = raw.strip()
    if s.endswith(".-") or s.endswith(",-"):
        s = s[:-2] + ".00"
    s = s.replace("'", "").replace("’", "").replace("\u00a0", "").replace("\u202f", "").replace(" ", "")
    if not s:
        return None
    if "," in s and "." in s:
        s = s.replace(".", "").replace(",", ".") if s.rfind(",") > s.rfind(".") else s.replace(",", "")
    elif "," in s:
        parts = s.split(",")
        s = "".join(parts[:-1]) + "." + parts[-1] if len(parts[-1]) == 2 else s.replace(",", "")
    elif s.count(".") >= 2:
        parts = s.split(".")
        if len(parts[-1]) == 2 and all(len(p) == 3 for p in parts[1:-1]):
            s = "".join(parts[:-1]) + "." + parts[-1]
    try:
        return float(s)
    except ValueError:
        return None


def amount_appears_in_text(val: float | None, full_text: str) -> bool:
    if val is None:
        return False
    for m in MONEY_TOKEN_RE.finditer(full_text):
        pv = parse_money_float(m.group(0))
        if pv is not None and abs(pv - float(val)) <= 0.02:
            return True
    if abs(float(val) - round(float(val))) < 1e-6:
        iv = str(int(round(float(val))))
        squashed = re.sub(r"(?<=\d)['’., \u00a0\u202f](?=\d{3}\b)", "", full_text)
        if re.search(rf"\b{re.escape(iv)}\b", squashed):
            return True
    return False


def split_street_house_v11(street: str | None, house: str | None) -> tuple[str | None, str | None]:
    """Split glued house number and de-glue camelCase words without corrupting ß or accented letters."""
    st = str(street).strip() if street else None
    hn = str(house).strip() if house else None
    if st:
        if not hn:
            m = re.match(r"^(.+?)[,\s.]*(\d+[a-zA-Z]?(?:[-/]\d+[a-zA-Z]?)?)$", st)
            if m and any(c.isalpha() for c in m.group(1)):
                st = m.group(1).strip().rstrip(",.")
                hn = m.group(2).strip()
        elif st.endswith(hn) and len(st) > len(hn) and st[: -len(hn)][-1:].isalpha():
            st = st[: -len(hn)].strip().rstrip(",.")
        st = re.sub(r"([a-zäöüßéèêëàâîïôûùç])([A-ZÄÖÜÉÈÊÀÂÎÏÔÛÙÇ])", r"\1 \2", st)
        st = re.sub(r"\bRuede\s+", "Rue de ", st)
        st = re.sub(r"\bViaal\s+", "Via al ", st)
        st = re.sub(r"\bViadei\s*", "Via dei ", st)
        st = re.sub(r"\bViadelle\s*", "Via delle ", st)
        st = re.sub(r"\s+", " ", st).strip()
    return st or None, hn or None


def extract_explicit_net_subtotal_v11(full_text: str, current_total: float | None = None) -> float | None:
    """Recover explicit net subtotal (inline or inverted-line) when anchored and consistent with total."""
    for pat in (EXPLICIT_NET_SUBTOTAL_V11_RE, INVERTED_NET_SUBTOTAL_RE):
        vals: list[float] = []
        for m in pat.finditer(full_text):
            v = parse_money_float(m.group(1))
            if v is not None and v > 0 and amount_appears_in_text(v, full_text):
                if current_total is None or (current_total * 0.50 <= v <= current_total + 0.05):
                    vals.append(v)
        if vals:
            return vals[-1]
    return None


def complete_wrapped_rf_reference(ref: str | None, *texts: str) -> str | None:
    """Complete multi-line wrapped ISO-11649 RF creditor references verified by Mod-97."""
    if not ref:
        return None
    sref = re.sub(r"\s+", "", str(ref).strip())
    if not sref or not sref.upper().startswith("RF") or rf_mod97_valid(sref):
        return sref or None
    body = re.escape(sref[:4]) + "".join(rf"\s*{re.escape(ch)}" for ch in sref[4:])
    pat = re.compile(body, re.IGNORECASE)
    for txt in texts:
        if not txt:
            continue
        for m in pat.finditer(txt):
            tail = txt[m.end() : m.end() + 240]
            cands = [re.sub(r"\s+", "", mn.group(1)) for mn in re.finditer(r"\b(\d{4}(?:[ \t]*\d{4}){0,2})\b", tail)]
            for extra in cands[:4] + ([cands[0] + cands[1]] if len(cands) >= 2 else []):
                comb = (sref + extra).upper()
                if len(comb) <= 25 and rf_mod97_valid(comb):
                    return comb
    return sref


def repair_single_iban_letter_ocr(raw_iban: str | None) -> str | None:
    """Repair at most one OCR letter-for-digit substitution inside numeric IBAN positions via Mod-97."""
    cleaned = clean_iban(raw_iban)
    if not cleaned or len(cleaned) < 15:
        return None
    cc = cleaned[:2]
    exp_len = IBAN_LENGTH_BY_COUNTRY.get(cc)
    if exp_len and len(cleaned) != exp_len:
        return None
    if iban_mod97_valid(cleaned):
        return cleaned
    alpha_positions: set[int] = {0, 1}
    if cc in ("IT", "SM"):
        alpha_positions.add(4)
    if cc == "FR":
        alpha_positions.update(range(14, 25))
    if cc in ("IE", "NL"):
        alpha_positions.update(range(4, 8))
    cands: set[str] = set()
    for idx in range(2, len(cleaned)):
        ch = cleaned[idx]
        if ch.isalpha() and idx not in alpha_positions and ch in OCR_LETTER_TO_DIGITS:
            for d in OCR_LETTER_TO_DIGITS[ch]:
                cand = cleaned[:idx] + d + cleaned[idx + 1 :]
                if iban_mod97_valid(cand):
                    cands.add(cand)
    return next(iter(cands)) if len(cands) == 1 else None


def scan_iban_in_text_v11(full_text: str) -> str | None:
    pat = r"\b((?:CH|LI|DE|AT|FR|MC|BE|LU|NL|IT|SM|IE|ES|PT|FI|DK|PL|SE|GR)[0-9A-ZØ]{2}(?:[ \t\-]?[0-9A-ZØ]{1,5}){3,8})\b"
    for m in re.finditer(pat, full_text.upper()):
        raw = re.sub(r"[\s\-]+", "", m.group(1))
        cc_len = IBAN_LENGTH_BY_COUNTRY.get(raw[:2])
        if cc_len and len(raw) >= cc_len:
            fixed = repair_single_iban_letter_ocr(raw[:cc_len])
            if fixed:
                return fixed
    return None


def resolve_iban_with_text_fallback(raw_iban: str | None, full_text: str) -> str | None:
    """Resolve model IBAN, falling back to Mod-97 OCR scan when a character was dropped."""
    if raw_iban:
        fixed = repair_single_iban_letter_ocr(raw_iban)
        if fixed:
            return fixed
        cleaned = clean_iban(raw_iban) or None
        if cleaned and iban_mod97_valid(cleaned):
            return cleaned
        scanned = scan_iban_in_text_v11(full_text)
        return scanned or cleaned
    return scan_iban_in_text_v11(full_text)


def detect_explicit_vat_summary_fraud_v11(
    full_text: str, sub: float | None, tot: float | None, country: str | None
) -> list[str]:
    """Audit multi-row Plus-VAT lines, two-column VAT summary tables, and statutory CH cap."""
    anoms: list[str] = []
    if sub is not None and tot is not None:
        if tot < sub - 0.05:
            anoms.append("TOT_LT_SUB")
        if country == "CH" and sub > 0 and ((tot - sub) / sub * 100.0) > 8.25:
            anoms.append("CH_OVER_MAX_VAT_8_1")
    if sub is None or tot is None or sub <= 0:
        return anoms

    explicit_plus_rows: list[tuple[float, float, float]] = []
    generic_rate_rows: list[tuple[float, float, float]] = []
    single_summary_vats: list[float] = []

    exp_pat = re.compile(
        rf"(?:plus\s*vat|vat(?:\s*at)?|iva\s*(?:al\s*)?|zuzüglich\s*(?:mwst|ust\.?)"
        rf"|zzgl\.?\s*(?:mwst|ust\.?)|ust\.?|mwst\.?|tva\s*(?:[àa]\s*)?|btw)[^\d\n]*"
        rf"(?<!\d)(\d{{1,2}}(?:[.,]\d{{1,2}})?)\s*%\s*(?:[o0]n|su|di|auf|sur|de|over)\s*"
        rf"({MONEY_PAT})\s+({MONEY_PAT})",
        re.IGNORECASE,
    )
    gen_pat = re.compile(
        rf"(?<!\d[.,]\d{{2}}\s)(?<!\d)(\d{{1,2}}(?:[.,]\d{{1,2}})?)\s*%\s*({MONEY_PAT})\s+({MONEY_PAT})"
        rf"(?:\s*$|(?=\s+(?:total|montant|summe|totale|endbetrag|gesamtbetrag|rechnungsbetrag)))",
        re.IGNORECASE,
    )
    sum_pat = re.compile(
        rf"^\s*(?:mwst(?:-?betrag)?|imposta|montant\s*(?:de\s*la\s*)?tva|vat(?:\s*amount)?"
        rf"|tax|steuerbetrag|totale\s*iva|totaal\s*btw)\s*(?:chf|eur|fr\.?|sfr\.?|€)?\s*({MONEY_PAT})\s*$",
        re.IGNORECASE,
    )

    for ln in full_text.splitlines():
        m_exp = exp_pat.search(ln)
        if m_exp:
            r_v = float(m_exp.group(1).replace(",", "."))
            b_v, v_v = parse_money_float(m_exp.group(2)), parse_money_float(m_exp.group(3))
            if b_v is not None and v_v is not None and 0 <= r_v <= 30.0:
                if (r_v, b_v, v_v) not in explicit_plus_rows:
                    explicit_plus_rows.append((r_v, b_v, v_v))
                continue
        m_gen = gen_pat.search(ln.strip())
        if m_gen:
            r_v = float(m_gen.group(1).replace(",", "."))
            b_v, v_v = parse_money_float(m_gen.group(2)), parse_money_float(m_gen.group(3))
            if b_v is not None and v_v is not None and 0 <= r_v <= 30.0 and b_v > 0:
                if (r_v, b_v, v_v) not in generic_rate_rows:
                    generic_rate_rows.append((r_v, b_v, v_v))
                continue
        m2 = sum_pat.search(ln.strip())
        if m2:
            vat_v = parse_money_float(m2.group(1))
            if vat_v is not None and abs(vat_v - sub) > 0.15 and abs(vat_v - tot) > 0.15:
                single_summary_vats.append(vat_v)

    if explicit_plus_rows:
        tot_plus_vat = sum(x[2] for x in explicit_plus_rows)
        tot_plus_base = sum(x[1] for x in explicit_plus_rows)
        for r_v, b_v, v_v in explicit_plus_rows:
            if abs((b_v * r_v / 100.0) - v_v) > 0.20:
                anoms.append("PLUS_VAT_RATE_CALC_MISMATCH")
        if abs((sub + tot_plus_vat) - tot) > 0.25:
            anoms.append("PLUS_VAT_SUM_MISMATCH")
        elif tot_plus_base > sub + 0.30:
            anoms.append("VAT_BASE_EXCEEDS_SUBTOTAL")

    if generic_rate_rows:
        tot_gen_base = sum(x[1] for x in generic_rate_rows)
        tot_gen_vat = sum(x[2] for x in generic_rate_rows)
        if abs(tot_gen_base - sub) <= 1.0:
            for r_v, b_v, v_v in generic_rate_rows:
                if abs((b_v * r_v / 100.0) - v_v) > 0.35:
                    anoms.append("VAT_TABLE_RATE_CALC_MISMATCH")
            if abs((sub + tot_gen_vat) - tot) > 0.35:
                anoms.append("VAT_TABLE_TOTAL_MISMATCH")

    if not anoms and single_summary_vats:
        v_sum = single_summary_vats[-1]
        if v_sum > 0.05 and abs((sub + v_sum) - tot) > 0.30:
            anoms.append("PRINTED_SUMMARY_VAT_MISMATCH")

    return anoms
