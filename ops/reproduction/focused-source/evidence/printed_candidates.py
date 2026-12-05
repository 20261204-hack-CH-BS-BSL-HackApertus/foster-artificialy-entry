"""Find source-grounded supplier IDs and payment accounts in privately rendered invoice cells."""
from collections import defaultdict
import re
import unicodedata


UID_FIELD = "issuer.uid"
IBAN_FIELD = "payment.iban"
LENGTH = {"AT": 20, "BE": 16, "CH": 21, "DE": 22, "ES": 24, "FI": 18, "FR": 27,
          "GR": 27, "IE": 22, "IT": 27, "LI": 21, "LU": 20, "MC": 27, "MT": 31,
          "NL": 18, "PT": 25, "SM": 27}
GAP = r"[ \t\u00a0\u202f‐‑‒–—-]*"
UID_GAP = r"[ .\t\u00a0\u202f‐‑‒–—-]*"
SWISS = re.compile(rf"(?<!\w)C{UID_GAP}H{UID_GAP}E{UID_GAP}[0-9](?:{UID_GAP}[0-9]){{8}}"
                   rf"(?!\w|[.‐‑‒–—-][0-9]|[ \t\u00a0\u202f]+[0-9])", re.I | re.ASCII)
FOREIGN = re.compile(r"(?<!\w)(?:ATU[0-9]{8}|DE[0-9]{9}|IT[0-9]{11}|FR[A-Z0-9]{2}[0-9]{9}|"
                     r"GB[0-9]{9}|BE[0-9]{10}|NL[0-9]{9}B[0-9]{2}|FI[0-9]{8}|LU[0-9]{8}|"
                     r"PT[0-9]{9}|ES[A-Z0-9][0-9]{7}[A-Z0-9])(?!\w)", re.I | re.ASCII)
COUNTRY = "|".join(a + GAP + b for a, b in LENGTH)
IBAN_START = re.compile(rf"(?<![A-Z0-9])(?:{COUNTRY}){GAP}[0-9OILS]{GAP}[0-9OILS]", re.I | re.ASCII)
CHUNK = re.compile(rf"({GAP})([a-zA-Z0-9]+)")
MASK = re.compile(r"[*_?#█▓■▪●•]{2,}|\bx{2,}\b|\b(?:redacted|masked|geschwarzt|masque|oscurato)\b")
CUES = {
    "supplier": r"supplier|seller|vendor|issuer|invoice from|issued by|lieferant(?:in)?|rechnungssteller|"
                r"aussteller|leistungserbringer|fournisseur|emetteur|vendeur|fornitore|emittente|venditore",
    "customer": r"buyer|customer|client(?:e)?|recipient|bill(?:ed)? to|ship to|invoice to|kunde|kundin|"
                r"rechnungsempfanger|rechnung an|destinataire|facture a|acheteur|destinatario|acquirente",
    "creditor": r"creditor|payee|pay(?:able)? to|beneficiary|glaubiger|glaeubiger|zahlbar an|zahlung an|"
                r"begunstigt\w*|creancier|beneficiaire|payable a|creditore|beneficiari[oa]|pagabile a",
    "debtor": r"debtor|payer|debtor account|schuldner|zahlungspflichtig\w*|zahlbar durch|"
              r"debiteur|payeur|payable par|debitore|pagabile da",
    "tax_label": r"uid|vat|tva|mwst|iva|ide|idi|u[ .-]?st[ .-]?(?:id|nr)|tax (?:id|number)|"
                 r"corporate id|company id|partita iva|steuer(?:nummer|nr)",
    "iban_label": r"iban",
    "bank": r"bank|bankverbindung|kontonummer|bankkonto|bankdaten|account(?: number| holder)?|"
            r"compte(?: bancaire)?|banque|conto(?: bancario)?|banca",
    "payment": r"payment(?: details)?|remittance|payable|zahlung(?:sdaten|sinformationen)?|"
               r"paiement|reglement|pagamento|versamento",
    "reference": r"reference|invoice no|referenz(?:nummer)?|riferimento",
}
PATTERNS = {name: re.compile(r"\b(?:" + expr + r")\b") for name, expr in CUES.items()}


def _fold(text):
    return "".join(c for c in unicodedata.normalize("NFKD", text.casefold()) if not unicodedata.combining(c))


def _roles(text):
    folded = _fold(text)
    return {name for name, pattern in PATTERNS.items() if pattern.search(folded)}


def _key(text):
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def _checksum(key):
    if not key[2:4].isdigit():
        return None
    remainder = 0
    for ch in key[4:] + key[:4]:
        remainder = ((10 * remainder + int(ch)) if ch.isdigit() else
                     (100 * remainder + ord(ch) - ord("A") + 10)) % 97
    return remainder == 1


def _accounts(text):
    for prefix in IBAN_START.finditer(text):
        end, key = prefix.end(), _key(prefix.group())
        expected = LENGTH[key[:2]]
        ambiguous_tail = False
        while end < len(text):
            token = CHUNK.match(text, end)
            if not token:
                break
            part = token[2]
            if len(key) >= expected and token[1]:
                # A numeric tail could be a printed extension or the next field. A well-formed
                # prefix cannot be promoted as a full account merely because its length matches.
                ambiguous_tail = part.isdigit() and not re.match(r"[.,][0-9]", text[token.end():])
                break
            # Prose and labels after grouping spaces do not extend the printed account.
            if token[1] and (len(part) > 8 or
                             (part.isalpha() and not (len(key) == 4 and len(part) == 4
                                                      and key[:2] in {"IE", "NL", "MT"}))):
                break
            key += part.upper()
            end = token.end()
        if not ambiguous_tail and 12 <= len(key) <= 34 and sum(ch.isdigit() for ch in key) >= 8:
            ordinary = len(key) == expected and key[2:4].isdigit()
            # A malformed printed account may be offered when the label and two reads agree.
            yield prefix.start(), end, ordinary


def _readings(field, text):
    if field == IBAN_FIELD:
        yield from _accounts(text)
    else:
        for pattern in (SWISS, FOREIGN):
            for match in pattern.finditer(text):
                yield match.start(), match.end(), True


def _rect(cell):
    return tuple(cell[name] for name in ("x", "y", "w", "h"))


def _crop(cell):
    raw = cell.get("crop_text")
    box = cell.get("crop_box")
    if (not isinstance(raw, str) or not raw.strip() or not isinstance(box, (list, tuple)) or len(box) != 4
            or not all(type(x) is int for x in box) or min(box[:2]) < 0 or min(box[2:]) <= 0):
        return None
    x, y, w, h = _rect(cell)
    a, b, cw, ch = box
    if not (a <= x and b <= y and a + cw >= x + w and b + ch >= y + h):
        return None
    if cell.get("mask_placeholder") or cell.get("solid_region_right") or cell.get("solid_region_below"):
        return None
    if MASK.search(_fold(cell["text"])) or MASK.search(_fold(raw)):
        return None
    return raw.replace("\n", " ").replace("\r", " "), list(box)


def _aligned(upper, lower):
    x, y, w, h = _rect(upper)
    a, b, cw, ch = _rect(lower)
    unit = max(h, ch)
    return (0 < b - y <= 3 * unit and abs(a - x) <= 4 * unit and
            max(x, a) <= min(x + w, a + cw) + unit)


def _near_left(left, cell):
    x, y, w, h = _rect(left)
    a, b, _, ch = _rect(cell)
    return x < a and abs(y - b) <= max(h, ch) and -h <= a - x - w <= 6 * max(h, ch)


def _context(rows, index, cell):
    """Recover actual label material in the same column, not party headings across the page."""
    x, y, _, h = _rect(cell)
    near = [c for c in rows[index]["segments"] if c is not cell and _near_left(c, cell)
            and len(c["text"]) <= 70 and not any(ch.isdigit() for ch in c["text"]) and _roles(c["text"])]
    prev = []
    for earlier in reversed(rows[max(0, index - 6):index]):
        linked = [c for c in earlier["segments"] if abs(c["x"] - x) <= 5 * max(c["h"], h)
                  and 0 < y - c["y"] <= 12 * max(c["h"], h) and _roles(c["text"])]
        if linked:
            prev.append(min(linked, key=lambda c: abs(c["x"] - x)))
        if len(prev) == 2:
            break
    return near[:1], prev


def _observed_roles(rows, index, cell, direct=None):
    near, prev = _context(rows, index, cell)
    party = {"supplier", "customer", "creditor", "debtor"}
    roles = _roles(cell["text"]) if direct is None else set(direct)
    heads = []
    # Only a nearby printed label can assign this location. A previous completed
    # customer field and broad rectifier annotations cannot own a later footer.
    for other in prev:
        if not _aligned(other, cell) or any(ch.isdigit() for ch in other["text"]):
            continue
        intervening = any(
            other["y"] < segment["y"] < cell["y"] and _aligned(segment, cell)
            for prior in rows[max(0, index - 3):index] for segment in prior["segments"])
        if intervening:
            continue
        kinds = _roles(other["text"])
        roles.update(kinds - party)
        if not roles & party:
            roles.update(kinds & party)
        heads.append(other)
    for other in near:
        kinds = _roles(other["text"])
        roles.update(kinds - party)
        if not roles & party:
            roles.update(kinds & party)
        heads.append(other)
    return roles, [c["text"] for c in heads]


def _clause(text, start, end):
    separators = "|;\n"
    begin = max((text.rfind(ch, 0, start) for ch in separators), default=-1) + 1
    after = [text.index(ch, end) for ch in separators if ch in text[end:]]
    stop = min(after, default=len(text))
    return text[begin:stop], text[begin:start]


def _reference_value(prefix, roles):
    if "reference" not in roles:
        return False
    scope = _fold(prefix)
    ref = list(PATTERNS["reference"].finditer(scope))
    iban = list(PATTERNS["iban_label"].finditer(scope))
    if iban:
        return bool(ref and ref[-1].end() > iban[-1].end())
    return bool(ref or "iban_label" not in roles)


def _proof_key(field, text):
    if field == UID_FIELD:
        return re.sub(r"[\s.\-‐‑‒–—]", "", text).upper()
    return re.sub(r"\s", "", text).upper()


def _crop_reading(field, raw_cells, literal, split):
    crops = [_crop(c) for c in raw_cells]
    if any(crop is None for crop in crops):
        return None
    crop_text = " ".join(data[0] for data in crops)
    key = _proof_key(field, literal)
    if split is None:
        for a, b, _ in _readings(field, crop_text):
            if _proof_key(field, crop_text[a:b]) == key:
                return crop_text[a:b], [c[1] for c in crops]
        return None
    # A joined observation needs an independently read fragment from EACH original physical cell.
    cut = len(crops[0][0])
    for a, b, _ in _readings(field, crop_text):
        if a < cut < b and _proof_key(field, crop_text[a:cut]) == _proof_key(field, literal[:split]) and _proof_key(field, crop_text[cut:b]) == _proof_key(field, literal[split:]):
            return crop_text[a:b], [c[1] for c in crops]
    return None


def _candidates(field, rows, index, cells, mode, bottom, *, seam=None):
    text = " ".join(cell["text"] for cell in cells)
    for a, b, ordinary in _readings(field, text):
        if seam is not None and not a < seam < b:
            continue
        literal = text[a:b]
        if len(literal) > 120:
            continue
        clause, prefix = _clause(text, a, b)
        roles, headings = _observed_roles(rows, index, cells[0], _roles(clause))
        if len(cells) > 1:
            other_index = index if cells[1] in rows[index]["segments"] else index + 1
            other_roles, _ = _observed_roles(rows, other_index, cells[1], _roles(cells[1]["text"]))
            annotated = set(cells[1].get("context_roles", ()))
            if roles & {"supplier", "creditor"} and annotated & {"customer", "debtor"}:
                continue
            roles |= other_roles
        crop = _crop_reading(field, cells, literal, None if seam is None else seam - a)
        if crop is None:
            continue
        crop_literal, boxes = crop
        key = _key(literal)
        # Crop-confirmed buyer/debtor ownership elsewhere can veto the same value.
        excluded = bool(roles & {"customer", "debtor"})
        reference = field == IBAN_FIELD and _reference_value(prefix, roles)
        x, y, w, h = _rect(cells[0])
        if field == UID_FIELD and y >= .82 * bottom:
            roles.add("footer")
        source = " | ".join([*(s[:85] for s in headings), clause[max(0, len(prefix) - 75):len(prefix) + len(literal) + 45]])
        yield {"field": field, "value": literal, "literal": literal, "context": source[:350],
               "page": rows[index]["page"], "line": rows[index]["line"], "roles": sorted(roles),
               "mode": str(mode), "source": "render_ocr", "corroboration": "crop_exact",
               "crop_literal": crop_literal, "crop_box": boxes[0], "crop_boxes": boxes,
               "checksum": _checksum(key) if field == IBAN_FIELD else None, "location": (x, y, w, h),
               "excluded": excluded, "reference": reference, "ordinary": ordinary}


def _likely_continuation(cell):
    return bool(re.match(r"^[ \t]*(?=[A-Z0-9.‐‑‒–— -]*[0-9])[0-9A-Z.‐‑‒–—-]",
                         cell["text"], re.ASCII))


def _same_spot(a, b):
    x, y, w, h = a
    left, top, width, height = b
    unit = max(h, height)
    return (max(y, top) < min(y + h, top + height) and
            max(x, left) < min(x + w, left + width) and abs(x - left) <= max(7 * unit, .35 * min(w, width)))


def _payment_anchor(rows, index, cell, mode):
    evidence = _roles(cell["text"])
    local, _ = _observed_roles(rows, index, cell, evidence)
    if local & {"customer", "debtor", "reference"}:
        return None
    payable = re.search(r"\b(?:payable|remit(?:tance)?|payment details|payment information|"
                        r"zahlungs(?:daten|informationen)|coordonnees de paiement|coordinate di pagamento)\b",
                        _fold(cell["text"]))
    if not evidence & {"creditor", "bank", "iban_label"} and not payable:
        return None
    if cell.get("mask_placeholder") or MASK.search(_fold(cell["text"])):
        return None
    folded = _fold(cell["text"])
    found = [PATTERNS[k].search(folded) for k in evidence & {"creditor", "bank", "iban_label", "payment"}]
    anchor_pos = min((m.start() for m in [*found, payable] if m), default=0)
    row = rows[index]
    return {"page": row["page"], "line": row["line"], "mode": str(mode),
            "text": cell["text"][max(0, anchor_pos - 24):anchor_pos + 100], "box": list(_rect(cell))}


def _basis(field, item, modes, account_keys, anchors):
    roles = set(item["roles"])
    key = _key(item["value"])
    if field == UID_FIELD:
        if "supplier" in roles and ("tax_label" in roles or key.startswith("CHE")):
            return "explicit_supplier", None
        if {"footer", "tax_label"} <= roles and len(modes) == 2:
            return "tax_labelled_footer", None
        return None, None
    if item["reference"]:
        return None, None
    if roles & {"iban_label", "bank"}:
        if item["ordinary"]:
            basis = "creditor_bank_label" if roles & {"creditor", "supplier"} else "local_bank_label"
            return basis, None
        if "iban_label" in roles and len(modes) == 2:
            return "dual_read_literal_iban", None
    if item["ordinary"] and item["checksum"] is True and account_keys == {key} and len(modes) == 2:
        others = [a for a in anchors if a["page"] == item["page"] and
                  not _same_spot(a["box"], item["location"])]
        if others:
            anchor = min(others, key=lambda a: abs(a["box"][1] - item["location"][1]))
            return "unique_dual_read_with_page_payment_anchor", anchor
    return None, None


def printed_candidates(capture, field):
    """Return cropped print options and their documentary basis for native role review."""
    if field not in {UID_FIELD, IBAN_FIELD} or capture.get("version") != 1:
        raise ValueError("Invalid field or rendered-capture version.")
    observations, excluded = defaultdict(list), set()
    anchors, account_keys = [], set()
    for page in capture["pages"]:
        for mode, rows in page["modes"].items():
            if str(mode) not in {"6", "11"}:
                raise ValueError("Unrecognized render reading mode.")
            bottom = max((c["y"] + c["h"] for r in rows for c in r["segments"]), default=0)
            for index, row in enumerate(rows):
                if row["page"] != page["page"]:
                    raise ValueError("A geometry row has a mismatched page.")
                cells = row["segments"]
                for pos, cell in enumerate(cells):
                    if field == IBAN_FIELD:
                        anchor = _payment_anchor(rows, index, cell, mode)
                        if anchor:
                            anchors.append(anchor)
                        for a, b, ordinary in _readings(field, cell["text"]):
                            if ordinary:
                                account_keys.add(_key(cell["text"][a:b]))
                    next_cells = []
                    if pos + 1 < len(cells) and _near_left(cell, cells[pos + 1]):
                        next_cells.append(cells[pos + 1])
                    if index + 1 < len(rows) and rows[index + 1]["line"] == row["line"] + 1:
                        next_cells.extend(c for c in rows[index + 1]["segments"] if _aligned(cell, c))
                    continuations = [c for c in next_cells if _likely_continuation(c)]
                    pieces = [(cell,)] + [(cell, c) for c in continuations]
                    for group in pieces:
                        seam = len(cell["text"]) if len(group) == 2 else None
                        for obs in _candidates(field, rows, index, group, mode, bottom, seam=seam):
                            key = _key(obs["value"])
                            if field == IBAN_FIELD and obs["ordinary"]:
                                account_keys.add(key)
                            if obs["excluded"]:
                                excluded.add(key)
                            elif not obs["reference"] and not (len(group) == 1 and not obs["ordinary"] and continuations):
                                observations[page["page"], key].append(obs)
    result = []
    for (_, key), readings in observations.items():
        if key in excluded:
            continue
        groups = []
        for obs in readings:
            match = next((g for g in groups if _same_spot(g[0]["location"], obs["location"])), None)
            if match is None:
                groups.append([obs])
            else:
                match.append(obs)
        for group in groups:
            modes = sorted({r["mode"] for r in group})
            item = None
            for reading in sorted(group, key=lambda r: (len(r["roles"]), r["mode"] == "6"), reverse=True):
                basis, anchor = _basis(field, reading, modes, account_keys, anchors)
                if basis is None:
                    continue
                item = {k: v for k, v in reading.items()
                        if k not in {"mode", "location", "excluded", "reference", "ordinary"}}
                item.update(modes=modes, basis=basis)
                if anchor is not None:
                    item["page_payment_anchor"] = anchor
                    item["context"] += " | Same-page payment text: " + anchor["text"]
                break
            if item is not None:
                result.append(item)
    return result
