"""In-memory visible invoice geometry. Returned text and coordinates are private diagnostics."""

from pathlib import Path
from statistics import median
import re
import tempfile
import time
import unicodedata

from pages import OCR_LANGUAGES, _run


ROLE_PATTERNS = {
    "supplier": r"\b(?:supplier|seller|vendor|issuer|billed by|invoice from|issued by|from(?=\s*:)|absender|lieferant(?:in)?|leistungserbringer|verkaeufer|verkaufer|rechnungssteller|aussteller|fournisseur|emetteur|vendeur|facture par|fornitore|emittente|venditore|emessa da)\b",
    "customer": r"\b(?:customer|client(?:e)?|buyer|recipient|bill(?:ed)? to|ship to|invoice to|kunde|kundin|empfaenger|empfanger|rechnungsempfanger|rechnungsadresse|rechnung an|kaufer|acquereur|acheteur|destinataire|facture a|destinatario|acquirente|fatturare a)\b",
    "payment": r"\b(?:payment|remittance|payable|pay to|beneficiary|zahlung(?:sdaten|sinformationen)?|zahlbar|begunstigte[rn]?|paiement|payable a|beneficiaire|reglement|pagamento|beneficiari[oa]|versamento)\b",
    "bank": r"\b(?:bank(?:ing|verbindung|daten|konto)?|banking details|account(?: number| holder)?|kontonummer|kontoinhaber|conto(?: bancario)?|banca|banque|compte(?: bancaire)?|swift|bic)\b",
    "uid": r"\b(?:uid|u[.]?st[.]?[- ]?id|vat|mwst|ust|tva|iva|ide|steuer(?:nummer|nr)|tax (?:id|number)|partita iva|che(?=\s*[-–.]?\s*\d{3}))\b",
    "iban": r"\biban\b",
    "amount": r"\b(?:amount|total[e]?|subtotal[e]?|balance|betrag|summe|gesamt(?:betrag)?|netto|brutto|montant|solde|importo|saldo)\b",
    "currency": r"\b(?:currency|wahrung|waehrung|devise|monnaie|valuta|divisa)\b",
    "reference": r"\b(?:reference|referenz(?:nummer)?|riferimento|qr[- ]?referenz)\b",
}
ROLES = {k: re.compile(v) for k, v in ROLE_PATTERNS.items()}
FIELD = {"uid", "bank", "iban"}
PARTIES = {"supplier", "customer", "payment", "bank"}
MASK = re.compile(r"[*_#?█▓■▪●•]{2,}|\bx{2,}\b|\b(?:redacted|masked|geschwarzt|masque|oscurato)\b")
HEADER = re.compile(rb"P5\s+(\d{1,4})\s+(\d{1,4})\s+255(?:\r\n|\n)")
BLACK = bytes(int(value < 48) for value in range(256))


def _fold(s):
    return "".join(c for c in unicodedata.normalize("NFKD", s.casefold()) if not unicodedata.combining(c))


def _roles(s):
    f = _fold(s)
    return {kind for kind, rx in ROLES.items() if rx.search(f)}


def _rectangle(words):
    x, y = min(w["x"] for w in words), min(w["y"] for w in words)
    return x, y, max(w["x"] + w["w"] for w in words)-x, max(w["y"] + w["h"] for w in words)-y


def _physical_lines(tsv):
    words = []
    for raw in tsv.decode("utf-8", errors="replace").splitlines()[1:]:
        fields = raw.split("\t", 11)
        if len(fields) != 12 or fields[0] != "5" or not fields[11].strip():
            continue
        x, y, w, h = map(int, fields[6:10])
        if min(x, y) < 0 or min(w, h) <= 0:
            continue
        words.append(dict(text=fields[11].strip(), x=x, y=y, w=w, h=h, confidence=float(fields[10])))
    groups = []
    for word in sorted(words, key=lambda a:(a["y"] + a["h"]/2, a["x"])):
        center = word["y"] + word["h"]/2
        candidate = None
        dist = float("inf")
        for g in reversed(groups[-5:]):
            delta = abs(center-g["center"])
            if delta <= max(3, 0.53*max(g["height"], word["h"])) and delta < dist:
                candidate, dist = g, delta
        if candidate is None:
            groups.append({"center": center, "height": word["h"], "words": [word]})
            continue
        candidate["words"].append(word)
        candidate["center"] = median(v["y"] + v["h"]/2 for v in candidate["words"])
        candidate["height"] = median(v["h"] for v in candidate["words"])
    return [sorted(g["words"], key=lambda w:w["x"]) for g in sorted(groups, key=lambda g:g["center"])]


def _segments(words, width):
    h = median(w["h"] for w in words)
    result, current = [], []
    for w in words:
        gap = w["x"] - current[-1]["x"] - current[-1]["w"] if current else 0
        if current and (gap > max(4*h, .045*width) or current[-1]["text"] in {"|", "¦"}):
            result.append(current)
            current = []
        current.append(w)
    if current:
        result.append(current)
    output = []
    for idx, segment in enumerate(result):
        for w in segment:
            w["segment"] = idx
        text = " ".join(w["text"] for w in segment)
        x, y, w, h = _rectangle(segment)
        output.append(dict(text=text, words=segment, x=x, y=y, w=w, h=h, roles=sorted(_roles(text)),
                           context_roles=[], context_evidence=[], same_row_roles=[], adjacent_roles=[],
                           mask_placeholder=False, solid_region_right=False, solid_region_below=False))
    return output


def _solid(pixels, width, height, rect, h):
    x0, y0, x1, y1 = rect
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(width, x1), min(height, y1)
    span, depth = max(40, 3*h), max(7, h//2)
    for x in range(x0, x1-span+1, max(1, span//5)):
        streak = 0
        for y in range(y0, y1):
            start = y*width+x
            streak = streak+1 if pixels[start:start+span].count(1) >= .95*span else 0
            if streak >= depth:
                return True
    return False


def _column(segment, other, width):
    """Left-alignment proximity, capped where a competing column begins."""
    x, p = segment["x"], other["x"]
    h = max(segment["h"], other["h"])
    return abs(x-p) <= max(6*h, width*.10)


def _annotate(rows, width, height, pixels):
    for i, row in enumerate(rows):
        for s in row["segments"]:
            same = [p for p in row["segments"] if p is not s]
            s["same_row_roles"] = sorted({r for p in same for r in p["roles"]})
            near = [p for p in same if max(s["x"],p["x"]) - min(s["x"]+s["w"],p["x"]+p["w"]) <= 12*s["h"]]
            s["adjacent_roles"] = sorted({r for p in near for r in p["roles"]})
            for j in range(i-1, max(-1, i-8), -1):
                prev = rows[j]["segments"]
                eligible = [p for p in prev if set(p["roles"]) & PARTIES and _column(s, p, width)
                            and s["y"] - p["y"] - p["h"] <= 15*max(p["h"], s["h"])]
                if eligible:
                    closest = min(abs(s["x"]-p["x"]) for p in eligible)
                    roles = {r for p in eligible if abs(s["x"]-p["x"]) <= closest+s["h"] for r in p["roles"] if r in PARTIES}
                    s["context_roles"] = sorted(roles)
                    s["context_evidence"] = [{"role": r, "line_distance": i-j, "relation": "preceding_column"} for r in sorted(roles)]
                    break
            if not set(s["roles"]) & FIELD:
                continue
            below = rows[i+1]["segments"] if i+1 < len(rows) else []
            near_labels = [p for p in below if _column(s, p, width) and p["y"]-s["y"] <= 4*max(1,s["h"])]
            s["mask_placeholder"] = any(MASK.search(_fold(p["text"])) for p in [s,*near,*near_labels])
            anchors = [w for w in s["words"] if _roles(w["text"]) & FIELD]
            for a in anchors:
                x,y,w,h = (a[k] for k in ("x","y","w","h"))
                s["solid_region_right"] |= _solid(pixels,width,height,(x+w,y-h//2,x+w+max(230,15*h),y+2*h),h)
                s["solid_region_below"] |= _solid(pixels,width,height,(x-h,y+h,x+max(220,w+12*h),y+4*h),h)


def layout_rows(pdf, scratch, pages):
    """Return private page/physical-line/segment and word evidence to in-process analyzers."""
    n = pages if type(pages) is int else len(pages)
    if not 1 <= n <= 30:
        raise ValueError("Unsupported layout page count")
    out = []
    deadline = time.monotonic() + 180
    with tempfile.TemporaryDirectory(prefix="layout-", dir=scratch) as tmp:
        folder = Path(tmp)
        for page in range(1, n+1):
            prefix = folder / "page"
            _run(["pdftoppm","-f",str(page),"-l",str(page),"-singlefile","-gray","-cropbox",
                  "-scale-to","2400",str(Path(pdf).resolve()),str(prefix)],folder,deadline)
            raster = prefix.with_suffix(".pgm")
            tsv = _run(["tesseract",str(raster),"stdout","-l","+".join(OCR_LANGUAGES),"--psm","6","tsv"],
                       folder,deadline,limit=2*1024*1024)
            image = raster.read_bytes()
            raster.unlink()
            header = HEADER.match(image)
            if not header:
                raise ValueError("Unexpected layout raster")
            width,height = map(int,header.groups())
            if max(width,height)>2400 or len(image)-header.end()!=width*height:
                raise ValueError("Unexpected layout dimensions")
            pixels = image[header.end():].translate(BLACK)
            rows = []
            for i, words in enumerate(_physical_lines(tsv),1):
                segments = _segments(words,width)
                rows.append(dict(page=page,line=i,text=" ".join(w["text"] for w in words),words=words,
                                 segments=segments,roles=sorted({r for s in segments for r in s["roles"]})))
            _annotate(rows,width,height,pixels)
            out.extend(rows)
    return out
