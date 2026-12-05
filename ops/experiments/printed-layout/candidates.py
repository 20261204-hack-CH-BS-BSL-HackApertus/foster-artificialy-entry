"""Rank literal invoice candidates and keep page evidence for independent selection."""
from collections import defaultdict
from datetime import date
from decimal import Decimal, InvalidOperation
import re
import unicodedata


def rx(s):
    return re.compile(s, re.IGNORECASE)


BUYER = rx(r"\b(?:bill(?:ed)?\s+to|ship\s+to|invoice\s+to|buyer|customer|recipient|client(?:e)?|destinataire|acheteur|kunde(?:n)?|rechnungsempfänger|leistungsempfänger|empfänger|cessionario|committente|destinatario)\b")
SUPPLIER = rx(r"\b(?:supplier|issuer|seller|vendor|billed\s+by|issued\s+by|invoiced\s+by|fournisseur|émetteur|emettrice|émettrice|vendeur|prestataire|lieferant|rechnungssteller|absender|aussteller|leistungserbringer|fornitore|emittente|cedente|prestatore|mittente)\b")
LEGAL = rx(r"\b(?:SA|S\.?A\.?S\.?|S[.àa]?r[.l]?l?\.?|Sàrl|SARL|GmbH|AG|KG|Sagl|SpA|S\.?r\.?l\.?|Ltd\.?|LLC|BV|SNC|SAS|OG|GmbH\s*&\s*Co\.?)\b")
DOCNUM = rx(r"\b(?:invoice\s*(?:number|no\.?|nr\.?|n[°o]|\#)|rechnungs(?:nummer|[- ]?nr\.?)|num[eé]ro\s+(?:de\s+)?facture|n[°ºo]\.?\s*(?:de\s+)?facture|facture\s*(?:n[°ºo]\.?|num[eé]ro)|(?:numero|n[.°º])\s*(?:della\s+)?fattura|fattura\s*(?:n[.°º]|numero)|fattura|facture|rechnung|invoice)\b")
REF = rx(r"\b(?:payment\s+reference|reference(?:\s+number)?|r[eé]f[eé]rence(?:\s+(?:de\s+)?paiement)?|riferimento(?:\s+(?:di\s+)?pagamento)?|(?:zahlungs)?referenz(?:nummer)?|verwendungszweck|communication(?:\s+structur[eé]e)?|causale)\b")
IBAN = rx(r"\b[A-Z]{2}\s*\d{2}(?:[ \t-]?[A-Z0-9]){10,32}\b")
UID = rx(r"\b(?:CHE[- .]?\d{3}[. -]?\d{3}[. -]?\d{3}(?:\s+(?:MWST|TVA|IVA|VAT))?|(?:DE|ATU|FR|IT|BE|NL|LU)\s?\d[A-Z0-9. -]{5,14}\d)\b")
ISSUE = rx(r"\b(?:invoice\s+date|date\s+(?:(?:de|d.)\s*)?(?:facture|[eé]mission|facturation)|issued(?:\s+on)?|issue\s+date|rechnungsdatum|ausstellungsdatum|data\s+(?:di\s+)?(?:fattura|emissione)|fattura\s+del|belegdatum)\b")
DUE = rx(r"\b(?:due(?:\s+date|\s+on)?|payable\s+by|[eé]ch[eé]ance|payable\s+avant|[aà]\s+payer\s+(?:avant|le)|f[aä]llig(?:keitsdatum|\s+am)?|zahlbar\s+bis|scadenza|pagare\s+entro|termine\s+di\s+pagamento)\b")
ISO_DATE = rx(r"(?<!\d)(\d{4})[-./](\d{1,2})[-./](\d{1,2})(?!\d)")
DMY = rx(r"(?<![\d./-])(\d{1,2})[./-](\d{1,2})[./-](\d{4}|\d{2})(?![\d./-])")
MONTHS = [
    "jan january januar janvier gennaio gen", "feb february februar février fevrier febbraio févr fevr",
    "mar march märz maerz mars marzo", "apr april avril aprile avr", "may mai maggio mag",
    "jun june juni juin giugno giu", "jul july juli juillet luglio lug juil", "aug august août aout agosto ago",
    "sep sept september septembre settembre set", "oct october oktober octobre ottobre okt ott",
    "nov november novembre", "dec december dezember décembre decembre dicembre dez dic",
]
MONTH = {word: i for i, names in enumerate(MONTHS, 1) for word in names.split()}
alternatives = "|".join(sorted(MONTH, key=len, reverse=True))
TEXTDATE = rx(rf"(?<!\w)(\d{{1,2}})(?:st|nd|rd|th|er)?\.?\s+({alternatives})\.?[, ]+\s*(\d{{4}})(?!\d)")
MDYTEXT = rx(rf"(?<!\w)({alternatives})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?[,]?\s+(\d{{4}})(?!\d)")
SUBTOTAL = rx(r"\b(?:sub[- ]?total(?:e)?|sous[- ]?total|zwischensumme|netto(?:betrag|summe)?|total\s+(?:ht|hors\s+taxes)|imponibile|totale\s+netto)\b")
TOTAL = rx(r"\b(?:grand\s+total|total(?:e)?\s+(?:ttc|a\s+payer|[aà]\s+payer|à\s+régler|da\s+pagare|fattura)|amount\s+(?:payable|due)|balance\s+due|invoice\s+total|endbetrag|gesamt(?:betrag|summe)?|brutto(?:betrag)?|zu\s+zahlen|montant\s+d[uû]|totale|total)\b")
CURR = rx(r"(?<![A-Z])(?:CHF|EUR|SFr\.?|Fr\.)\b|€")
NUMBER = rx(r"(?<![\w.])[-+]?\d+(?:(?:[.’' ,\u00a0\u202f]\d{3})+)?(?:[.,]\d{2})(?!\d)|(?<!\w)\d+(?![\w.,])")
TOKEN = re.compile(r"(?<!\w)(?:[A-Za-z]{1,9}[-/._])?[A-Za-z0-9]+(?:[-/._][A-Za-z0-9]+)*(?!\w)")
RF = rx(r"\bRF\s?\d{2}(?:\s?[A-Z0-9]){3,21}\b")
LONG_REFERENCE = rx(r"(?<!\d)(?:\d[ \t]?){11,27}(?!\d)")
ZIPCITY = re.compile(r"\b(?:(CH|DE|AT|FR|IT|BE|LI|LU|NL)[- ])?(\d{4,5})\s+([A-ZÀ-Ý][A-Za-zÀ-ÿ'-]+(?:\s+[A-ZÀ-Ý][A-Za-zÀ-ÿ'-]+){0,2})\b")
STREET = rx(r"^\s*(?:((?:rue|chemin|route|avenue|via|viale|piazza|place|strada)\b.{1,48}?|[\wÀ-ÿ -]{2,36}(?:strasse|straße|weg|gasse|platz|street|road|lane))\s+([0-9]{1,4}[a-z]?)\s*[,;]?(?:\s*$|\s+\d{4,5}\b))")
COUNTRIES = {"schweiz":"CH","suisse":"CH","switzerland":"CH","svizzera":"CH","france":"FR","frankreich":"FR","francia":"FR","italy":"IT","italia":"IT","italie":"IT","italien":"IT","germany":"DE","deutschland":"DE","allemagne":"DE","austria":"AT","österreich":"AT","autriche":"AT","belgium":"BE","belgique":"BE","liechtenstein":"LI","netherlands":"NL","luxembourg":"LU"}
FIELDS = ("issuer.name","number","issued_on","due_on","payment.reference","payment.iban","subtotal","total","currency","issuer.uid","issuer.address.street","issuer.address.house_number","issuer.address.zip","issuer.address.city","issuer.address.country")


def dates(text):
    values = []
    for pattern, form in ((ISO_DATE,"ymd"),(DMY,"dmy"),(TEXTDATE,"dMY"),(MDYTEXT,"Mdy")):
        for match in pattern.finditer(text):
            a,b,c = match.groups()
            if form == "ymd":
                y,m,d = int(a),int(b),int(c)
            elif form == "dmy":
                y,m,d = int(c),int(b),int(a)
                if len(c) == 2:
                    y += 2000
            elif form == "dMY":
                y,m,d = int(c),MONTH[b.casefold()],int(a)
            else:
                y,m,d = int(c),MONTH[a.casefold()],int(b)
            try:
                values.append((match.start(),date(y,m,d).isoformat()))
            except ValueError:
                pass
    return sorted(values)


def amount(token):
    cleaned = re.sub(r"[ ’'\u00a0\u202f]", "", token)
    if re.search(r"[.,]\d{2}$", cleaned):
        cleaned = re.sub(r"[.,]", "", cleaned[:-3]) + "." + cleaned[-2:]
    try:
        parsed = Decimal(cleaned)
        if abs(parsed) <= Decimal("1000000000000"):
            return int(parsed) if parsed == parsed.to_integral() else float(parsed)
    except InvalidOperation:
        pass
    return None


def near(anchor, row):
    """Same-row label/value or next line in the same column, measured in page coordinates."""
    x,y,r,b = anchor["box"]
    u,v,s,t = row["box"]
    if row is anchor:
        return 1.0
    if abs((v+t-y-b)/2) <= max(10,(b-y)/2) and -5 <= u-r <= 330:
        return max(.52,.94-(u-r)/850)
    if -3 <= v-b <= 55 and (abs(u-x) <= 110 or (u <= r and s >= x)):
        return max(.35,.90-max(0,v-b)/105-abs(u-x)/500)
    return 0.0


def company(text):
    t = text.strip(" ,:;|")
    anchor = SUPPLIER.search(t)
    if anchor and anchor.start() <= 5:
        t=t[anchor.end():].lstrip(" |-,:;")
    if not t or len(t)>100 or BUYER.search(t) or "@" in t or re.search(r"https?://|\bIBAN\b|\d{4}",t,re.I):
        return None
    if not re.search(r"[A-Za-zÀ-ÿ]{2,}",t) or len(t.split()) > 10 or DOCNUM.match(t):
        return None
    return t


def build(lines):
    acc = {key:{} for key in FIELDS}
    by_view = defaultdict(list)
    for line in lines:
        if line["text"].strip():
            by_view[(line["page"],line["view"])].append(line)

    def add(field,value,base,*proof):
        if value is None or value == "" or not proof:
            return
        score = round(base + max(0,min(100,proof[-1].get("conf",0))) / 1250,4)
        record = {"value":value,"score":score,"evidence":[{k:line[k] for k in ("page","view","box","text")} for line in proof]}
        prior = acc[field].get(value)
        if prior is None or score > prior["score"]:
            acc[field][value]=record

    for rows in by_view.values():
        kinds = {}
        for key,pat in [("sell",SUPPLIER),("buy",BUYER),("number",DOCNUM),("ref",REF),("issue",ISSUE),("due",DUE),("sub",SUBTOTAL),("total",TOTAL)]:
            kinds[key] = [r for r in rows if pat.search(r["text"]) and (key!="total" or not SUBTOTAL.search(r["text"]))]
        for line in rows:
            text=line["text"]; box=line["box"]
            def anchor(kind):
                options=[(near(a,line),idx,a) for idx,a in enumerate(kinds[kind])]
                strength,_,src=max(options,default=(0,-1,line),key=lambda pair: (pair[0],-pair[1]))
                return strength,src
            sell,sa=anchor("sell"); buy,ba=anchor("buy")
            name=company(text)
            if name and sell>buy and sell>.25:
                add("issuer.name",name,.55+.55*sell,sa,line)
            if name and LEGAL.search(name) and not BUYER.search(text) and (not buy or sell>buy):
                add("issuer.name",name,.62 if box[1]<350 else .36,line)
            if name and not buy and line["page"]==1 and box[1]<175 and len(name.split()) in range(1,7) and not re.search(r"\d|[:;|]",name):
                add("issuer.name",name,.29,line)
            if sell > buy or (buy == 0 and box[1]<290):
                boost=.35+.5*sell
                for uid in UID.finditer(text):
                    add("issuer.uid",uid.group().strip(),boost+(.17 if sell else 0),sa if sell else line,line)
                zv=ZIPCITY.search(text)
                if zv:
                    country,postal,city=zv.groups()
                    add("issuer.address.zip",postal,boost,line)
                    add("issuer.address.city",city,boost,line)
                    if country:
                        add("issuer.address.country",country,boost,line)
                raw=STREET.match(text)
                if raw:
                    add("issuer.address.street",raw[1].strip(),boost,line)
                    add("issuer.address.house_number",raw[2],boost,line)
                for key,country in COUNTRIES.items():
                    if re.search(r"\b"+key+r"\b",text,re.I):
                        add("issuer.address.country",country,boost,line)

            anchors = {k:anchor(k) for k in ("number","ref","issue","due","sub","total")}
            for pos,value in dates(text):
                for k,field,other in (("issue","issued_on","due"),("due","due_on","issue")):
                    strength,src=anchors[k]; opposite,_=anchors[other]
                    rolepat=ISSUE if k=="issue" else DUE
                    named=[a for a in rolepat.finditer(text) if a.end()<=pos]
                    oppositepat=DUE if k=="issue" else ISSUE
                    othernamed=[a for a in oppositepat.finditer(text) if a.end()<=pos]
                    if named and (not othernamed or named[-1].start()>othernamed[-1].start()):
                        base=1.19-(pos-named[-1].end())/170; add(field,value,base,line)
                    elif not opposite or strength > opposite:
                        add(field,value,.37+.53*strength+(0.02 if box[1]<400 else 0),src if strength else line,line)

            for k,field,pattern in (("number","number",DOCNUM),("ref","payment.reference",REF)):
                strength,src=anchors[k]
                if not strength:
                    continue
                label=pattern.search(text)
                tail=text[label.end():] if label else text
                tail=re.sub(r"^\s*(?:(?:N[.°ºo]?|Nr|No|Number)\s*[.°º:#-]?)?\s*[:#]?\s*","",tail,flags=re.I)
                if k=="ref":
                    for p in (RF,LONG_REFERENCE):
                        for m in p.finditer(tail):
                            add(field,m.group().strip(),.70+.45*strength,src,line)
                for m in TOKEN.finditer(tail):
                    code=m.group()
                    if not (len(code)>=3 and any(ch.isdigit() for ch in code)) or dates(code):
                        continue
                    add(field,code,.38+.56*strength+(0.15 if m.start()<6 else 0)-.001*m.start(),src,line)

            for m in IBAN.finditer(text):
                compact=re.sub(r"[ \t-]","",m.group().upper())
                country=compact[:2]
                length={"CH":21,"LI":21,"DE":22,"AT":20,"FR":27,"IT":27,"NL":18,"BE":16,"LU":20,"ES":24,"IE":22,"FI":18,"PT":25}.get(country)
                if length and len(compact)>=length:
                    candidate=compact[:length]; remainder=compact[length:]
                    if not remainder or (remainder.isalpha() and re.search(r"\s",m.group())):
                        add("payment.iban",candidate,.89,line)
            for m in CURR.finditer(text):
                val=m.group().upper()
                add("currency","EUR" if val in {"EUR","€"} else "CHF",.58+.26*max(anchors["sub"][0],anchors["total"][0]),line)
            for k,field in (("sub","subtotal"),("total","total")):
                strength,src=anchors[k]
                if not strength or (k=="total" and SUBTOTAL.search(text)) or (k=="sub" and TOTAL.search(text) and not SUBTOTAL.search(text)):
                    continue
                pat=SUBTOTAL if k=="sub" else TOTAL; label=pat.search(text)
                span=text[label.end():] if label else text
                nums=list(NUMBER.finditer(span))
                for index,m in enumerate(nums):
                    if m.end()<len(span) and span[m.end()] in "%/":
                        continue
                    add(field,amount(m.group()),.30+.61*strength+.17*(index==len(nums)-1)+.05*bool(re.search(r"[.,]\d{2}$",m.group())),src,line)
    return {field:sorted(items.values(),key=lambda val:(-val["score"],str(val["value"])))[:12] for field,items in acc.items()}
