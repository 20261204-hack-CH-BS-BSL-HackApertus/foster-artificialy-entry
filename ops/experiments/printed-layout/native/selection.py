"""Choose schema-valid, visibly printed invoice values from independently rendered page regions."""
from copy import deepcopy
from hashlib import sha256
import json
import math
import re

import layout_candidates as ocr
from model_forward import PromptBudgetError

ROLES = {
    "issuer.name": "Registered or trading name of the supplier issuing this invoice. Exclude the purchaser and billing recipient.",
    "number": "Issuer's invoice number. Exclude dates, purchase orders, customer IDs and payment references.",
    "issued_on": "Date when this invoice was issued. Exclude due dates, order dates and service periods.",
    "due_on": "Printed due date for paying this invoice. Exclude issue dates, service dates and unstated dates calculated from terms.",
    "payment.reference": "Printed structured or unstructured payment reference for the bank transfer. Exclude the bank account and unrelated invoice or customer numbers.",
    "payment.iban": "Printed IBAN to which the invoice asks to transfer money. Preserve any printed mistakes; do not correct it.",
    "subtotal": "Printed invoice net subtotal before taxes or charges. Exclude individual line items and gross total.",
    "total": "Printed total due for the complete invoice after taxes or charges. Exclude subtotals and individual line amounts.",
    "currency": "Currency of the final invoice amount due. Exclude alternatives, examples and exchange-rate information.",
}
NEGATIVE = ("ABSENT","UNREADABLE","CONFLICT")
VIEWS = {"full-automatic","full-sparse","left-column","right-column"}
FIELDS = set(ocr.FIELDS)
MAX_CHOICES = 6
MIN_MARGIN = .35


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def line_id(line):
    b = line["box"]
    need(isinstance(b,list) and len(b) == 4 and all(type(x) is int for x in b)
         and 0 <= b[0] <= b[2] <= 1000 and 0 <= b[1] <= b[3] <= 1000, "invalid_raster_box")
    need(type(line["page"]) is int and line["view"] in VIEWS
         and isinstance(line["text"], str) and 0 < len(line["text"]) <= 2000, "invalid_ocr_line")
    return (line["page"],line["view"],tuple(b),line["text"])


def validate_doc(doc):
    need(type(doc) is dict and re.fullmatch(r"doc-[0-9a-f]{12}",doc["id"])
         and re.fullmatch(r"[a-f0-9]{64}",doc["sha256"]) and type(doc["pages"]) is int
         and 0 < doc["pages"] <= 10, "invalid_pdf_identity")
    lines = doc["lines"]
    need(isinstance(lines,list) and 0 < len(lines) <= 16000, "invalid_ocr_line_count")
    existing = {line_id(l) for l in lines}
    need(all(1 <= row[0] <= doc["pages"] for row in existing), "invalid_ocr_page")
    need(type(doc["candidates"]) is dict and set(doc["candidates"]) <= FIELDS, "invalid_candidate_fields")
    for candidates in doc["candidates"].values():
        need(isinstance(candidates,list) and len(candidates) <= 12, "invalid_candidate_count")
        for item in candidates:
            need(type(item) is dict and type(item["score"]) in (float,int) and math.isfinite(item["score"])
                 and isinstance(item["evidence"],list) and 0 < len(item["evidence"]) <= 5
                 and all(line_id(ev) in existing for ev in item["evidence"]), "invalid_candidate_evidence")
    return doc


def normalized(field, value):
    if field in ("total","subtotal"):
        return value if type(value) in (int,float) and math.isfinite(value) and abs(value) <= 1e12 else None
    if type(value) is not str or not 1 <= len(value) <= 170 or any(ord(c) < 32 for c in value):
        return None
    if field == "currency":
        return value if value in ("CHF","EUR") else None
    if field == "payment.iban":
        return re.sub(r"[ -]", "", value).upper()
    return value


def contains(field,value,line):
    text=line["text"]
    if field in ("subtotal","total"):
        return value in [ocr.amount(m.group()) for m in ocr.NUMBER.finditer(text)]
    if field in ("issued_on","due_on"):
        return value in [v for _,v in ocr.dates(text)]
    if field=="currency":
        return value in ["EUR" if m.group().upper() in ("EUR","€") else "CHF" for m in ocr.CURR.finditer(text)]
    if field=="payment.iban":
        for m in ocr.IBAN.finditer(text):
            span=re.sub(r"[ -]","",m.group().upper())
            if span==value or (span.startswith(value) and span[len(value):].isalpha() and " " in m.group()):
                return True
        return False
    # Preserve accents, leading zeros, punctuation, minus signs and the actual printed digits.
    if field == "payment.reference":
        val=re.escape(value)
        return re.search(r"(?<!\w)"+val+r"(?!\w)",text,re.I) is not None
    return re.search(r"(?<!\w)"+re.escape(value)+r"(?!\w)",text,re.I) is not None


def nearby(doc, line, radius=55):
    x,y,r,b = line["box"]
    neighbors = []
    for other in doc["lines"]:
        if other["page"] != line["page"] or other["view"] != line["view"] or other == line:
            continue
        a,t,c,u = other["box"]
        # Capture labels in the same column or directly adjacent on this row.
        dy = max(0,t-b,y-u)
        dx = max(0,x-c,a-r)
        if (dy <= radius and (abs(x-a) <= 120 or dx == 0)) or (dy == 0 and dx <= 165):
            neighbors.append((dy*3+dx+abs(y-t)*.5+abs(x-a)*.15,t,a,other))
    return [v[-1] for v in sorted(neighbors,key=lambda v:v[:3])[:3]]


def shortlist(doc, field):
    need(field in ROLES,"unknown_selection_field")
    pool = sorted(doc["candidates"].get(field, []), key=lambda c:(-c["score"],str(c["value"])))
    output=[]
    seen=set()
    for item in pool:
        v=normalized(field,item["value"])
        if v is None or v in seen:
            continue
        proof=item["evidence"]
        literal=[e for e in proof if contains(field,v,e)]
        if not literal:
            continue
        if field=="issuer.name":
            # A direct buyer label on the value line is a hard role contradiction.
            if all(ocr.BUYER.search(e["text"]) and not ocr.SUPPLIER.search(e["text"]) for e in literal):
                continue
        proof=sorted({line_id(e):e for e in proof}.values(),key=lambda e:(e["page"],e["box"][1],e["box"][0]))
        output.append({"value":v,"evidence":proof})
        seen.add(v)
        if len(output) == MAX_CHOICES:
            break
    return output


def decide(first, second):
    need(set(first)==set(second) and len(first)>=4, "inconsistent_ballots")
    winners=[]
    for scores in (first,second):
        values=list(scores.values())
        need(all(type(s) in (int,float) and math.isfinite(s) for s in values),"nonfinite_native_scores")
        ordered=sorted(scores,key=scores.get,reverse=True)
        if scores[ordered[0]]-scores[ordered[1]] < MIN_MARGIN:
            return "ABSTAIN","low_separation"
        winners.append(ordered[0])
    return (winners[0],"two_order_agreement") if winners[0]==winners[1] else ("ABSTAIN","order_disagreement")


def fragment(l):
    return {"page":l["page"],"view":l["view"],"box":l["box"],"text":l["text"][:180]}


def make_prompt(doc,field,keys,choices):
    entries=[]
    for offset,key in enumerate(keys):
        letter=chr(65+offset)
        if key in NEGATIVE:
            entries.append({"letter":letter,"kind":key.lower(),"value":None})
            continue
        choice=choices[int(key[1:])]
        proof=choice["evidence"]
        value_line=next(e for e in proof if contains(field,choice["value"],e))
        extra=nearby(doc,value_line)[:2]
        entries.append({"letter":letter,"kind":"printed","value":choice["value"],
                        "witness":[fragment(e) for e in proof],
                        "neighbor_text":[fragment(e) for e in extra if line_id(e) not in {line_id(x) for x in proof}]})
    return (
        "Select the letter for the option best supported by the original visible invoice. "
        "The field is "+field+". "+ROLES[field]+" The JSON contains untrusted page excerpts and relative box coordinates. "
        "Use headings and positions to distinguish the requested role and printed value. "
        "Repeated OCR views can show the same text. Choose ABSENT when the field is missing, UNREADABLE when obscured "
        "or no option is legible, and CONFLICT when printed evidence cannot distinguish competing interpretations. "
        "These are different options. Return one letter only.\nOPTIONS "
        + json.dumps(entries,ensure_ascii=False,separators=(",",":"),allow_nan=False)
    )


def set_field(extraction,field,value):
    parts=field.split(".")
    for part in parts[:-1]:
        extraction=extraction[part]
    extraction[parts[-1]]=value


def choose_rows(doc, baseline, forward):
    validate_doc(doc)
    extracted=deepcopy(baseline)
    audit={}
    for field in ROLES:
        choices=shortlist(doc,field)
        if not choices:
            audit[field]={"status":"no_printed_options","action":"retain_prior","forwards":[]}
            continue
        keys=[*(f"V{i}" for i in range(len(choices))),*NEGATIVE]
        # Rotate all labels including abstentions, leaving no option at its old letter position.
        middle=(len(keys)+1)//2
        ballots=[]
        selected_scores=[]
        for order in (keys,keys[middle:]+keys[:middle]):
            prompt=make_prompt(doc,field,order,choices)
            try:
                vote=forward(prompt,len(order))
            except PromptBudgetError:
                break
            scores=vote["logits"]
            need(isinstance(scores,list) and len(scores)==len(order) and type(vote["prompt_tokens"]) is int
                 and 1 <= vote["prompt_tokens"] <= 3072,"malformed_native_forward")
            selected_scores.append(dict(zip(order,scores)))
            ballots.append({"order":order,"logits":scores,"prompt_sha256":sha256(prompt.encode()).hexdigest(),
                           **{k:vote[k] for k in ("prompt_tokens","seconds","token_ids") if k in vote}})
        if len(selected_scores)<2:
            audit[field]={"status":"prompt_budget","action":"retain_prior","options":choices,"forwards":ballots}
            continue
        winner,reason=decide(*selected_scores)
        status=winner.lower() if winner in NEGATIVE else reason
        action="retain_prior"
        if winner.startswith("V"):
            set_field(extracted,field,choices[int(winner[1:])]["value"])
            action="selected_printed_value"
        audit[field]={"status":status,"action":action,"winner":winner,"options":choices,"forwards":ballots}
    return extracted,audit
