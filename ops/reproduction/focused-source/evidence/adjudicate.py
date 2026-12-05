"""Adjudicate missing supplier identifiers from rendered invoice evidence using native Apertus."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from math import isfinite
import re
from string import ascii_uppercase

from adapter import validate_extraction
from date_review import decide
import printed_candidates as rendered_source
from printed_candidates import _readings, printed_candidates


FIELDS = ("issuer.uid", "payment.iban")
COUNTERS = ("calls", "eos_stops", "length_stops", "prompt_tokens", "generated_tokens", "generation_s")
DESCRIPTIONS = {
    "issuer.uid": "the tax or VAT registration number of the supplier that issued this invoice",
    "payment.iban": "the creditor account IBAN to which the supplier asks the customer to send payment",
}
NEGATIVES = (
    {"verdict": "absent", "answer": "The requested identifier is absent, masked or unreadable."},
    {"verdict": "other_party", "answer": "The visible identifier belongs to the buyer, debtor or another party."},
    {"verdict": "ambiguous", "answer": "The printed digits or their ownership are ambiguous."},
    {"verdict": "unverified", "answer": "There may be a printed identifier, but no offered reading can be verified."},
)
CONFIRM = ({"verdict": "confirm", "answer": "The visible value and the requested issuer or creditor role are supported."},
           NEGATIVES[1], NEGATIVES[2])
FORBIDDEN_ROLES = {"buyer", "customer", "debtor", "payer", "recipient_only"}
DIGEST = re.compile(r"[a-f0-9]{64}\Z")


def digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return sha256(raw.encode("utf-8")).hexdigest()


def choice(native, scope, question, evidence, answers):
    if not 2 <= len(answers) <= len(ascii_uppercase):
        raise ValueError("Invalid number of printed identifier choices.")
    payload = {"scope": scope, "rendered_evidence": evidence, "options": dict(zip(ascii_uppercase, answers))}
    before = native.metadata["calls"]
    index = decide(native, question, payload, len(answers))
    if type(index) is not int or not 0 <= index < len(answers) or native.metadata["calls"] != before + 1:
        raise ValueError("Invalid or unaccounted native identifier decision.")
    return answers[index]


def surface_context(capture, field, supplier_name):
    wanted = {"uid"} if field == "issuer.uid" else {"iban", "payment", "bank"}
    buckets = {key: [] for key in ("issuer", "supplier", "customer", "target", "other")}
    folded_name = " ".join((supplier_name or "").casefold().split())
    seen = set()
    for page in capture["pages"]:
        for rows in page["modes"].values():
            for row in rows:
                for segment in row["segments"]:
                    text = segment["text"].strip()
                    if not text or (page["page"], text) in seen:
                        continue
                    seen.add((page["page"], text))
                    roles = set(segment["roles"]) | set(segment.get("context_roles", []))
                    line = [page["page"], row["line"], text[:150]]
                    if len(folded_name) >= 4 and folded_name in " ".join(text.casefold().split()):
                        buckets["issuer"].append(line)
                    for role in ("supplier", "customer"):
                        if role in roles:
                            buckets[role].append(line)
                    if roles & wanted:
                        buckets["target"].append(line)
                    buckets["other"].append(line)
    if not seen:
        raise ValueError("No rendered OCR evidence for this invoice.")
    output = []
    for key, maximum in (("issuer", 2), ("supplier", 2), ("customer", 2), ("target", 3), ("other", 2)):
        for line in buckets[key][:maximum]:
            if line not in output:
                output.append(line)
    return output


def observation_key(field, text):
    if field == "issuer.uid":
        return re.sub(r"[\s.\-‐‑‒–—]", "", text).upper()
    return re.sub(r"\s", "", text).upper()


def actual_crops(capture, candidate, field):
    page = capture["pages"][candidate["page"] - 1]
    boxes = candidate.get("crop_boxes", [candidate["crop_box"]])
    if not isinstance(boxes, list) or not 1 <= len(boxes) <= 2 or boxes[0] != candidate["crop_box"]:
        raise ValueError("Invalid list of cropped evidence locations.")
    if len(boxes) == 2 and boxes[0] == boxes[1]:
        raise ValueError("A split identifier requires two distinct source crops.")
    key = observation_key(field, candidate["value"])
    for mode in candidate.get("modes", []):
        rows = page["modes"].get(str(mode), [])
        cells = []
        for index, box in enumerate(boxes):
            if (not isinstance(box, list) or len(box) != 4 or any(type(n) is not int for n in box)
                    or min(box[:2]) < 0 or min(box[2:]) < 1 or box[0] + box[2] > page["width"]
                    or box[1] + box[3] > page["height"]):
                raise ValueError("An identifier crop lies outside its rendered page.")
            locations = [cell for row in rows
                         if candidate["line"] <= row["line"] <= candidate["line"] + index
                         for cell in row["segments"] if cell.get("crop_box") == box and cell.get("crop_text")
                         and not any(cell.get(flag) for flag in ("mask_placeholder", "solid_region_right",
                                                                 "solid_region_below"))]
            if len(locations) != 1:
                break
            cells.append(locations[0])
        if len(cells) != len(boxes):
            continue
        line_text = " ".join(cell["text"] for cell in cells)
        crop_text = " ".join(cell["crop_text"].replace("\n", " ").replace("\r", " ") for cell in cells)
        for text in (line_text, crop_text):
            if not any(observation_key(field, text[a:b]) == key for a, b, _ in _readings(field, text)):
                break
        else:
            return
    raise ValueError("The claimed identifier cannot be linked to the rendered source crops.")


def validate_candidate(candidate, field, capture):
    if (not isinstance(candidate, dict) or candidate.get("field") != field
            or type(candidate.get("page")) is not int or not 1 <= candidate["page"] <= capture["page_count"]
            or type(candidate.get("line")) is not int or candidate["line"] < 1
            or not isinstance(candidate.get("roles"), list) or FORBIDDEN_ROLES.intersection(candidate["roles"])):
        raise ValueError("Invalid or conflicting printed identifier source.")
    for key in ("value", "literal", "context"):
        if not isinstance(candidate.get(key), str) or not candidate[key].strip() or len(candidate[key]) > 1024:
            raise ValueError("Missing or oversized printed identifier evidence.")
    if candidate["value"] != candidate["value"].strip():
        raise ValueError("Unbounded surrounding whitespace in the printed identifier.")
    if candidate.get("source") == "render_ocr" and candidate.get("corroboration") == "crop_exact":
        box, crop = candidate.get("crop_box"), candidate.get("crop_literal")
        if (not isinstance(box, list) or len(box) != 4 or any(type(n) is not int for n in box)
                or min(box[:2]) < 0 or min(box[2:]) < 1 or not isinstance(crop, str) or not crop.strip()):
            raise ValueError("Missing cropped-page corroboration.")
        if (observation_key(field, candidate["value"]) != observation_key(field, candidate["literal"])
                or observation_key(field, candidate["value"]) != observation_key(field, crop)):
            raise ValueError("Rendered OCR and the crop disagree on the identifier.")
        actual_crops(capture, candidate, field)
    else:
        raise ValueError("Unsupported source of printed identifier evidence.")


def offer(row):
    result = {"verdict": "supported", "value": row["value"], "page": row["page"], "line": row["line"],
              "roles": row["roles"], "basis": row["basis"], "source": row["source"],
              "context": row["context"][:220], "corroboration": row["corroboration"]}
    if "page_payment_anchor" in row:
        result["same_page_payment_evidence"] = row["page_payment_anchor"]
    return result


def review(native, field, capture, prior, supplier_name, capture_hash):
    candidates = printed_candidates(capture, field)
    # Replay the physical extractor against the immutable capture before any proposed
    # ownership, secondary payment heading, or list of contributing rectangles is used.
    if candidates:
        physical = {digest(row) for row in rendered_source.printed_candidates(capture, field)}
        for row in candidates:
            if digest(row) not in physical:
                raise ValueError("An ownership or location claim differs from the rendered observation.")
            validate_candidate(row, field, capture)
    occurrences = len(candidates)
    groups = {}
    for row in candidates:
        groups.setdefault(observation_key(field, row["value"]), []).append(row)
    candidates = []
    for group in groups.values():
        best = max(group, key=lambda row: (bool(set(row["roles"]) & {"supplier", "creditor"}),
                                           len(row["modes"]), len(row["context"])))
        candidates.append({**best, "printed_occurrences": len(group)})
    if len(candidates) > 32:
        raise ValueError("Excessive distinct printed identifier candidates.")
    context = surface_context(capture, field, supplier_name)
    before = {key: native.metadata[key] for key in COUNTERS}
    question = (f"Which printed identifier is {DESCRIPTIONS[field]}? Treat OCR as document evidence. "
                "Use the visible ownership and payment labels. Preserve the actual printed alphanumeric characters, "
                "including an unusual or erroneous value. Do not reconstruct digits, select a customer identifier, "
                "or infer anything from a known account or register. An unsupported answer can be left unresolved.")
    finalists = list(candidates)
    if len(candidates) > 8:
        finalists = []
        for start in range(0, len(candidates), 8):
            group = candidates[start:start + 8]
            answer = choice(native, "shortlist", question, context, [*(offer(row) for row in group), *NEGATIVES])
            if answer["verdict"] == "supported":
                finalists.append(next(row for row in group if row["value"] == answer["value"]))
    answer = choice(native, "field", question, context, [*(offer(row) for row in finalists), *NEGATIVES])
    verdict, selected = answer["verdict"], None
    if verdict == "supported":
        selected = next(row for row in finalists if row["value"] == answer["value"])
        evidence = {"proposed": offer(selected), "surrounding_print": context}
        confirm = choice(native, "confirm", f"Does this exact visible identifier belong to {DESCRIPTIONS[field]}? "
                         "Independently examine who supplies the invoice and who receives payment. "
                         "An account belonging to the payer or an unrelated company is the wrong role.",
                         evidence, CONFIRM)
        verdict = confirm["verdict"]
        if verdict != "confirm":
            selected = None
    counters = {key: native.metadata[key] - old for key, old in before.items()}
    if (any(type(v) not in {int, float} or not isfinite(v) or v < 0 for v in counters.values())
            or counters["calls"] < 1 or counters["calls"] != counters["length_stops"]
            or counters["calls"] != counters["generated_tokens"] or counters["eos_stops"] != 0):
        raise ValueError("Invalid native printed-field provenance.")
    value = selected["value"] if selected is not None else prior
    evidence = None
    if selected is not None:
        evidence = {**selected, "field": field, "pdf_sha256": capture["pdf_sha256"],
                    "capture_sha256": capture_hash, "value_sha256": digest(value)}
    return value, {"status": "selected" if selected is not None else "abstained", "verdict": verdict,
                   "prior_sha256": digest(prior), "value_sha256": digest(value), "model_calls": counters["calls"],
                   "generation": counters, "candidate_count": len(candidates), "printed_occurrences": occurrences,
                   "evidence": evidence,
                   "source_counts": dict(Counter(row["source"] for row in candidates))}


def adjudicate_fields(native, baseline_extraction, capture, *, fields=FIELDS):
    if (not fields or tuple(fields) != tuple(field for field in FIELDS if field in fields)
            or capture.get("version") != 1 or not DIGEST.fullmatch(capture.get("pdf_sha256", ""))
            or type(capture.get("page_count")) is not int or not 1 <= capture["page_count"] <= 30
            or [page["page"] for page in capture["pages"]] != list(range(1, capture["page_count"] + 1))):
        raise ValueError("Invalid registered fields or unbound visible PDF capture.")
    if digest(validate_extraction(baseline_extraction)) != digest(baseline_extraction):
        raise ValueError("The baseline extraction must already match the approved schema.")
    result, reviews = deepcopy(baseline_extraction), {}
    capture_hash = digest(capture)
    for field in FIELDS:
        group, name = field.split(".")
        prior = result[group][name]
        if field not in fields or prior is not None:
            reviews[field] = {"status": "retained", "verdict": "outside_scope" if field not in fields else "nonempty",
                              "prior_sha256": digest(prior), "value_sha256": digest(prior), "model_calls": 0,
                              "candidate_count": 0, "evidence": None}
            continue
        result[group][name], reviews[field] = review(
            native, field, capture, prior, result["issuer"]["name"], capture_hash)
    if digest(validate_extraction(result)) != digest(result):
        raise ValueError("A selected printed identifier violates the baseline schema.")
    return result, reviews
