"""Resolve an invalid localized currency quote with bounded native review of visible invoice text."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from string import ascii_uppercase

from adapter import ModelError, _scalar
from currency_evidence import evidence
from date_recovery import groups
from date_review import decide, select_field_r4
from grounded import Candidate


QUOTE_ERRORS = {
    "Invalid localized span response.",
    "The localized quote is absent from the selected OCR line.",
    "The selected code is part of another printed identifier.",
    "The quoted OCR span cannot be converted to the requested type.",
}
VERDICTS = ("absent", "ambiguous", "unsupported", "readable")
QUESTION = (
    "Identify the billing currency of the amount payable on this invoice. The accepted codes are CHF "
    "and EUR. Those codes in this instruction are not evidence. Choose a supported code only "
    "when its currency marker is printed for the invoiced amount. A price conversion, bank account "
    "denomination, language, address, IBAN, or supplier jurisdiction does not establish the billing currency. "
    "A franc_interpretation option means an actual franc abbreviation or name is linked to a monetary "
    "amount. CHF is the franc currency in the accepted set, but other franc currencies exist. Choose that "
    "interpretation only if the payable amount and its context support it. A named foreign franc is "
    "unsupported. Choose ambiguous if the denomination remains unclear. "
    "Absent means the marker is missing or unreadable. Ambiguous means the visible marker cannot resolve "
    "the denomination. Unsupported means a different billing currency is legible. Readable means you see "
    "a billing currency in the text that the other answers do not capture."
)


@dataclass(frozen=True)
class Verdict:
    kind: str
    code: str | None
    page: int
    line: int
    excerpt: str
    basis: str | None = None


def windows(pages):
    seen = set()
    result = []
    for page in pages:
        number, text = page.get("page"), page.get("text")
        if (page.get("method") != "ocr" or type(number) is not int or number < 1 or number in seen
                or not isinstance(text, str)):
            raise ModelError("Invalid numbered OCR page for currency review.")
        seen.add(number)
        parts = []
        for line, raw in enumerate(text.splitlines(), start=1):
            for start in range(0, len(raw), 144):
                segment = raw[start:start + 160]
                if segment.strip():
                    parts.append(Candidate(segment, number, line))
        result.extend(groups(parts, max_chars=600, max_count=10))
    if not result or len(result) > 160:
        raise ModelError("Visible OCR is empty or exceeds the currency review budget.")
    return result


def ask(native, scope, question, lines, markers):
    options = [{"verdict": name} for name in VERDICTS]
    supported = {}
    for marker in markers:
        if marker.kind == "supported" and marker.code in {"CHF", "EUR"}:
            code, basis = marker.code, getattr(marker, "basis", None) or "printed_marker"
        elif (marker.kind == "ambiguous" and getattr(marker, "can_interpret_franc", False)):
            code, basis = "CHF", "franc_interpretation"
        else:
            continue
        supported.setdefault((code, basis), Verdict("supported", code, marker.page, marker.line,
                                                     marker.excerpt, basis))
    for item in supported.values():
        options.append({"verdict": "supported", "code": item.code, "page": item.page, "line": item.line,
                        "evidence": item.excerpt, "basis": item.basis})
    payload = {"scope": scope, "lines": lines, "options": dict(zip(ascii_uppercase, options))}
    index = decide(native, question, payload, len(options))
    if type(index) is not int or not 0 <= index < len(options):
        raise ModelError("Invalid native currency decision.")
    answer = options[index]
    return answer["verdict"], supported.get((answer.get("code"), answer.get("basis")))


def review_window(native, batch, markers, event):
    lines = [[item.page, item.line, item.value] for item in batch]
    kind, chosen = ask(native, "window", QUESTION, lines, markers)
    if kind == "readable":
        event["second_reads"] += 1
        second = ("Inspect the actual currency marker and the nearby payable amount again. A rejected "
                  "or incomplete quote cannot establish a currency value. If there is only a number, "
                  "a bare monetary abbreviation, an unsupported currency or no readable mark, select "
                  "the corresponding verdict. Keep readable only if a different legible mark persists. ")
        kind, chosen = ask(native, "recheck", second + QUESTION, lines, markers)
    if chosen is not None:
        return chosen
    witness = next((item for item in markers if item.kind == kind), None)
    if witness is not None:
        return Verdict(kind, None, witness.page, witness.line, witness.excerpt)
    return Verdict(kind, None, batch[0].page, batch[0].line, " ".join(item.value for item in batch)[:300])


def select_field_r5(native, path, pages, *, history=None):
    try:
        return select_field_r4(native, path, pages, history=history)
    except ModelError as error:
        if path != "currency" or str(error) not in QUOTE_ERRORS:
            raise
    batches = windows(pages)
    by_line = defaultdict(list)
    for marker in evidence(pages):
        by_line[marker.page, marker.line].append(marker)
    event = {"method": "native_currency_review", "path": path, "reviewed_windows": 0,
             "second_reads": 0, "invoice_comparisons": 0, "status": "failed"}
    if history is not None:
        history.append(event)
    votes = []
    for batch in batches:
        keys = dict.fromkeys((item.page, item.line) for item in batch)
        markers = [marker for key in keys for marker in by_line[key]]
        votes.append(review_window(native, batch, markers, event))
        event["reviewed_windows"] += 1
    counts = Counter(vote.kind for vote in votes)
    event["window_verdicts"] = dict(counts)
    supported = [vote for vote in votes if vote.kind == "supported"]
    decided = supported[0] if supported else None
    disputed = any(vote.kind in {"ambiguous", "unsupported", "readable"} for vote in votes)
    if supported and (len({(vote.code, vote.basis) for vote in supported}) > 1 or disputed):
        # Every window was reviewed above. Keep bounded witnesses from each competing verdict for arbitration.
        witnesses = defaultdict(list)
        for vote in votes:
            bucket = witnesses[vote.kind, vote.code, vote.basis]
            if vote.kind != "absent" and len(bucket) < 2:
                bucket.append(vote)
        records = [vote for bucket in witnesses.values() for vote in bucket]
        lines = [[vote.page, vote.line, vote.excerpt[:260], vote.kind, vote.code] for vote in records]
        final = ("Compare the currency evidence from different parts of the invoice. Give the denomination "
                 "used to settle the invoice, taking account of conversions, fees and bank details. ")
        result, decided = ask(native, "invoice", final + QUESTION, lines, supported)
        event["invoice_comparisons"] += 1
        if result == "readable":
            raise ModelError("The native currency selection lacks a verified printed marker.")
        event["invoice_verdict"] = result
    elif not supported and counts["readable"]:
        raise ModelError("The native currency selection lacks a verified printed marker.")
    event["status"] = "accepted"
    if decided is not None:
        selection = "interpreted_currency" if decided.basis == "franc_interpretation" else "printed_currency"
        event.update(page=decided.page, line=decided.line, selection=selection, currency_basis=decided.basis)
        return _scalar("currency", decided.code)
    event["selection"] = "explicit_null"
    return None
