"""Compare disputed invoice dates against their actual roles and payment terms."""
from collections import Counter
import re
from string import ascii_uppercase

from adapter import ModelError, _scalar
from currency_final import select_field_r6
from currency_review import windows
from date_options import date_options
from date_review import decide
from grounded import folded


DISPUTED = "The native model retained an unsupported date after checking its components."
ROLES = {"due_on": "the deadline the supplier prints for payment of this invoice",
         "issued_on": "the date when the supplier issued this invoice"}
HINTS = re.compile(r"\b(?:due|payable|payment terms|within|net\s*\d+|invoice date|issued|"
                   r"fallig\w*|zahlbar|zahlungs\w*|frist|tage\w*|rechnungsdatum|"
                   r"echeance|delai|paiement|date de facture|emission|jours?|"
                   r"scadenz\w*|pagamento|entro|giorni|data fattura|vencimiento|plazo)\b")
YES_NO = ({"verdict": "yes", "answer": "Yes, this occurrence gives the requested date."},
          {"verdict": "no", "answer": "No, this occurrence serves another role or is unclear."})
UNVERIFIED = {"verdict": "unverified", "answer": "A specific date is legible but its reading is unverified."}


def ask(native, scope, question, lines, options, *, hints=()):
    if not 2 <= len(options) <= len(ascii_uppercase):
        raise ModelError("Invalid number of final invoice date alternatives.")
    payload = {"scope": scope, "lines": lines, "options": dict(zip(ascii_uppercase, options))}
    if hints:
        payload["other_invoice_lines"] = hints
    index = decide(native, question, payload, len(options))
    if type(index) is not int or not 0 <= index < len(options):
        raise ModelError("Invalid native final invoice date decision.")
    return options[index]


def abstentions(path):
    rows = [{"verdict": "absent", "answer": "This invoice does not show a readable date for the requested field."},
            {"verdict": "ambiguous", "answer": "Its role or calendar interpretation cannot be resolved."}]
    if path == "due_on":
        rows.append({"verdict": "terms_only", "answer": "Only payment terms are given, without a printed deadline."})
    return rows


def cue_lines(pages):
    # Pass matching text through as evidence only. A label or duration never establishes an output.
    records = []
    for page in pages:
        source = page["text"].splitlines()
        for i, line in enumerate(source):
            match = HINTS.search(folded(line))
            if match:
                start = max(0, match.start() - 35)
                record = [page["page"], i + 1, line[start:start + 120]]
                if i + 1 < len(source) and len(line.strip()) < 50:
                    record.append(source[i + 1][:70])
                records.append(record)
    if len(records) <= 6:
        return records
    return [records[i * (len(records) - 1) // 5] for i in range(6)]


def role_reviews(native, path, readings, event):
    votes = {}
    for row in readings:
        key = row.page, row.source_start
        if key in votes:
            continue
        lines = [[row.page, row.line, row.literal, row.excerpt]]
        question = (f"Does the highlighted printed date give {ROLES[path]}? Answer yes or no. "
                    "Look for its label and purpose; service, delivery and document dates can differ.")
        result = ask(native, "role", question, lines, YES_NO)
        votes[key] = result["verdict"]
        event["role_" + result["verdict"]] += 1
    return votes


def prepare(readings, votes):
    options, lines, indices = [], [], {}
    for row in readings:
        key = row.page, row.source_start
        if key not in indices:
            indices[key] = len(lines)
            lines.append({"page": row.page, "line": row.line, "literal": row.literal,
                          "nearby_text": row.excerpt, "role_vote": votes[key]})
        option = {"verdict": "supported", "value": row.value, "source": indices[key], "year_basis": row.year_basis}
        if row.anchor_page is not None:
            option["year_anchor"] = [row.anchor_page, row.anchor_line, row.anchor_excerpt]
        options.append(option)
    return options, lines


def compare(native, path, readings, votes, hints, event):
    # Every reading reaches native adjudication. Compress large candidate sets by relative preference
    # before the final comparison, whose alternatives always include explicit documentary abstentions.
    pending = list(readings)
    while len(pending) > 16:
        winners = []
        for offset in range(0, len(pending), 8):
            batch = pending[offset:offset + 8]
            if len(batch) == 1:
                winners.extend(batch)
                continue
            options, lines = prepare(batch, votes)
            question = (f"Which offered reading is most plausible as {ROLES[path]}? Rank these real readings "
                        "against each other. Ambiguity and absence are assessed in the final invoice decision.")
            best = ask(native, "rank", question, lines, options, hints=hints)
            winners.append(batch[options.index(best)])
            event["ranking_comparisons"] += 1
        pending = winners
    return pending


def review_without_readings(native, path, batches, event):
    evidence, seen = [], Counter()
    for batch in batches:
        lines = [[item.page, item.line, item.value] for item in batch]
        locations = [{"verdict": "locate", "position": i, "answer": f"Inspect source line {i + 1}."}
                     for i in range(len(lines))]
        question = (f"Which listed line appears to contain {ROLES[path]}? If none establishes this field, "
                    "select the appropriate missing or ambiguous explanation.")
        answer = ask(native, "localize", question, lines, [*locations, *abstentions(path)])
        event["localized_windows"] += 1
        verdict = answer["verdict"]
        if verdict == "locate":
            index = answer["position"]
            selected = lines[index]
            answer = ask(native, "localized", f"Does this line show a specific readable calendar date for "
                         f"{ROLES[path]}? Classify what is visible.", lines[max(0, index - 1):index + 2],
                         [*abstentions(path), UNVERIFIED])
            verdict = answer["verdict"]
            event["localized_confirmations"] += 1
        else:
            selected = [batch[0].page, batch[0].line, " ".join(item.value for item in batch)[:180]]
        seen[verdict] += 1
        if seen[verdict] <= 2:
            evidence.append([*selected, verdict])
    event["localization_verdicts"] = dict(seen)
    return evidence


def select_field_r7(native, path, pages, *, history=None):
    try:
        return select_field_r6(native, path, pages, history=history)
    except ModelError as error:
        if path not in ROLES or str(error) != DISPUTED:
            raise
    batches = windows(pages)
    readings = date_options(pages)
    physical = {(row.page, row.source_start) for row in readings}
    event = {"method": "native_invoice_date", "path": path, "status": "failed",
             "typed_date_count": len(readings), "printed_occurrences": len(physical),
             "basis_counts": dict(Counter(row.year_basis for row in readings)), "role_yes": 0, "role_no": 0,
             "localized_windows": 0, "localized_confirmations": 0, "ranking_comparisons": 0,
             "invoice_comparisons": 0}
    if history is not None:
        history.append(event)
    if len(physical) > 160 or len(readings) > 640:
        raise ModelError("The invoice exceeds the final date review budget.")
    hints = cue_lines(pages)
    votes = role_reviews(native, path, readings, event)
    finalists = compare(native, path, readings, votes, hints, event)
    options, lines = prepare(finalists, votes)
    choices = [*options, *abstentions(path)]
    if not finalists:
        lines.extend(review_without_readings(native, path, batches, event))
        choices.append(UNVERIFIED)
    question = (f"What calendar date does the supplier show as {ROLES[path]}? Compare labels, source text, "
                "and invoice chronology. A local role vote is advisory. Distinguish issue, payment, "
                "delivery and service dates. Payment terms alone do not supply a printed due date. "
                "For 'century_interpretation' only YY is printed: 19YY and 20YY are interpretations. "
                "Choose ambiguity if the invoice cannot resolve the role, order or century. Select one answer.")
    result = ask(native, "invoice", question, lines, choices, hints=hints)
    event["invoice_comparisons"] += 1
    verdict = result["verdict"]
    event["invoice_verdict"] = verdict
    if verdict == "unverified":
        raise ModelError("The model asserts an invoice date with no verified calendar reading.")
    if verdict == "supported":
        selected = finalists[options.index(result)]
        value = _scalar(path, selected.value)
        interpreted = selected.year_basis in {"century_interpretation", "competing_anchors"}
        event.update(status="accepted", selection="interpreted_date" if interpreted else "printed_date",
                     year_basis=selected.year_basis, page=selected.page, line=selected.line,
                     source_start=selected.source_start)
        return value
    event.update(status="accepted", selection="explicit_null")
    return None
