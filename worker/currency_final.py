"""Make an invoice-wide currency decision when a prior OCR window was still disputed."""
from collections import Counter, defaultdict
from string import ascii_uppercase

from adapter import ModelError, _scalar
from currency_review import select_field_r5, windows
from date_review import decide
from payable_markers import markers_for_quote, payable_markers


DISPUTED = "The native currency selection lacks a verified printed marker."
NEGATIVES = (
    {"verdict": "ambiguous", "answer": "The invoice does not establish which currency applies."},
    {"verdict": "absent", "answer": "The billing currency is missing or unreadable."},
    {"verdict": "unsupported", "answer": "The invoice uses a currency outside CHF and EUR."},
)
UNVERIFIED = {"verdict": "unverified", "answer": "A specific CHF or EUR mark is legible but unverified."}
YES_NO = ({"verdict": "yes", "answer": "Yes, it labels the amount the customer owes."},
          {"verdict": "no", "answer": "No, it is unrelated or unclear."})


def ask(native, scope, prompt, lines, choices):
    if not 2 <= len(choices) <= len(ascii_uppercase):
        raise ModelError("Invalid size of currency decision.")
    payload = {"scope": scope, "lines": lines, "options": dict(zip(ascii_uppercase, choices))}
    index = decide(native, prompt, payload, len(choices))
    if type(index) is not int or not 0 <= index < len(choices):
        raise ModelError("Invalid final native currency decision.")
    return choices[index]


def identify_payable(native, markers, event):
    findings = defaultdict(list)
    for marker in markers:
        lines = [[marker.page, marker.line, marker.excerpt, marker.marker]]
        prompt = ("Does the highlighted currency mark denominate the amount the supplier asks its "
                  "customer to pay? Answer yes or no. An exchange-rate illustration or bank detail "
                  "is insufficient.")
        choice = ask(native, "payable", prompt, lines, YES_NO)
        yes = choice["verdict"] == "yes"
        event["payable_yes" if yes else "payable_no"] += 1
        findings[marker.code, marker.basis].append((yes, marker))
    # Each code and each interpretation remains eligible at invoice scope, even after a local 'no'.
    # Each representative is an actual occurrence. The model sees its original context and the local vote.
    return [entry for group in findings.values()
            for entry in sorted(group, key=lambda item: not item[0])[:2]]


def locate_without_typed_marker(native, batches, markers, event):
    observations = defaultdict(list)
    for batch in batches:
        lines = [[item.page, item.line, item.value] for item in batch]
        locators = [{"verdict": "locate", "page": item.page, "line": item.line, "position": i,
                     "answer": "Inspect this printed line."} for i, item in enumerate(batch)]
        prompt = ("Which line shows the currency of the amount due? Select that line if it exists. "
                  "Otherwise indicate whether the unit is absent, ambiguous or unsupported.")
        choice = ask(native, "localize", prompt, lines, [*locators, *NEGATIVES])
        event["localized_windows"] += 1
        if choice["verdict"] == "locate":
            index = choice["position"]
            around = lines[max(0, index - 1):index + 2]
            source = lines[index]
            for marker in markers:
                if marker.marker in source[2] and markers_for_quote(
                    [marker], page=source[0], line=source[1], quote=marker.marker
                ):
                    around.append([marker.page, marker.line, marker.marker, marker.basis])
            answer = ask(native, "localized", "Can this visible line establish a supported billing currency? "
                         "Examine the unit next to the amount. If a specific CHF or EUR mark is genuinely "
                         "legible, report that claim for the final review.", around, [*NEGATIVES, UNVERIFIED])
            verdict = answer["verdict"]
            event["lines_inspected"] += 1
        else:
            verdict = choice["verdict"]
            source = [batch[0].page, batch[0].line, " ".join(item.value for item in batch)[:200]]
        if len(observations[verdict]) < 2:
            observations[verdict].append([*source, verdict])
    return [row for values in observations.values() for row in values]


def select_field_r6(native, path, pages, *, history=None):
    try:
        return select_field_r5(native, path, pages, history=history)
    except ModelError as error:
        if path != "currency" or str(error) != DISPUTED:
            raise
    batches = windows(pages)
    markers = payable_markers(pages)
    positives = [m for m in markers if m.code in {"CHF", "EUR"}
                 and m.basis in {"printed_marker", "franc_interpretation"}]
    event = {"method": "native_invoice_currency", "path": path, "status": "failed",
             "marker_counts": dict(Counter(m.basis for m in markers)), "typed_marker_count": len(positives),
             "payable_yes": 0, "payable_no": 0, "localized_windows": 0, "lines_inspected": 0,
             "invoice_comparisons": 0}
    if history is not None:
        history.append(event)
    if len(positives) > 160:
        raise ModelError("Invoice exceeds the supported currency marker review budget.")
    finalists = identify_payable(native, positives, event)
    options, lines = [], []
    for index, (yes, marker) in enumerate(finalists):
        interpreted = marker.basis == "franc_interpretation"
        answer = ("CHF, interpreting the printed franc unit on this amount as Swiss francs." if interpreted
                  else f"{marker.code}, as explicitly marked on this invoice.")
        options.append({"verdict": "supported", "code": marker.code, "basis": marker.basis, "source": index,
                        "answer": answer})
        lines.append([marker.page, marker.line, marker.excerpt, marker.marker,
                      "locally identified as payable" if yes else "payable role locally unclear", index])
    witnesses = defaultdict(int)
    for marker in markers:
        if marker.basis in {"unsupported", "ambiguous"} and witnesses[marker.basis] < 2:
            lines.append([marker.page, marker.line, marker.excerpt, marker.basis])
            witnesses[marker.basis] += 1
    options.extend(NEGATIVES)
    if not finalists:
        lines.extend(locate_without_typed_marker(native, batches, markers, event))
        options.append(UNVERIFIED)
    prompt = ("In what currency does the issuer ask to be paid? Use the payable amount and its printed "
              "unit. An unqualified franc amount can support the CHF interpretation or remain ambiguous. "
              "Do not derive currency from an address, an IBAN, or a conversion. Select one final answer.")
    answer = ask(native, "invoice", prompt, lines, options)
    event["invoice_comparisons"] += 1
    verdict = answer["verdict"]
    event["invoice_verdict"] = verdict
    if verdict == "unverified":
        raise ModelError("Invoice currency remains positively asserted without verifiable evidence.")
    event["status"] = "accepted"
    if verdict == "supported":
        marker = finalists[answer["source"]][1]
        selection = "interpreted_currency" if marker.basis == "franc_interpretation" else "printed_currency"
        event.update(selection=selection, currency_basis=marker.basis, page=marker.page, line=marker.line)
        return _scalar("currency", marker.code)
    event["selection"] = "explicit_null"
    return None
