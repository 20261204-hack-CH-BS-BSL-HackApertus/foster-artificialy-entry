"""Read bounded local requests and recover validated fields with the serving process's Apertus model."""
import json
from pathlib import Path
import sys

# Both the release tree and its runtime image place these first-party modules beside service/.
_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_ROOT / "offline"), str(_ROOT / "worker")]

from adapter import Apertus, MAX_REQUEST, ModelError, _load, validate_extraction
from invoice_date import select_field_r7
from model import ContextLimit, MODEL_ID
from pages import MAX_PAGES, Page
from recovery import RecoveringApertus, constrained_decision


NULLABLE_FLAGS = {"paid_before_invoice_issue", "printed_uid_matches_vendor",
                  "printed_name_matches_vendor", "printed_iban_matches_vendor"}
FLAG_NAMES = NULLABLE_FLAGS | {"vendor_match_count", "blacklist_match"}


def read_recovery(raw):
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_REQUEST:
        raise ValueError("invalid_request")
    record = _load(raw.decode("utf-8"))
    if type(record) is not dict or record.get("model") != MODEL_ID:
        raise ValueError("invalid_request")
    operation = record.get("operation")
    if operation == "extract":
        if record.keys() != {"operation", "model", "pages"}:
            raise ValueError("invalid_request")
        pages = record["pages"]
        if type(pages) is not list or not 1 <= len(pages) <= MAX_PAGES:
            raise ValueError("invalid_pages")
        for index, page in enumerate(pages, 1):
            if (type(page) is not dict or page.keys() != {"page", "method", "text"}
                    or type(page["page"]) is not int or page["page"] != index or page["method"] != "ocr"
                    or type(page["text"]) is not str or "\0" in page["text"]):
                raise ValueError("invalid_pages")
            page["text"].encode("utf-8", errors="strict")
        if not any(page["text"].strip() for page in pages):
            raise ValueError("empty_pages")
        return operation, {"pages": pages}
    if operation != "decide" or record.keys() != {"operation", "model", "extraction", "flags"}:
        raise ValueError("invalid_request")
    extraction = validate_extraction(record["extraction"])
    if extraction != record["extraction"]:
        raise ValueError("uncanonical_extraction")
    flags = record["flags"]
    if (type(flags) is not dict or flags.keys() != FLAG_NAMES or type(flags["vendor_match_count"]) is not int
            or not 0 <= flags["vendor_match_count"] <= 2147483647 or type(flags["blacklist_match"]) is not bool
            or any(flags[k] is not None and type(flags[k]) is not bool for k in NULLABLE_FLAGS)):
        raise ValueError("invalid_flags")
    return operation, {"extraction": extraction, "flags": flags}


class _RecoveryChat(Apertus):
    """Feed grouped retries into the resident model and the existing strict completion parser."""

    def __init__(self, native):
        self.native = native
        self.model = MODEL_ID

    def extract(self, pages):
        # The standalone client already tried full-object extraction before requesting this operation.
        # Enter RecoveringApertus's bounded grouped/individual OCR path directly.
        raise ModelError("Primary extraction was rejected by the client.")

    def _post(self, body):
        request = _load(body)
        try:
            content, finish, _, _ = self.native.generate(request["messages"], request["max_tokens"])
        except ContextLimit:
            # The existing recovery algorithm uses this diagnostic to partition bounded OCR fragments.
            raise ModelError("Document exceeds the model context window.") from None
        envelope = {"model": self.model, "choices": [{"finish_reason": finish,
                    "message": {"role": "assistant", "content": content}}]}
        return json.dumps(envelope, ensure_ascii=False, allow_nan=False).encode("utf-8")


def recover(native, operation, data):
    if operation == "extract":
        pages = [Page(item["page"], item["text"], item["method"]) for item in data["pages"]]
        client = RecoveringApertus(_RecoveryChat(native), native, field_selector=select_field_r7)
        return validate_extraction(client.extract(pages))
    if operation != "decide":
        raise ValueError("invalid_operation")
    answer = constrained_decision(native, data["extraction"], data["flags"])
    if answer not in ("pay", "not_pay"):
        raise ModelError("The resident model did not select an allowed disposition.")
    return answer
