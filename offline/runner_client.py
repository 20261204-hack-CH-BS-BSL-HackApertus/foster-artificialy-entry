"""Standalone runner access to the native service's optional invoice recovery."""
from http.client import HTTPConnection, HTTPException
import json

from adapter import Apertus, MAX_REQUEST, MAX_RESPONSE, ModelError, _load, validate_extraction
from config import ServiceError


class RunnerApertus(Apertus):
    def extract(self, pages):
        try:
            return super().extract(pages)
        except ModelError as rejected:
            if not any(page.text.strip() for page in pages):
                raise
            evidence = [{"page": p.number, "method": p.method, "text": p.text} for p in pages]
            result = self._recover({"operation": "extract", "pages": evidence}, rejected)
        try:
            normalized = validate_extraction(result)
        except ModelError:
            raise ServiceError("Invalid extraction in the native recovery response.") from None
        if normalized != result:
            raise ServiceError("The native recovery response requires a complete canonical extraction.")
        return normalized

    def decide(self, extraction, flags):
        try:
            return super().decide(extraction, flags)
        except ModelError as rejected:
            result = self._recover({"operation": "decide", "extraction": validate_extraction(extraction),
                                    "flags": flags}, rejected)
        if result not in ("pay", "not_pay"):
            raise ServiceError("Invalid disposition in the native recovery response.")
        return result

    def _recover(self, payload, rejected):
        body = json.dumps({"model": self.model, **payload}, ensure_ascii=False,
                          separators=(",", ":"), allow_nan=False).encode("utf-8")
        if len(body) > MAX_REQUEST:
            raise rejected
        # Recovery can perform multiple bounded native generations in the server process.
        connection = HTTPConnection(self._config.host, self._config.port, timeout=600)
        try:
            connection.request("POST", "/v1/foster/recovery", body=body,
                               headers={"Content-Type": "application/json"})
            response = connection.getresponse()
            if response.status in (404, 405, 413):
                raise rejected
            if response.status not in (200, 400, 422):
                raise ServiceError(f"The loopback recovery service returned HTTP {response.status}.")
            raw = response.read(MAX_RESPONSE + 1)
            if len(raw) > MAX_RESPONSE:
                raise ServiceError("The recovery response exceeds its response budget.")
        except (OSError, HTTPException):
            raise ServiceError("The loopback recovery service is unreachable or timed out.") from None
        finally:
            connection.close()
        try:
            record = _load(raw)
        except (ValueError, UnicodeError, RecursionError):
            raise ServiceError("Malformed native recovery response.") from None
        if response.status != 200:
            error = record.get("error") if isinstance(record, dict) else None
            if isinstance(error, dict) and (
                (response.status == 422 and error.get("code") == "recovery_unusable")
                or (response.status == 400 and error.get("code") in ("context_length_exceeded", "invalid_request"))
            ):
                raise rejected
            raise ServiceError("Unrecognized native recovery error.")
        if not isinstance(record, dict) or record.keys() != {"model", "result"} or record["model"] != self.model:
            raise ServiceError("Malformed native recovery envelope or mismatched model.")
        return record["result"]
