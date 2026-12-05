"""Bound loopback batch requests and account for each generation before advancing an invoice."""
from dataclasses import dataclass, field
from http.client import HTTPConnection, HTTPException
from http.server import HTTPServer
from math import isfinite
from secrets import token_hex
from socket import SHUT_RDWR
from threading import Event, Lock, Timer
from time import monotonic

from adapter import Apertus, MAX_REQUEST, MAX_RESPONSE, ModelError, _load
from config import CHAT_PATH, ModelConfig, ServiceError
from model import MODEL_ID
from server import InvoiceHandler


REQUEST_SECONDS = 450
DRAIN_SECONDS = 60
TICKET_HEADER = "X-Foster-Batch-Ticket"


class BatchTransportError(ServiceError):
    def __init__(self, phase, settled=True, *, kind="protocol"):
        self.phase = phase
        self.settled = settled
        self.kind = kind
        super().__init__("The batch inference transport failed at " + phase + ".")


@dataclass
class Ticket:
    token: str = field(default_factory=lambda: token_hex(24))
    done: Event = field(default_factory=Event)
    started: bool = False


class RequestGate:
    """Retire an unclaimed HTTP request or wait for its one active handler to finish."""

    def __init__(self):
        self._lock = Lock()
        self._active = None
        self.poisoned = False

    def issue(self):
        with self._lock:
            if self.poisoned or self._active is not None:
                raise BatchTransportError("outstanding_request", settled=False)
            self._active = Ticket()
            return self._active

    def claim(self, token):
        with self._lock:
            ticket = self._active
            if self.poisoned or ticket is None or ticket.started or token != ticket.token:
                return None
            ticket.started = True
            return ticket

    def settle(self, ticket, timeout):
        with self._lock:
            if self._active is not ticket:
                raise BatchTransportError("ticket_mismatch", settled=False)
            if not ticket.started:
                # A delayed request carrying the retired ticket can no longer invoke the model.
                self._active = None
                return True
        ticket.done.wait(timeout)
        with self._lock:
            if ticket.done.is_set():
                self._active = None
                return True
            self.poisoned = True
            return False


class BatchHandler(InvoiceHandler):
    def do_POST(self):
        headers = self.headers.get_all(TICKET_HEADER, [])
        ticket = self.server.request_gate.claim(headers[0]) if len(headers) == 1 else None
        try:
            if ticket is None:
                return self.error(409, "unrecognized_batch_request")
            super().do_POST()
        except OSError:
            # A timed-out client can close while its native generation is finishing.
            pass
        finally:
            if ticket is not None:
                ticket.done.set()


def make_batch_server(native, port=0):
    if type(port) is not int or not 0 <= port <= 65535:
        raise ValueError("Invalid batch loopback port.")
    server = HTTPServer(("127.0.0.1", port), BatchHandler)
    server.backend = native
    server.request_gate = RequestGate()
    return server


def _bounded(value, maximum):
    return type(value) in {int, float} and isfinite(value) and 0 < value <= maximum


class BatchApertus(Apertus):
    """Keep the typed Apertus chat contract with a batch-specific deadline and completion gate."""

    def __init__(self, server, model_id, *, request_timeout=REQUEST_SECONDS, drain_timeout=DRAIN_SECONDS):
        host, port = server.server_address
        if (not isinstance(server, HTTPServer) or server.RequestHandlerClass is not BatchHandler
                or host != "127.0.0.1" or type(port) is not int or not 1 <= port <= 65535
                or server.socket.getsockname() != (host, port)
                or model_id != MODEL_ID or not isinstance(server.request_gate, RequestGate)
                or not _bounded(request_timeout, REQUEST_SECONDS) or not _bounded(drain_timeout, DRAIN_SECONDS)):
            raise ValueError("Invalid loopback batch model, address or transport deadline.")
        super().__init__(ModelConfig(host, port, model_id))
        self.request_gate = server.request_gate
        self.request_timeout = request_timeout
        self.drain_timeout = drain_timeout

    def _post(self, body):
        if not isinstance(body, bytes) or len(body) > MAX_REQUEST:
            raise ModelError("Evidence exceeds the configured request budget.")
        ticket = self.request_gate.issue()
        deadline = monotonic() + self.request_timeout
        connection = HTTPConnection(self._config.host, self._config.port, timeout=min(10, self.request_timeout))
        phase = "connect"
        expiry = None

        def remaining():
            seconds = deadline - monotonic()
            if seconds <= 0:
                raise TimeoutError()
            connection.sock.settimeout(seconds)

        try:
            connection.connect()
            wire = connection.sock

            def interrupt_read_or_write():
                try:
                    wire.shutdown(SHUT_RDWR)
                except OSError:
                    pass

            # A socket timeout bounds an idle operation. This one-shot timer also bounds a partial reply.
            expiry = Timer(max(0, deadline - monotonic()), interrupt_read_or_write)
            expiry.daemon = True
            expiry.start()
            phase = "send_request"
            remaining()
            connection.request("POST", CHAT_PATH, body=body, headers={
                "Content-Type": "application/json", TICKET_HEADER: ticket.token})
            phase = "response_headers"
            remaining()
            with connection.getresponse() as response:
                phase = "response_body"
                if response.status == 413:
                    raise ModelError("The inference service rejected the size of this document.")
                if response.status == 400:
                    try:
                        record = _load(response.read(8193))
                        if record.get("error", {}).get("code") == "context_length_exceeded":
                            raise ModelError("Document exceeds the model context window.")
                    except ModelError:
                        raise
                    except (AttributeError, ValueError, RecursionError):
                        pass
                if response.status != 200:
                    raise BatchTransportError("http_status")
                raw = response.read(MAX_RESPONSE + 1)
                if monotonic() > deadline:
                    raise TimeoutError()
                if len(raw) > MAX_RESPONSE:
                    raise BatchTransportError("response_size")
                return raw
        except (OSError, HTTPException) as error:
            kind = "deadline" if isinstance(error, TimeoutError) or monotonic() >= deadline else "connection"
            raise BatchTransportError(phase, kind=kind) from None
        finally:
            if expiry is not None:
                expiry.cancel()
            try:
                connection.close()
            finally:
                if not self.request_gate.settle(ticket, self.drain_timeout):
                    raise BatchTransportError(phase, settled=False, kind="drain_expired") from None


def generation_delta(before, after, keys, *, settled):
    if not settled:
        return {}
    result = {}
    for key in keys:
        old, new = before[key], after[key]
        if key == "generation_s":
            valid = all(type(n) in {int, float} and isfinite(n) for n in (old, new))
        else:
            valid = all(type(n) is int for n in (old, new))
        if not valid or old < 0 or new < old:
            raise ValueError("Invalid batch generation counters.")
        result[key] = new - old
    if result["calls"] != result["eos_stops"] + result["length_stops"]:
        raise ValueError("Inconsistent batch generation stop counts.")
    return result


def record_generation(row, before, after, keys, *, settled):
    try:
        row["generation"] = generation_delta(before, after, keys, settled=settled)
    except (KeyError, ValueError):
        row.update(status="inference_failure", error_class="GenerationAccountingError", extraction=None,
                   disposition=None, generation={})
        settled = False
    row["generation_accounting"] = "settled" if settled else "unresolved"
    if row["status"] == "accepted" and (not settled or row["generation"]["calls"] < 2):
        row.update(status="incomplete_inference", extraction=None, disposition=None)
