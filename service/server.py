"""Single-user, loopback-only chat completion endpoint for the Foster invoice runner."""
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path

from model import ContextLimit, MAX_OUTPUT_TOKENS, MODEL_ID, NativeModel

MAX_REQUEST_BYTES = 96 * 1024


def unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate_json_keys")
    return result


def read_request(raw):
    data = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_object)
    if type(data) is not dict or data.keys() != {"model", "temperature", "max_tokens", "stream", "messages"}:
        raise ValueError("invalid_request")
    limit = data["max_tokens"]
    if (data["model"] != MODEL_ID or type(data["temperature"]) not in {int, float}
            or data["temperature"] != 0 or data["stream"] is not False
            or type(limit) is not int or not 1 <= limit <= MAX_OUTPUT_TOKENS):
        raise ValueError("invalid_request")
    messages = data["messages"]
    if not isinstance(messages, list) or len(messages) != 2:
        raise ValueError("invalid_messages")
    for role, message in zip(("system", "user"), messages):
        if (type(message) is not dict or message.keys() != {"role", "content"} or message["role"] != role
                or not isinstance(message["content"], str) or not message["content"].strip()):
            raise ValueError("invalid_messages")
        message["content"].encode("utf-8", errors="strict")
    return messages, limit


class InvoiceHandler(BaseHTTPRequestHandler):
    server_version = "foster"
    sys_version = ""
    timeout = 15

    def log_message(self, format, *args):
        # Paths, request lines, client text and query strings are never logged.
        pass

    def reply(self, status, record):
        body = json.dumps(record, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        self.wfile.write(body)

    def error(self, status, code):
        self.reply(status, {"error": {"code": code}})

    def serve_recovery(self, body):
        try:
            from structured import read_recovery, recover
            from adapter import ModelError
        except Exception:
            return self.error(500, "model_failed")
        try:
            operation, data = read_recovery(body)
        except (ValueError, RecursionError):
            return self.error(400, "invalid_request")
        except Exception:
            return self.error(500, "model_failed")
        try:
            result = recover(self.server.backend, operation, data)
        except ModelError:
            return self.error(422, "recovery_unusable")
        except ContextLimit:
            return self.error(400, "context_length_exceeded")
        except Exception:
            return self.error(500, "model_failed")
        self.reply(200, {"model": MODEL_ID, "result": result})

    def do_POST(self):
        if (self.headers.get_all("Host") != [f"127.0.0.1:{self.server.server_port}"]
                or "Origin" in self.headers or "Sec-Fetch-Site" in self.headers):
            return self.error(403, "untrusted_origin")
        recovery = self.path == "/v1/foster/recovery" and getattr(self.server, "recovery_enabled", False)
        if self.path != "/v1/chat/completions" and not recovery:
            return self.error(404, "unknown_path")
        if "Transfer-Encoding" in self.headers or self.headers.get_content_type() != "application/json":
            return self.error(415, "unsupported_body")
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdigit() or len(lengths[0]) > 10:
            return self.error(411, "invalid_content_length")
        length = int(lengths[0])
        if length > MAX_REQUEST_BYTES:
            return self.error(413, "request_too_large")
        try:
            body = self.rfile.read(length)
            if len(body) != length:
                raise ValueError("short_body")
        except (ValueError, RecursionError, OSError):
            return self.error(400, "invalid_request")
        if recovery:
            return self.serve_recovery(body)
        try:
            messages, limit = read_request(body)
        except (ValueError, RecursionError, OSError):
            return self.error(400, "invalid_request")
        try:
            content, reason, prompt_tokens, completion_tokens = self.server.backend.generate(messages, limit)
        except ContextLimit:
            return self.error(400, "context_length_exceeded")
        except Exception:
            return self.error(500, "model_failed")
        self.reply(200, {
            "object": "chat.completion", "model": MODEL_ID,
            "choices": [{"index": 0, "finish_reason": reason,
                         "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                      "total_tokens": prompt_tokens + completion_tokens},
        })


def make_server(model, port=0, *, recovery_enabled=False):
    server = HTTPServer(("127.0.0.1", port), InvoiceHandler)
    server.backend = model
    server.recovery_enabled = recovery_enabled
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path, help="Read-only pinned checkpoint directory")
    parser.add_argument("--manifest", type=Path, help="Team checkpoint.json; defaults to the release image copy")
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    model = NativeModel(args.snapshot, manifest=args.manifest)
    with make_server(model, args.port, recovery_enabled=True) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
