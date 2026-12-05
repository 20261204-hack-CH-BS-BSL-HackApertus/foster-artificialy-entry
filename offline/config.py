"""Configuration for a directly connected, loopback-only inference server."""

from dataclasses import dataclass
from ipaddress import ip_address
import os
from urllib.parse import urlsplit


MODELS = {"swiss-ai/Apertus-v1.5-8B", "swiss-ai/Apertus-v1.5-70B"}
CHAT_PATH = "/v1/chat/completions"


class ServiceError(RuntimeError):
    """The configured inference service cannot complete the benchmark."""


@dataclass(frozen=True)
class ModelConfig:
    host: str
    port: int
    model: str

    @classmethod
    def from_env(cls):
        model = os.environ.get("FOSTER_APERTUS_MODEL")
        if model not in MODELS:
            raise ServiceError("Set FOSTER_APERTUS_MODEL to an approved Apertus v1.5 model ID.")
        url = os.environ.get("FOSTER_APERTUS_ENDPOINT", "")
        try:
            parts = urlsplit(url)
            host = parts.hostname or ""
            port = parts.port
            address = ip_address(host)
        except ValueError:
            raise ServiceError("Set FOSTER_APERTUS_ENDPOINT to the numeric loopback chat endpoint.") from None
        valid = (parts.scheme == "http" and address.is_loopback and "%" not in host
                 and parts.path == CHAT_PATH and parts.username is None and parts.password is None
                 and "?" not in url and "#" not in url and not any(c.isspace() for c in url)
                 and port is not None and port > 0)
        if not valid:
            raise ServiceError("The chat endpoint requires HTTP, a numeric loopback IP, an explicit port and /v1/chat/completions.")
        return cls(str(address), port, model)
