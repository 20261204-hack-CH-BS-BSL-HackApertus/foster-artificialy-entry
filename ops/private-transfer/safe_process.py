"""Run an external command without exposing its stdout, stderr, arguments, or paths.

The result intentionally contains only a caller-supplied phase, a fixed status,
and a numeric exit code.  It is suitable for outer operator boundaries that may
invoke Azure CLI commands against confidential object keys.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Mapping, Sequence


SAFE_STATUSES = frozenset({"succeeded", "failed", "timed_out", "unavailable"})


@dataclass(frozen=True)
class SafeProcessResult:
    phase: str
    status: str
    exit_code: int | None

    def public(self) -> dict[str, str | int | None]:
        return asdict(self)


def _phase(value: str) -> str:
    if not value or len(value) > 64 or not value.replace("_", "").replace("-", "").isalnum():
        raise ValueError("invalid_safe_phase")
    return value


def run_quiet(
    command: Sequence[str | os.PathLike[str]],
    *,
    phase: str,
    timeout_seconds: int,
    environment: Mapping[str, str] | None = None,
    cwd: Path | None = None,
) -> SafeProcessResult:
    """Capture both inherited command streams before process creation.

    The temporary files bound to stdout and stderr are never parsed or returned.
    This avoids reproducing Azure CLI progress, remote error bodies, blob keys,
    or caller-provided filenames in an operator response.
    """
    checked_phase = _phase(phase)
    if not 1 <= timeout_seconds <= 3600:
        raise ValueError("invalid_safe_timeout")
    if not command or not all(isinstance(part, (str, os.PathLike)) for part in command):
        raise ValueError("invalid_safe_command")
    if cwd is not None and (not cwd.is_absolute() or not cwd.is_dir()):
        raise ValueError("invalid_safe_working_directory")
    run_environment = None if environment is None else dict(environment)
    try:
        with tempfile.TemporaryFile() as standard_out, tempfile.TemporaryFile() as standard_error:
            completed = subprocess.run(
                [os.fspath(part) for part in command],
                stdin=subprocess.DEVNULL,
                stdout=standard_out,
                stderr=standard_error,
                timeout=timeout_seconds,
                cwd=None if cwd is None else os.fspath(cwd),
                env=run_environment,
                check=False,
            )
    except subprocess.TimeoutExpired:
        return SafeProcessResult(checked_phase, "timed_out", None)
    except OSError:
        return SafeProcessResult(checked_phase, "unavailable", None)
    if completed.returncode == 0:
        return SafeProcessResult(checked_phase, "succeeded", 0)
    return SafeProcessResult(checked_phase, "failed", completed.returncode)
