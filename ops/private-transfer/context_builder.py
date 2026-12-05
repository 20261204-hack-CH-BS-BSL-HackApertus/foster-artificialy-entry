import hashlib
import os
from pathlib import Path
import shutil
import stat


PRIVATE_SUFFIXES = (".key", ".p12", ".pfx", ".pk8", ".private.pem")
PRIVATE_HEADERS = tuple(
    b"-----BEGIN " + label + b"-----"
    for label in (
        b"PRIVATE KEY",
        b"ENCRYPTED PRIVATE KEY",
        b"RSA PRIVATE KEY",
        b"EC PRIVATE KEY",
        b"OPENSSH PRIVATE KEY",
    )
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def safe_relative(value):
    path = Path(value)
    require(not path.is_absolute() and path.parts
            and all(part not in ("", ".", "..") for part in path.parts),
            "invalid_context_member")
    return path


def inspect_member(source_root, relative):
    source = source_root / relative
    details = source.lstat()
    require(stat.S_ISREG(details.st_mode) and not source.is_symlink(),
            "context_member_not_regular")
    lowered = relative.as_posix().casefold()
    require(not lowered.endswith(PRIVATE_SUFFIXES), "private_extension_rejected")
    raw = source.read_bytes()
    lines = {line.strip() for line in raw.splitlines()}
    require(not any(header in lines for header in PRIVATE_HEADERS), "private_key_content_rejected")
    after = source.lstat()
    require((details.st_dev, details.st_ino, details.st_size, details.st_mtime_ns)
            == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns),
            "context_member_changed")
    return raw


def build_context(source_root, destination, members):
    source_root = Path(source_root).resolve(strict=True)
    destination = Path(destination)
    require(destination.is_absolute() and not destination.exists(), "context_destination_not_new")
    relative_members = [safe_relative(value) for value in members]
    require(relative_members and len(relative_members) == len(set(relative_members)),
            "invalid_context_allowlist")
    inspected = [(relative, inspect_member(source_root, relative)) for relative in relative_members]
    destination.mkdir(mode=0o700, parents=True)
    try:
        for relative, raw in inspected:
            target = destination / relative
            target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            target.write_bytes(raw)
            target.chmod(0o644)
        manifest = {
            relative.as_posix(): hashlib.sha256(raw).hexdigest()
            for relative, raw in inspected
        }
        return {
            "format": "foster-private-build-context-v1",
            "file_count": len(manifest),
            "manifest_sha256": hashlib.sha256(
                "".join(f"{name}\0{manifest[name]}\n" for name in sorted(manifest)).encode()
            ).hexdigest(),
        }
    except Exception:
        shutil.rmtree(destination, ignore_errors=True)
        raise
