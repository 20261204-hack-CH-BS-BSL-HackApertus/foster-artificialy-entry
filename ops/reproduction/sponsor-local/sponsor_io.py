"""Write one complete owner-only sponsor result with no replacement of prior runs."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "focused-production" / "restore"))
from restore import rename_exclusive


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(data):
    return sha256(data).hexdigest()


def publish(output, artifacts):
    if output.name in ("", ".", "..") or output.absolute() != output.resolve() or os.path.lexists(output):
        raise ValueError("Choose a fresh result directory under a real private directory.")
    parent = output.parent.resolve(strict=True)
    with TemporaryDirectory(dir=parent, prefix=".foster-output-") as temporary:
        folder = Path(temporary)
        for name, data in artifacts.items():
            if Path(name).name != name or name in ("", ".", ".."):
                raise ValueError("Invalid result filename.")
            with os.fdopen(os.open(folder / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
        parent_fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            rename_exclusive(parent_fd, folder.name, output.name)
            os.fsync(parent_fd)
        finally:
            os.close(parent_fd)
