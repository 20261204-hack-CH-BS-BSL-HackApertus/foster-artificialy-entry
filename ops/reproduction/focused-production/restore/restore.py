"""Verify or restore the historical distributed focused worker without running it."""
import argparse
from contextlib import contextmanager
import ctypes
import hashlib
import io
import json
import os
from pathlib import Path
import re
import secrets
import stat
import sys
from uuid import UUID
import zipfile


SOURCES = ("worker.py", "contract.py.tmpl", "bootstrap.py.tmpl", "combined_run.py.tmpl")
OUTPUTS = ("__main__.py", "contract.py", "bootstrap.py", "combined_run.py", "worker.zip")
PINS = {
    "worker.py": "2ab05f8b2ea42e670d48ce9462bbbeb5f8582dbdfa451d320802817202580e84",
    "contract.py.tmpl": "9476c204400efa1ec5eb8f8216a4318dc575aaead50558b16248e73e2e196a49",
    "bootstrap.py.tmpl": "334aab230e5d1fa379e7ae59d59fee53dde8a29d9b180a92a28b196905d6b689",
    "combined_run.py.tmpl": "b75371cb35cacb6dbf66c80ea140bd537fd40d9e1a76d884272215a4d78483fd",
    "__main__.py": "2ab05f8b2ea42e670d48ce9462bbbeb5f8582dbdfa451d320802817202580e84",
    "contract.py": "593fff15ce5dc8e04d97adbbefdf7a904ff4575d8a66fc0b1119a7b69242ec4d",
    "bootstrap.py": "fa75181d0bea956bc73f8bc4633a43d9c416cf21ef526da4e1114598c3f17c57",
    "combined_run.py": "42bf263e9e9d5c35755f08e6935f23d3895bae8ee691ba66010b6b8ae9a09426",
    "worker.zip": "caf89e28349a14bc5aea3b47528a880c3369b3b884f66c084e2a9e946e642dce",
}
COORDINATES = {"ACCOUNT", "CONTAINER", "REGISTRY", "OUTPUT", "SOURCE", "JOB_NAME"}
PATTERNS = {
    "ACCOUNT": r"[a-z0-9]{3,24}",
    "CONTAINER": r"[a-z0-9](?:[a-z0-9]|-(?!-)){1,61}[a-z0-9]",
    "REGISTRY": r"[a-z0-9]{5,50}\.azurecr\.io",
    "JOB_NAME": r"[a-z](?:[a-z0-9]|-(?!-)){1,30}[a-z0-9]",
}
MARK = b"@@FOSTER_PRIVATE_"
DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check_bytes(name, data, pins):
    check(isinstance(data, bytes) and sha(data) == pins[name], "Source or artifact digest mismatch.")


def validate_coordinates(values):
    check(isinstance(values, dict) and set(values) == COORDINATES, "Unexpected coordinate fields.")
    check(all(type(v) is str and v.isascii() for v in values.values()), "Invalid coordinate encoding.")
    for key, pattern in PATTERNS.items():
        check(re.fullmatch(pattern, values[key]), "Invalid deployment coordinate.")
    for key in ("OUTPUT", "SOURCE"):
        value = values[key]
        check(re.fullmatch(r"[0-9a-f-]{36}", value), "Invalid namespace identifier.")
        parsed = UUID(value)
        check(parsed.version == 4 and str(parsed) == value, "Invalid namespace identifier.")
    check(values["OUTPUT"] != values["SOURCE"], "The two namespaces must be distinct.")


def expand(template, keys, values):
    result = template
    for key in sorted(keys):
        token = MARK + key.encode("ascii") + b"@@"
        check(result.count(token) == 1, "Unexpected template placeholder count.")
        result = result.replace(token, values[key].encode("ascii"))
    check(MARK not in result, "Unexpected template placeholder.")
    return result


def worker_archive(main, contract):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED) as bundle:
        for name, raw in (("__main__.py", main), ("contract.py", contract)):
            member = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            member.create_system = 3
            member.external_attr = 0o100400 << 16
            bundle.writestr(member, raw)
    return stream.getvalue()


def assemble(sources, coordinates, pins):
    validate_coordinates(coordinates)
    check(set(sources) == set(SOURCES) and set(pins) == set(SOURCES + OUTPUTS),
          "Unexpected source or checksum inventory.")
    for name, data in sources.items():
        check_bytes(name, data, pins)
    main = sources["worker.py"]
    check(MARK not in main, "Unexpected executable template placeholder.")
    contract = expand(sources["contract.py.tmpl"], COORDINATES, coordinates)
    bootstrap = expand(sources["bootstrap.py.tmpl"], {"ACCOUNT", "CONTAINER", "OUTPUT"}, coordinates)
    native = expand(sources["combined_run.py.tmpl"], {"ACCOUNT", "CONTAINER", "SOURCE"}, coordinates)
    result = {"__main__.py": main, "contract.py": contract, "bootstrap.py": bootstrap,
              "combined_run.py": native, "worker.zip": worker_archive(main, contract)}
    for name, data in result.items():
        check_bytes(name, data, pins)
    return result


def relative_parts(root, path):
    root, path = Path(root), Path(path)
    check(root.is_absolute() and root.resolve(strict=True) == root, "Invalid workspace directory.")
    check(".." not in path.parts, "Parent traversal is forbidden.")
    if path.is_absolute():
        check(path.is_relative_to(root), "Path is outside the workspace.")
        path = path.relative_to(root)
    check(bool(path.parts), "A file or nested directory is required.")
    return path.parts


@contextmanager
def parent_dir(root, path):
    parts = relative_parts(root, path)
    fd = os.open(root, DIR_FLAGS)
    try:
        for part in parts[:-1]:
            child = os.open(part, DIR_FLAGS, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd, parts[-1]
    finally:
        os.close(fd)


def read_private(root, path, *, limit=4096):
    with parent_dir(root, path) as (parent, name):
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
    with os.fdopen(fd, "rb") as handle:
        info = os.fstat(handle.fileno())
        check(stat.S_ISREG(info.st_mode) and info.st_size <= limit, "Invalid source file.")
        data = handle.read(limit + 1)
        check(len(data) == info.st_size and len(data) <= limit, "File size changed during verification.")
        return data


def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        check(key not in result, "Duplicate coordinate field.")
        result[key] = value
    return result


def rename_exclusive(parent, temporary, output):
    library = ctypes.CDLL(None, use_errno=True)
    if sys.platform.startswith("linux") and hasattr(library, "renameat2"):
        rename, flags = library.renameat2, 1  # Linux RENAME_NOREPLACE
    elif sys.platform == "darwin" and hasattr(library, "renameatx_np"):
        rename, flags = library.renameatx_np, 4  # Darwin RENAME_EXCL
    else:
        raise OSError("Exclusive directory publication is unavailable on this platform.")
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(parent, os.fsencode(temporary), parent, os.fsencode(output), flags) != 0:
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno))


def publish(root, output, artifacts):
    check(set(artifacts) == set(OUTPUTS) and all(isinstance(v, bytes) for v in artifacts.values()),
          "Unexpected materialized files.")
    with parent_dir(root, output) as (parent, name):
        temporary = ".focused-restore-" + secrets.token_hex(16)
        os.mkdir(temporary, 0o700, dir_fd=parent)
        tmpfd = None
        installed = False
        try:
            tmpfd = os.open(temporary, DIR_FLAGS, dir_fd=parent)
            for filename in OUTPUTS:
                fd = os.open(filename, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                             0o600, dir_fd=tmpfd)
                with os.fdopen(fd, "w+b") as stream:
                    stream.write(artifacts[filename])
                    stream.flush()
                    os.fsync(stream.fileno())
                    stream.seek(0)
                    check(stream.read() == artifacts[filename], "Restored file differs on readback.")
            os.fsync(tmpfd)
            rename_exclusive(parent, temporary, name)
            installed = True
            os.fsync(parent)
        finally:
            if tmpfd is not None:
                try:
                    if not installed:
                        for filename in OUTPUTS:
                            try:
                                os.unlink(filename, dir_fd=tmpfd)
                            except FileNotFoundError:
                                pass
                finally:
                    os.close(tmpfd)
            if not installed:
                os.rmdir(temporary, dir_fd=parent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coordinates", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify-only", action="store_true")
    mode.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = Path.cwd().resolve(strict=True)
    location = Path(__file__).resolve(strict=True).parent
    coordinates = json.loads(read_private(root, args.coordinates), object_pairs_hook=unique_pairs)
    sources = {n: read_private(location, n, limit=64 * 1024) for n in SOURCES}
    artifacts = assemble(sources, coordinates, PINS)
    if args.output is not None:
        publish(root, args.output, artifacts)
    print(json.dumps({name: sha(artifacts[name]) for name in OUTPUTS}, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, UnicodeError, ValueError):
        sys.exit("Focused worker restoration failed input, digest or filesystem verification.")
