"""Restore the five byte-exact focused inference sources into a new private directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess


HERE = Path(__file__).resolve().parent
SOURCE = "f8868980172fea3867c943e221a28251f713bca2a648516bcfdd2340e2eac05f"
IMAGE = "sha256:cff8889fef6986a96ed040b6efafd3baf8fcd5f6d63573221637d98e25c4b85c"
FILES = {"adjudicate.py", "combined_run.py", "geometry_roles.py",
         "printed_candidates.py", "render_export.py"}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def checked_path(root, value):
    path = value.resolve()
    if not path.is_relative_to(root):
        raise ValueError("path must stay inside the current workspace")
    return path


def read_source(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 256 * 1024:
        raise ValueError("missing or invalid source file")
    return path.read_bytes()


def mounted_source(image):
    if not re.fullmatch(r"[a-z0-9][a-z0-9./_:-]*@" + re.escape(IMAGE), image):
        raise ValueError("expected the digest-pinned focused image")
    return subprocess.run(
        ["docker", "run", "--rm", "--pull=never", "--platform=linux/amd64", "--network=none",
         "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
         "--entrypoint=/bin/cat", image, "/opt/combined/combined_run.py"],
        check=True, stdout=subprocess.PIPE, timeout=90,
    ).stdout


def materialize(root, output, runner):
    inventory = json.loads((HERE / "source-inventory.json").read_bytes())
    files = inventory["files"]
    if (set(files) != FILES or inventory["version"] != 1 or inventory["image_digest"] != IMAGE
            or inventory["source_sha256"] != SOURCE
            or digest(json.dumps(files, separators=(",", ":"), sort_keys=True).encode()) != SOURCE):
        raise ValueError("source inventory differs from the measured runtime")
    payload = {name: read_source(HERE / "evidence" / name)
               for name in sorted(FILES - {"combined_run.py"})}
    payload["combined_run.py"] = runner
    if any(digest(raw) != files[name] for name, raw in payload.items()):
        raise ValueError("source bytes differ from the measured runtime")
    destination = checked_path(root, output)
    if output.is_symlink() or destination.exists() or not destination.parent.is_dir():
        raise ValueError("choose a new destination in an existing private parent")
    destination.mkdir(mode=0o700)
    written = []
    try:
        for name, raw in sorted(payload.items()):
            path = destination / name
            with path.open("xb") as stream:
                written.append(path)
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            if digest(read_source(path)) != files[name]:
                raise ValueError("output source hash mismatch")
    except BaseException:
        for path in written:
            path.unlink(missing_ok=True)
        destination.rmdir()
        raise
    return SOURCE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", help="locally present image identified by its full repository and digest")
    source.add_argument("--runner-file", type=Path, help="private archived copy of combined_run.py")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    root = Path.cwd().resolve(strict=True)
    if args.runner_file is None:
        runner = mounted_source(args.image)
    else:
        if args.runner_file.is_symlink():
            parser.error("runner must be a regular file")
        runner = read_source(checked_path(root, args.runner_file))
    print(materialize(root, args.output, runner))


if __name__ == "__main__":
    main()
