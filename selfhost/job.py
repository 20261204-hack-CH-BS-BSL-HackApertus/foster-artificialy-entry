"""Fetch and verify the frozen model files for a private batch."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os


class InvalidInput(ValueError):
    """Fixed-scope input or provenance failure suitable for operator diagnostics."""


def read_small(blob, maximum):
    size = blob.get_blob_properties().size
    if not 0 < size <= maximum:
        raise InvalidInput("invalid_blob_size")
    raw = blob.download_blob(offset=0, length=maximum + 1).readall()
    if len(raw) != size:
        raise InvalidInput("blob_changed")
    return raw


def verify_manifest(marker, checkpoint):
    if (marker.get("schema_version") != 1 or marker.get("repo_id") != checkpoint["repository"]
            or marker.get("revision") != checkpoint["revision"]):
        raise InvalidInput("snapshot_identity_mismatch")
    files = marker.get("files")
    if not isinstance(files, list):
        raise InvalidInput("invalid_snapshot_inventory")
    remote = {item["path"]: {"size": item["size"], "sha256": item["sha256"]} for item in files}
    if len(remote) != len(files) or any(remote.get(n) != spec for n, spec in checkpoint["files"].items()):
        raise InvalidInput("snapshot_fingerprint_mismatch")


def fetch_snapshot(container, prefix, checkpoint, directory, cleanup):
    marker_blob = container.get_blob_client(prefix + "/snapshot-manifest.json")
    verify_manifest(json.loads(read_small(marker_blob, 131072)), checkpoint)
    paths = {}
    for name in checkpoint["files"]:
        path = directory / name
        if name.endswith(".safetensors"):
            # ACA's writable disk is smaller than the checkpoint. Anonymous
            # memory-backed files support the standard safetensors mmap reader.
            fd = os.memfd_create(name, os.MFD_CLOEXEC)
            cleanup.callback(os.close, fd)
            path.symlink_to(f"/proc/self/fd/{fd}")
        paths[name] = path

    def fetch(name):
        info = checkpoint["files"][name]
        blob = container.get_blob_client(f"{prefix}/{name}")
        digest = hashlib.sha256()
        count = 0
        with paths[name].open("wb") as stream:
            for chunk in blob.download_blob(offset=0, length=info["size"] + 1).chunks():
                count += len(chunk)
                if count > info["size"]:
                    raise InvalidInput("snapshot_size_mismatch")
                stream.write(chunk)
                digest.update(chunk)
        if count != info["size"] or digest.hexdigest() != info["sha256"]:
            raise InvalidInput("snapshot_content_mismatch")
        print(f"checked {name} ({count} bytes)", flush=True)

    # Start the largest files first and cap simultaneous downloads in host RAM.
    ordered = sorted(paths, key=lambda name: checkpoint["files"][name]["size"], reverse=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for _ in pool.map(fetch, ordered):
            pass
