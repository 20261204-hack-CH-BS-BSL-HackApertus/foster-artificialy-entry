"""Parallel Managed-Identity Azure Blob Storage I/O for dataset, model snapshot, and artifacts."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import tarfile


def get_container_client():
    from azure.identity import ManagedIdentityCredential
    from azure.storage.blob import ContainerClient

    account = os.environ["STORAGE_ACCOUNT"]
    container = os.environ["BLOB_CONTAINER"]
    client_id = os.environ.get("AZURE_CLIENT_ID")
    cred = ManagedIdentityCredential(client_id=client_id) if client_id else ManagedIdentityCredential()
    return ContainerClient(f"https://{account}.blob.core.windows.net", container, credential=cred)


def download_and_extract_dataset_bundle(
    container_client,
    blob_name: str,
    dest_dir: Path,
) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    tar_path = dest_dir.parent / "dataset_bundle.tar.gz"
    if not (dest_dir / "train.csv").is_file():
        with tar_path.open("wb") as out:
            stream = container_client.download_blob(blob_name, max_concurrency=8)
            stream.readinto(out)
        with tarfile.open(tar_path, "r:gz") as tf:
            for member in tf.getmembers():
                target = (dest_dir / member.name).resolve()
                if not str(target).startswith(str(dest_dir.resolve())):
                    raise ValueError(f"Unsafe tar member path: {member.name}")
            tf.extractall(dest_dir)
        tar_path.unlink(missing_ok=True)

    if (dest_dir / "train.csv").is_file():
        return dest_dir
    for sub in dest_dir.iterdir():
        if sub.is_dir() and (sub / "train.csv").is_file():
            return sub
    raise FileNotFoundError(f"train.csv not found inside extracted bundle at {dest_dir}")


def download_model_snapshot_parallel(
    container_client,
    model_prefix: str,
    manifest_path: Path,
    model_dir: Path,
    *,
    workers: int = 8,
) -> Path:
    """Download pinned swiss-ai/Apertus-v1.5-8B snapshot files in parallel and verify sizes/hashes."""
    model_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files_spec: dict[str, dict] = manifest["files"]
    prefix = model_prefix.strip("/")

    def _fetch_one(item: tuple[str, dict]) -> str:
        fname, meta = item
        local_p = model_dir / fname
        expected_size = int(meta["size"])
        if local_p.is_file() and local_p.stat().st_size == expected_size:
            return fname
        tmp_p = model_dir / f"{fname}.part"
        with tmp_p.open("wb") as out:
            dl = container_client.download_blob(f"{prefix}/{fname}", max_concurrency=8)
            dl.readinto(out)
        if tmp_p.stat().st_size != expected_size:
            raise ValueError(f"Size mismatch on {fname}: {tmp_p.stat().st_size} != {expected_size}")
        h = hashlib.sha256()
        with tmp_p.open("rb") as f_in:
            for chunk in iter(lambda: f_in.read(4 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != meta["sha256"]:
            raise ValueError(f"SHA-256 mismatch on {fname}")
        tmp_p.replace(local_p)
        return fname

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [pool.submit(_fetch_one, it) for it in files_spec.items()]
        for fut in as_completed(futs):
            fut.result()
    return model_dir


def download_ocr_cache_if_present(
    container_client,
    remote_prefix: str,
    local_cache_dir: Path,
    *,
    workers: int = 16,
) -> int:
    local_cache_dir.mkdir(parents=True, exist_ok=True)
    prefix = remote_prefix.strip("/") + "/"
    blobs = [b.name for b in container_client.list_blobs(name_starts_with=prefix) if b.name.endswith(".json")]
    if not blobs:
        return 0

    def _dl(bname: str) -> None:
        rel = bname[len(prefix) :]
        if "/" in rel:
            return
        lp = local_cache_dir / rel
        if lp.is_file() and lp.stat().st_size > 32:
            return
        data = container_client.download_blob(bname).readall()
        lp.write_bytes(data)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(_dl, blobs))
    return len(blobs)


def upload_directory_parallel(
    container_client,
    local_dir: Path,
    remote_prefix: str,
    *,
    workers: int = 16,
) -> dict[str, dict]:
    prefix = remote_prefix.strip("/")
    files = [p for p in sorted(local_dir.rglob("*")) if p.is_file()]
    manifest_out: dict[str, dict] = {}

    def _up(path: Path) -> tuple[str, str, int]:
        rel = path.relative_to(local_dir).as_posix()
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        container_client.upload_blob(f"{prefix}/{rel}", raw, overwrite=True, max_concurrency=4)
        return rel, sha, len(raw)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for rel, sha, sz in pool.map(_up, files):
            manifest_out[rel] = {"sha256": sha, "size": sz}
    return manifest_out
