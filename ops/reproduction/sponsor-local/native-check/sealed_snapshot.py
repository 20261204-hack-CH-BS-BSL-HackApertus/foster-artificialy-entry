"""Open the measured Azure worker's six kernel-locked shards with the frozen native pipeline."""
from contextlib import contextmanager
import fcntl
from functools import partial
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
from threading import Thread


SEALS = fcntl.F_SEAL_WRITE | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_SEAL
MANIFEST_SHA = "267c7c5bc55ea0b30c6f2148bf0a8c172143524ee112d8cec6fa9ebbb59705e4"
FOCUSED_SHA = "9c83f9f3dd321fd47e358fd1a6747315f456e291f0bfd6e774b94a3c39302336"


def sealed_shard(path):
    """Accept only this process's named, immutable regular memfd and its decimal descriptor."""
    target = os.readlink(path)
    match = re.fullmatch(r"/proc/self/fd/([1-9][0-9]*)", target)
    if not match or not path.name.endswith(".safetensors"):
        raise ValueError("Unexpected checkpoint backing path.")
    fd = int(match.group(1))
    st = os.fstat(fd)
    if (fd < 3 or not stat.S_ISREG(st.st_mode) or st.st_nlink != 0
            or os.readlink(target) != "/memfd:" + path.name + " (deleted)"
            or fcntl.fcntl(fd, fcntl.F_GET_SEALS) & SEALS != SEALS):
        raise ValueError("Expected an immutable named weight shard.")
    return st.st_dev, st.st_ino


def verify_backing(snapshot, manifest, focused_file):
    if (sha256(Path(manifest).read_bytes()).hexdigest() != MANIFEST_SHA
            or sha256(Path(focused_file).read_bytes()).hexdigest() != FOCUSED_SHA):
        raise ValueError("Unexpected native source or manifest.")
    files = json.loads(Path(manifest).read_bytes())["files"]
    if snapshot.is_symlink() or {p.name for p in snapshot.iterdir()} != set(files) or len(files) != 14:
        raise ValueError("Unexpected checkpoint inventory.")
    inodes = set()
    for name, expected in files.items():
        item = snapshot / name
        if name.endswith(".safetensors"):
            inodes.add(sealed_shard(item))
        elif item.is_symlink() or not item.is_file():
            raise ValueError("Expected a regular model configuration file.")
        if item.stat().st_size != expected["size"]:
            raise ValueError("Unexpected checkpoint file size.")
    if len(inodes) != 6:
        raise ValueError("Expected six distinct sealed weight shards.")


@contextmanager
def open_predictor(snapshot):
    import focused

    snapshot = Path(snapshot)
    verify_backing(snapshot, focused.SELFHOST / "checkpoint.json", focused.__file__)
    production, first_predict, selector = focused.load_pipeline()
    # The frozen model verifies every file's size and SHA-256 again on this backing.
    native = production.NativeModel(snapshot, already_verified=False)
    if any(native.metadata.get(key) != value for key, value in focused.PROFILE.items()):
        raise ValueError("The loaded model differs from the published T4 profile.")
    with production.make_batch_server(native) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = production.BatchApertus(server, production.MODEL_ID)
            first = production.RecoveringApertus(client, native, field_selector=selector)
            adjudicator = production.RecoveringApertus(client, native)
            yield partial(focused.predict_document, production, first_predict, first, adjudicator)
        finally:
            if not server.request_gate.poisoned:
                server.shutdown()
                thread.join()
