"""Rebuild and verify the enrolled eleven-case recovery worker, entirely offline."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import secrets
import stat
import sys
import types
from uuid import UUID
import zipfile


HERE = Path(__file__).resolve(strict=True).parent
PRIMARY = HERE.parent / "restore"
HELPER_SHA = "2596920e8c057ef7b56ed6ea0229668155f4773d15286d6a9768ffac39dc5a44"
SOURCE_PINS = {
    "native.py": "2801054bb23cbd5f1572bc31c8eb6061313b69451d52378211d5738b963055c8",
    "current.py.tmpl": "81133cf11eff26687feff334b45834df960cccaaea04f652a9b197bc3b6238f7",
    "bootstrap.py.tmpl": "5a661d6d32584e9f68827be52bbb1450a816e5e62062c6c4a9813420aa4640cd",
}
MEMBERS = ("__main__.py", "current.py", "tournament_contract.py", "tournament_worker.py")
ARTIFACT_PINS = {
    "__main__.py": SOURCE_PINS["native.py"],
    "current.py": "cd922eade2b1be83cf05d3dc6271f6b270101199c4adbd84a981c18a51116fac",
    "bootstrap.py": "750b4946f311022e9a3977636461235bdf9f86287ae3185f98d3245990f85c44",
    "tournament_contract.py": "593fff15ce5dc8e04d97adbbefdf7a904ff4575d8a66fc0b1119a7b69242ec4d",
    "tournament_worker.py": "2ab05f8b2ea42e670d48ce9462bbbeb5f8582dbdfa451d320802817202580e84",
}
PRIMARY_PLAN = "367a3f92600a29815baf8dcad6d01a9b68908b830a0a3dd3fb721e0f0ab09a08"
PRIMARY_RELEASE = "2d390d728ba099d4ba40208bb42d448f7ca63535ae76562f5ad954ebb2ebccbc"
PRIMARY_GRANT_SHA256 = "19b0e55384dc83742dec4511af72d297f36732c95e54be792f861203d3fbaebb"


def require(value, reason):
    if not value:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def primary_helper():
    helper_path = PRIMARY / "restore.py"
    require(not PRIMARY.is_symlink() and not helper_path.is_symlink(), "Unexpected helper path.")
    with helper_path.open("rb") as f:
        require(stat.S_ISREG(os.fstat(f.fileno()).st_mode), "Invalid restoration helper.")
        raw = f.read(65537)
    require(len(raw) <= 65536 and digest(raw) == HELPER_SHA, "Unverified primary restoration helper.")
    module = types.ModuleType("foster_pinned_primary_restore")
    module.__file__ = str(helper_path)
    # Execute only the locally shipped, pinned helper bytes already read above.
    exec(compile(raw, str(helper_path), "exec"), module.__dict__)
    return module


def validate_repair_coordinates(values, original_coordinates):
    require(type(values) is dict and set(values) == {"REPAIR", "PREDECESSOR", "OWNER"},
            "Unexpected repair coordinate fields.")
    for name in ("REPAIR", "PREDECESSOR"):
        value = values[name]
        require(type(value) is str and re.fullmatch(r"[0-9a-f-]{36}", value), "Invalid repair namespace.")
        parsed = UUID(value)
        require(parsed.version == 4 and str(parsed) == value, "Invalid repair namespace.")
    require(len({values["REPAIR"], values["PREDECESSOR"], original_coordinates["OUTPUT"],
                 original_coordinates["SOURCE"]}) == 4, "Namespaces must be distinct.")
    owner = values["OWNER"]
    require(type(owner) is str and len(owner) <= 128 and
            re.fullmatch(r"(?:/[A-Za-z0-9_-]+)+", owner), "Invalid historical operator role.")


def archive_bytes(members):
    require(type(members) is dict and set(members) == set(MEMBERS), "Wrong archive member inventory.")
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED) as bundle:
        for name in MEMBERS:
            raw = members[name]
            require(type(raw) is bytes and 0 < len(raw) <= 1 << 17, "Invalid archive member.")
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100400 << 16
            bundle.writestr(info, raw)
    return stream.getvalue()


def verified_artifacts(native, current, bootstrap, contract, worker, expected):
    members = dict(zip(MEMBERS, (native, current, contract, worker), strict=True))
    archive = archive_bytes(members)
    artifacts = {**members, "bootstrap.py": bootstrap, "worker.zip": archive}
    require(type(expected) is dict and set(expected) == set(artifacts) and
            all(type(raw) is bytes and digest(raw) == expected[name] for name, raw in artifacts.items()),
            "Recovery artifact digest mismatch.")
    return archive


def verify_scope(shard, count, shards, retained, missing):
    require(all(type(value) is int for value in (shard, count, shards)) and
            (shard, count, shards) == (12, 208, 18), "Unexpected recovery allocation.")
    require(type(retained) is list and not retained and type(missing) is list and
            all(type(ordinal) is int for ordinal in missing) and missing == list(range(shard, count, shards)),
            "Expected zero retained and eleven missing in original allocation order.")


def verify_plan(raw, expected, helper):
    require(type(expected) is str and digest(raw) == expected, "Private plan digest mismatch.")
    plan = json.loads(raw, object_pairs_hook=helper.unique_pairs)
    canonical = json.dumps(plan, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    require(type(plan) is dict and canonical == raw and type(plan.get("version")) is int and plan["version"] == 1 and
            plan.get("plan_sha256") == PRIMARY_PLAN and plan.get("release_sha256") == PRIMARY_RELEASE and
            plan.get("authorization_sha256") == PRIMARY_GRANT_SHA256 and plan.get("phase") == "focused_zero_repair" and
            plan.get("mode") == "native_zero_shard", "Unexpected private recovery plan identity.")
    verify_scope(plan.get("shard"), 208, 18, plan.get("retained"), plan.get("missing"))


def publish_archive(helper, workspace, destination, archive):
    with helper.parent_dir(workspace, destination) as (parent, name):
        intermediate = ".recovery-archive-" + secrets.token_hex(16)
        fd = os.open(intermediate, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=parent)
        try:
            with os.fdopen(fd, "w+b") as f:
                f.write(archive)
                f.flush()
                os.fsync(f.fileno())
                f.seek(0)
                require(f.read() == archive, "Archive readback mismatch.")
            os.link(intermediate, name, src_dir_fd=parent, dst_dir_fd=parent, follow_symlinks=False)
            os.fsync(parent)
        finally:
            os.unlink(intermediate, dir_fd=parent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coordinates", required=True, type=Path)
    parser.add_argument("--repair-coordinates", required=True, type=Path)
    parser.add_argument("--worker-sha256", required=True, help="Digest from the authenticated repair registration.")
    parser.add_argument("--repair-plan", type=Path)
    parser.add_argument("--repair-plan-sha256")
    parser.add_argument("--recorded-archive", type=Path)
    parser.add_argument("--output-archive", type=Path)
    args = parser.parse_args()
    require(re.fullmatch(r"[0-9a-f]{64}", args.worker_sha256), "Invalid registered archive digest.")
    require((args.repair_plan is None) == (args.repair_plan_sha256 is None), "Supply the plan and its digest together.")
    helper = primary_helper()
    workspace = Path.cwd().resolve(strict=True)
    original = json.loads(helper.read_private(workspace, args.coordinates), object_pairs_hook=helper.unique_pairs)
    primary_sources = {name: helper.read_private(PRIMARY, name, limit=65536) for name in helper.SOURCES}
    restored = helper.assemble(primary_sources, original, helper.PINS)
    repair = json.loads(helper.read_private(workspace, args.repair_coordinates), object_pairs_hook=helper.unique_pairs)
    validate_repair_coordinates(repair, original)
    coordinates = {**original, **repair, "PRIMARY_GRANT_SHA256": PRIMARY_GRANT_SHA256}
    sources = {name: helper.read_private(HERE, name, limit=65536) for name in SOURCE_PINS}
    for name, raw in sources.items():
        helper.check_bytes(name, raw, SOURCE_PINS)
    current = helper.expand(sources["current.py.tmpl"], {"REPAIR", "PREDECESSOR", "OWNER", "JOB_NAME", "PRIMARY_GRANT_SHA256"}, coordinates)
    bootstrap = helper.expand(sources["bootstrap.py.tmpl"], {"ACCOUNT", "CONTAINER", "REPAIR", "OWNER"}, coordinates)
    pins = {**ARTIFACT_PINS, "worker.zip": args.worker_sha256}
    archive = verified_artifacts(sources["native.py"], current, bootstrap, restored["contract.py"],
                                 restored["__main__.py"], pins)
    if args.repair_plan is not None:
        verify_plan(helper.read_private(workspace, args.repair_plan, limit=1 << 17), args.repair_plan_sha256, helper)
    if args.recorded_archive is not None:
        require(helper.read_private(workspace, args.recorded_archive, limit=1 << 18) == archive,
                "Recorded archive bytes differ.")
    if args.output_archive is not None:
        publish_archive(helper, workspace, args.output_archive, archive)
    print(json.dumps({"artifacts": pins, "worker_bytes": len(archive), "repair_plan_scope_sha256": args.repair_plan_sha256,
                      "recorded_archive_compared": args.recorded_archive is not None}, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, TypeError, UnicodeError, ValueError):
        sys.exit("Recovery worker verification failed its coordinate, source, scope, archive or path checks.")
