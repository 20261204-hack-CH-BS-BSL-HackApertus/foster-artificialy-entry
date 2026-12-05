"""Synthetic checks for the offline recovery archive restorer."""

import hashlib
import importlib.util
import io
from pathlib import Path
import unittest
from uuid import UUID
import zipfile


spec = importlib.util.spec_from_file_location("restore_zero", Path(__file__).with_name("restore_zero.py"))
restore = importlib.util.module_from_spec(spec)
spec.loader.exec_module(restore)

MEMBERS = ("__main__.py", "current.py", "tournament_contract.py", "tournament_worker.py")
MISSING = list(range(12, 208, 18))


def synthetic_members():
    return {name: ("# fixture " + name + "\n").encode("ascii") for name in MEMBERS}


def fixture_coordinates():
    ids = [str(UUID(int=number, version=4)) for number in range(1, 5)]
    original = {"SOURCE": ids[0], "OUTPUT": ids[1], "ACCOUNT": "fixtureaccount",
                "CONTAINER": "fixtures", "REGISTRY": "fixture.azurecr.io", "JOB_NAME": "fixture-job"}
    return original, {"REPAIR": ids[2], "PREDECESSOR": ids[3], "OWNER": "/fixture/operator"}


class RestoreZeroTests(unittest.TestCase):
    def test_archive_uses_canonical_member_order_and_header(self):
        members = synthetic_members()
        encoded = restore.archive_bytes(dict(reversed(list(members.items()))))
        self.assertEqual(encoded, restore.archive_bytes(members))
        with zipfile.ZipFile(io.BytesIO(encoded)) as bundle:
            self.assertEqual(bundle.namelist(), list(MEMBERS))
            self.assertEqual(bundle.comment, b"")
            for info in bundle.infolist():
                self.assertEqual(info.date_time, (1980, 1, 1, 0, 0, 0))
                self.assertEqual((info.create_system, info.external_attr), (3, 0o100400 << 16))
                self.assertEqual((info.flag_bits, info.compress_type), (0, zipfile.ZIP_STORED))
                self.assertEqual((info.extra, info.comment), (b"", b""))
                self.assertEqual(bundle.read(info), members[info.filename])

    def test_archive_requires_all_and_only_expected_members(self):
        complete = synthetic_members()
        for altered in (dict(list(complete.items())[1:]), {**complete, "unexpected.py": b"# extra"}):
            with self.subTest(keys=list(altered)), self.assertRaises(ValueError):
                restore.archive_bytes(altered)

    def test_artifact_hashes_bind_all_source_bytes_and_archive(self):
        members = synthetic_members()
        bootstrap = b"# synthetic launcher\n"
        archive = restore.archive_bytes(members)
        outputs = {**members, "bootstrap.py": bootstrap, "worker.zip": archive}
        expected = {name: hashlib.sha256(raw).hexdigest() for name, raw in outputs.items()}
        args = (members[MEMBERS[0]], members[MEMBERS[1]], bootstrap, members[MEMBERS[2]], members[MEMBERS[3]])
        self.assertEqual(restore.verified_artifacts(*args, expected), archive)
        for name in outputs:
            with self.subTest(name=name), self.assertRaises(ValueError):
                restore.verified_artifacts(*args, {**expected, name: hashlib.sha256(b"other").hexdigest()})
        with self.assertRaises(ValueError):
            restore.verified_artifacts(args[0] + b"# changed", *args[1:], expected)

    def test_scope_requires_exact_integer_allocation_and_order(self):
        restore.verify_scope(12, 208, 18, [], MISSING)
        bad_scopes = [
            (13, 208, 18, [], MISSING), (12, 207, 18, [], MISSING), (12, 208, 17, [], MISSING),
            (12.0, 208, 18, [], MISSING), (12, 208, True, [], MISSING),
            (12, 208, 18, [12], MISSING[1:]), (12, 208, 18, [], MISSING[::-1]),
            (12, 208, 18, [], MISSING[:-1]), (12, 208, 18, [], [12.0, *MISSING[1:]]),
            (12, 208, 18, [], [False, *MISSING[1:]])
        ]
        for scope in bad_scopes:
            with self.subTest(scope=scope), self.assertRaises(ValueError):
                restore.verify_scope(*scope)

    def test_recovery_coordinates_are_distinct_canonical_and_bounded(self):
        original, repair = fixture_coordinates()
        restore.validate_repair_coordinates(repair, original)
        bad_coordinates = [
            {"REPAIR": original["SOURCE"]}, {"PREDECESSOR": original["OUTPUT"]},
            {"REPAIR": repair["PREDECESSOR"]}, {"REPAIR": "invalid"},
            {"PREDECESSOR": str(UUID(int=10, version=1))},
            {"OWNER": "/fixture/\noperator"}, {"OWNER": "/" + "a" * 150},
            {"EXTRA": "unused"}
        ]
        for change in bad_coordinates:
            with self.subTest(change=change), self.assertRaises(ValueError):
                restore.validate_repair_coordinates({**repair, **change}, original)


if __name__ == "__main__":
    unittest.main()
