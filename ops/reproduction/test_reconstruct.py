"""Synthetic regression checks for the archived-checkpoint, case-map and CSV spelling."""
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reconstruct as replay


class TestReconstruction(unittest.TestCase):
    def test_utf8_escape_lf_and_persisted_object_key_order(self):
        row = {"id": "fixture", "extraction": {"z": "é", "a": "hello, world", "n": 1.0}, "disposition": "pay"}
        raw, digest = replay.projection(row)
        expected = 'fixture,"{""z"":""é"",""a"":""hello, world"",""n"":1.0}",pay\n'.encode()
        self.assertEqual(raw, expected)
        self.assertEqual(digest["csv_record_utf8_lf_sha256"], hashlib.sha256(expected).hexdigest())
        ordered = dict(row, extraction=dict(reversed(row["extraction"].items())))
        self.assertNotEqual(replay.projection(ordered), (raw, digest))

    def test_ambiguous_and_nonfinite_returned_json_rejected(self):
        for raw in (b'{"v":1,"v":2}', b'{"v":NaN}'):
            with self.subTest(raw=raw), self.assertRaises(replay.AuditError):
                replay.parse(raw)

    def test_content_address_checks_bytes_and_digest_spelling(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as scratch:
            root = Path(scratch)
            (root / "objects").mkdir()
            expected = replay.sha(b"correct")
            (root / "objects" / expected).write_bytes(b"modified")
            for value in (expected, "../objects", expected.upper()):
                with self.subTest(value=value), self.assertRaises(replay.AuditError):
                    replay.source_object(root, root, value)

    def test_immutable_writes_and_symlink_escape(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as scratch:
            root = Path(scratch)
            out = root / "out.csv"
            replay.store_once(root, out, b"a")
            replay.store_once(root, out, b"a")
            with self.assertRaises(replay.AuditError):
                replay.store_once(root, out, b"b")
            (root / "escape").symlink_to(root.parent, target_is_directory=True)
            with self.assertRaises(replay.AuditError):
                replay.scoped(root, root / "escape/new.csv")


if __name__ == "__main__":
    unittest.main()
