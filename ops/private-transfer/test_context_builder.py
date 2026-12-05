from pathlib import Path
import tempfile
import unittest

import context_builder


class ContextBuilderTests(unittest.TestCase):
    def setUp(self):
        self.temporary = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(self.temporary)
        self.source = self.root / "source"
        self.source.mkdir()
        (self.source / "operator.py").write_text("print('fictional fixture')\n")

    def destination(self, name):
        return (self.root / name).resolve()

    def test_positive_allowlist_copies_only_named_source(self):
        (self.source / "unlisted.txt").write_text("fictional private basename.pdf")
        receipt = context_builder.build_context(
            self.source, self.destination("context"), ["operator.py"]
        )
        self.assertEqual(receipt["file_count"], 1)
        self.assertFalse((self.root / "context" / "unlisted.txt").exists())

    def test_private_extension_is_rejected_before_copy(self):
        (self.source / "fixture.private.pem").write_text("fictional")
        with self.assertRaisesRegex(ValueError, "private_extension_rejected"):
            context_builder.build_context(
                self.source, self.destination("context"), ["fixture.private.pem"]
            )
        self.assertFalse((self.root / "context").exists())

    def test_private_key_header_is_rejected_before_copy(self):
        header = "-----BEGIN " + "PRIVATE KEY-----"
        (self.source / "fixture.txt").write_text(
            f"{header}\nfictional\n"
        )
        with self.assertRaisesRegex(ValueError, "private_key_content_rejected"):
            context_builder.build_context(
                self.source, self.destination("context"), ["fixture.txt"]
            )
        self.assertFalse((self.root / "context").exists())

    def test_symlink_is_rejected_before_copy(self):
        (self.source / "linked.py").symlink_to(self.source / "operator.py")
        with self.assertRaisesRegex(ValueError, "context_member_not_regular"):
            context_builder.build_context(
                self.source, self.destination("context"), ["linked.py"]
            )
        self.assertFalse((self.root / "context").exists())


if __name__ == "__main__":
    unittest.main()
