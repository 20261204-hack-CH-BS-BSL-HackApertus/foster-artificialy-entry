"""Exercise the source fingerprint verifier with an in-memory prompt substitution."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve(strict=True).parent))
import verify


class PromptTests(unittest.TestCase):
    def test_exact_sources_and_optional_image(self):
        result = verify.verify(ARGS.entry_root, ARGS.oci_root, ARGS.git_history)
        self.assertEqual(result["source_files_verified"], 15)
        self.assertEqual(result["static_system_messages"], 7)
        self.assertEqual(result["model_config_sha256"],
                         "e76f89f7fbca1b0bc2ef612c7ac779fe3133ad6294d8d34873bd48d3c76b0558")
        self.assertEqual(result["baseline_producer_revisions_in_original_seal"], 7)
        self.assertEqual(result["oci_source_files_verified"], 19 if ARGS.oci_root is not None else 0)
        self.assertEqual(result["historical_git_files_verified"], 2 if ARGS.git_history else 0)

    def test_tampered_disposition_wording_is_detected(self):
        root = ARGS.entry_root.resolve(strict=True)
        lock = verify.expected()
        names = ("offline/adapter.py", "worker/recovery.py", "worker/date_review.py", verify.FOCUS)
        files = {name: verify.read(root, name) for name in names}
        self.assertEqual(verify.prompt_hashes(files), lock["system_sha256"])
        name = "offline/adapter.py"
        old = b"Classify the proposed payment"
        self.assertEqual(files[name].count(old), 1)
        files[name] = files[name].replace(old, b"Review the proposed payment")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            verify.checked(files[name], lock["entry_file_sha256"][name], name)
        changed = verify.prompt_hashes(files)
        self.assertEqual([k for k in changed if changed[k] != lock["system_sha256"][k]], ["final_disposition"])
        self.assertNotEqual(verify.digest(verify.canonical(changed)), lock["system_map_sha256"])


if __name__ == "__main__":
    ARGS = verify.arguments()
    unittest.main(argv=[sys.argv[0]], verbosity=2)
