"""Detect a changed physical output even if its original, sealed row records still match."""
from contextlib import redirect_stdout
import io
import os
import unittest
from unittest.mock import patch

import replay_focused as replay
import test_pipeline as fixtures


class PhysicalCsv(unittest.TestCase):
    def test_complete_run_detects_tampered_missing_or_substituted_physical_csv(self):
        case = fixtures.ReplayPipeline("test_full_synthetic_pipeline")
        self.addCleanup(case.doCleanups)
        case.setUp()
        case.args.position = []
        with patch.object(case.native, "predict_one", fixtures.lightweight_prediction):
            stats = replay.run(case.args)
        folder, receipt, compared = case.reread(stats)
        self.assertTrue(compared["whole_csv_exact"])
        output = folder / "replayed.csv"
        same_bytes = output.read_bytes()
        self.assertEqual(receipt["replayed_csv_sha256"], replay.audit.sha(same_bytes))
        self.assertEqual(same_bytes, case.reference.read_bytes())

        output.chmod(0o600)
        output.write_bytes(same_bytes.replace(b",pay\n", b",not_pay\n", 1))
        self.assertNotEqual(output.read_bytes(), same_bytes)
        with redirect_stdout(io.StringIO()), self.assertRaises((OSError, ValueError)):
            replay.compare(case.args)

        output.unlink()
        with redirect_stdout(io.StringIO()), self.assertRaises((OSError, ValueError)):
            replay.compare(case.args)

        # Resolving a symbolic link to identical bytes must not count as verifying the
        # regular artifact in the original mount.
        os.symlink(case.reference, output)
        with redirect_stdout(io.StringIO()), self.assertRaises((OSError, ValueError)):
            replay.compare(case.args)


if __name__ == "__main__":
    unittest.main()
