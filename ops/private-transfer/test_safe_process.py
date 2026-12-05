"""Regression checks for process-level operator privacy."""
from __future__ import annotations

import contextlib
import io
from pathlib import Path
import sys
import unittest

from safe_process import SAFE_STATUSES, run_quiet


CANARY = "synthetic-confidential-invoice-000123.pdf"


class SafeProcessTests(unittest.TestCase):
    def invoke(self, code: str, *, timeout: int = 5):
        captured_out, captured_error = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(captured_out), contextlib.redirect_stderr(captured_error):
            result = run_quiet(
                [sys.executable, "-c", code],
                phase="private_transfer",
                timeout_seconds=timeout,
                cwd=Path.cwd(),
            )
        self.assertNotIn(CANARY, captured_out.getvalue())
        self.assertNotIn(CANARY, captured_error.getvalue())
        self.assertEqual(set(result.public()), {"phase", "status", "exit_code"})
        self.assertIn(result.status, SAFE_STATUSES)
        return result

    def test_success_suppresses_both_streams(self):
        result = self.invoke(
            "import sys; print(%r); print(%r, file=sys.stderr)" % (CANARY, CANARY)
        )
        self.assertEqual(result.public(), {"phase": "private_transfer", "status": "succeeded", "exit_code": 0})

    def test_failure_suppresses_both_streams(self):
        result = self.invoke(
            "import sys; print(%r); print(%r, file=sys.stderr); raise SystemExit(19)" % (CANARY, CANARY)
        )
        self.assertEqual(result.public(), {"phase": "private_transfer", "status": "failed", "exit_code": 19})

    def test_timeout_suppresses_partial_streams(self):
        result = self.invoke(
            "import sys,time; print(%r); print(%r, file=sys.stderr); time.sleep(3)" % (CANARY, CANARY),
            timeout=1,
        )
        self.assertEqual(result.public(), {"phase": "private_transfer", "status": "timed_out", "exit_code": None})

    def test_invalid_phase_is_rejected_without_command_execution(self):
        with self.assertRaisesRegex(ValueError, "invalid_safe_phase"):
            run_quiet([sys.executable, "-c", "raise SystemExit(0)"], phase="bad/path", timeout_seconds=1)


if __name__ == "__main__":
    unittest.main()
