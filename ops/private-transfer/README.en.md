# Private transfer process guard

`safe_process.py` runs a cloud command with standard input disabled and both output streams redirected before the process starts. The caller receives only a validated phase, a fixed status, and a numeric exit code.

Use `run_quiet` at the outer operator boundary for commands whose progress or error output may contain private object names, local paths, remote response bodies, or record identifiers.

```python
from pathlib import Path

from safe_process import run_quiet


result = run_quiet(
    ["cloud-cli", "upload", "--source", "private-input"],
    phase="private_transfer",
    timeout_seconds=900,
    cwd=Path.cwd(),
)
print(result.public())
```

Do not place a credential, private identifier, path, or command argument in `phase`. Treat `failed`, `timed_out`, and `unavailable` as terminal sanitized results. Diagnose a failed private operation inside its protected execution environment.

Run the fictional regression suite from this directory with `python -m unittest -q test_safe_process.py`. The suite places an invented PDF basename in standard output and standard error for successful, failed, and timed-out processes and confirms that it never reaches the caller.
