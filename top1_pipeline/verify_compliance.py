"""Automated Rule-6c, anti-leakage, artifact safety, line-budget, and submission verifier."""

from __future__ import annotations

import argparse
import ast
import csv
import json
from pathlib import Path
import re
import sys

import pandas as pd
from utils.metric import SubmissionReader
from utils.models import InvoiceExtraction

from top1_pipeline.config import EXPECTED_TEST_ROW_COUNT, MAX_PYTHON_FILE_LINES

DOC_HEX_RE = re.compile(r"\bdoc-[0-9a-f]{8,}\b", re.IGNORECASE)
BIDI_RE = re.compile(r"[\u202a-\u202e\u2066-\u2069]")
DOTENV_ACCESS_RE = re.compile(r"(?:load_dotenv|dotenv_values|open\([^)]*\.env['\"])")
FORBIDDEN_WEIGHT_EXTS = frozenset(
    {".pt", ".pth", ".bin", ".pkl", ".pickle", ".ckpt", ".joblib", ".npy", ".npz", ".h5"}
)
FORBIDDEN_IMPORTS = frozenset(
    {
        "openai",
        "anthropic",
        "cohere",
        "mistralai",
        "groq",
        "together",
        "replicate",
        "vertexai",
        "litellm",
        "google.genai",
        "google.generativeai",
    }
)
SKIP_DIRS = frozenset({".git", "__pycache__", ".pytest_cache", ".venv", "venv", "node_modules"})


def _iter_files(roots: list[Path]) -> list[Path]:
    collected: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        if root.is_file():
            collected.append(root)
            continue
        for p in sorted(root.rglob("*")):
            if any(part in SKIP_DIRS for part in p.parts):
                continue
            if p.is_file():
                collected.append(p)
    return collected


def verify_source_and_artifacts(
    source_roots: list[Path],
    artifact_roots: list[Path] | None = None,
    *,
    enforce_line_limit_dirs: list[Path] | None = None,
) -> dict:
    violations: list[str] = []
    scanned_files = 0

    for path in _iter_files(source_roots):
        scanned_files += 1
        if path.suffix.lower() in FORBIDDEN_WEIGHT_EXTS:
            violations.append(f"GateB_ForbiddenBinary:{path}")
            continue
        if path.suffix.lower() not in {".py", ".json", ".toml", ".yaml", ".yml", ".md", ".sh"}:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        # Gate A: Zero doc-<hex> literals anywhere in code, tests, docstrings, comments, or configs
        m_doc = DOC_HEX_RE.search(text)
        if m_doc:
            violations.append(f"GateA_DocHexLeak:{path}:{m_doc.group(0)[:10]}...")
        # Gate D: Zero Trojan Source bidirectional control characters & zero .env reads
        if BIDI_RE.search(text):
            violations.append(f"GateD_TrojanBidiChar:{path}")
        if path.suffix == ".py" and path.name != "verify_compliance.py" and DOTENV_ACCESS_RE.search(text):
            violations.append(f"GateD_DotenvAccess:{path}")
        # Gate C: Zero closed-API imports via AST
        if path.suffix == ".py":
            try:
                tree = ast.parse(text, filename=str(path))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            if alias.name in FORBIDDEN_IMPORTS or alias.name.split(".")[0] in FORBIDDEN_IMPORTS:
                                violations.append(f"GateC_ForbiddenImport:{path}:{alias.name}")
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        mod = node.module
                        if mod in FORBIDDEN_IMPORTS or mod.split(".")[0] in FORBIDDEN_IMPORTS:
                            violations.append(f"GateC_ForbiddenImportFrom:{path}:{mod}")
            except SyntaxError as exc:
                violations.append(f"GateC_SyntaxError:{path}:{exc}")

    for ldir in enforce_line_limit_dirs or []:
        for py_file in _iter_files([ldir]):
            if py_file.suffix == ".py":
                n_lines = len(py_file.read_text(encoding="utf-8").splitlines())
                if n_lines >= MAX_PYTHON_FILE_LINES:
                    violations.append(f"LineBudgetExceeded:{py_file}:{n_lines}>={MAX_PYTHON_FILE_LINES}")

    safetensor_count = 0
    for apath in _iter_files(artifact_roots or []):
        if apath.suffix.lower() in FORBIDDEN_WEIGHT_EXTS:
            violations.append(f"GateB_ForbiddenArtifactWeight:{apath}")
        if apath.suffix.lower() == ".safetensors":
            safetensor_count += 1

    return {
        "passed": len(violations) == 0,
        "scanned_files": scanned_files,
        "safetensors_found": safetensor_count,
        "violations": violations,
    }


def verify_submission_file(
    submission_csv: Path, expected_rows: int = EXPECTED_TEST_ROW_COUNT
) -> dict:
    violations: list[str] = []
    if not submission_csv.is_file():
        return {"passed": False, "row_count": 0, "violations": [f"MissingSubmission:{submission_csv}"]}

    with submission_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        rows = list(reader)

    if header != ["id", "extraction", "disposition"]:
        violations.append(f"GateE_BadHeader:{header}")
    if len(rows) != expected_rows:
        violations.append(f"GateE_RowCount:{len(rows)}!={expected_rows}")

    seen_ids: set[str] = set()
    null_extractions = 0
    for idx, r in enumerate(rows):
        if len(r) != 3:
            violations.append(f"GateE_ColCount:row_{idx}")
            continue
        did, ext_str, disp = r
        if did in seen_ids:
            violations.append(f"GateE_DuplicateId:row_{idx}")
        seen_ids.add(did)
        if disp not in ("pay", "not_pay"):
            violations.append(f"GateE_BadDisposition:row_{idx}:{disp}")
        try:
            obj = json.loads(ext_str)
            InvoiceExtraction.model_validate(obj)
        except Exception as exc:
            null_extractions += 1
            violations.append(f"GateE_InvalidExtractionJson:row_{idx}:{type(exc).__name__}")

    if not violations:
        df = pd.read_csv(submission_csv)
        preds = SubmissionReader.read_predictions(df)
        none_cnt = sum(1 for p in preds if p.extraction is None)
        if none_cnt > 0:
            violations.append(f"GateE_SubmissionReaderNoneExtractions:{none_cnt}")

    return {
        "passed": len(violations) == 0,
        "row_count": len(rows),
        "null_extractions": null_extractions,
        "violations": violations,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", action="append", type=Path, required=True)
    parser.add_argument("--line-limit-dir", action="append", type=Path, default=[])
    parser.add_argument("--artifact-dir", action="append", type=Path, default=[])
    parser.add_argument("--submission-csv", type=Path, default=None)
    parser.add_argument("--expected-rows", type=int, default=EXPECTED_TEST_ROW_COUNT)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    src_res = verify_source_and_artifacts(
        args.source_dir,
        args.artifact_dir,
        enforce_line_limit_dirs=args.line_limit_dir,
    )
    sub_res = (
        verify_submission_file(args.submission_csv, expected_rows=args.expected_rows)
        if args.submission_csv
        else {"passed": True, "skipped": True, "violations": []}
    )
    report = {
        "overall_passed": bool(src_res["passed"] and sub_res["passed"]),
        "source_and_artifacts": src_res,
        "submission": sub_res,
    }
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if report["overall_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
