"""Wave 1 fast Sovereign Keera runner: Hybrid OCR + 28 repairs + 14 vetoes -> val score + submission.csv."""

from __future__ import annotations

import json
import os
from pathlib import Path
from time import perf_counter

import pandas as pd

from top1_pipeline.azure_blob_io import (
    download_and_extract_dataset_bundle,
    download_ocr_cache_if_present,
    get_container_client,
    upload_directory_parallel,
)
from top1_pipeline.config import EXPECTED_TEST_ROW_COUNT, Top1Config
from top1_pipeline.export import (
    evaluate_predictions_official,
    export_submission_csv,
    results_to_submission_df,
    summarize_aggregate_field_errors,
)
from top1_pipeline.repairs import VendorLookupHint
from top1_pipeline.runner import run_batch_keera_gateway
from top1_pipeline.second_look import process_pdf_batch
from top1_pipeline.splits import build_vendor_grouped_folds
from top1_pipeline.verify_compliance import verify_source_and_artifacts, verify_submission_file
from top1_pipeline.veto_engine import ElsinoreReadOnlyStore


def main() -> None:
    t0 = perf_counter()
    work_root = Path(os.environ.get("FOSTER_WORK_DIR", "/tmp/foster_wave1"))
    work_root.mkdir(parents=True, exist_ok=True)
    bundle_blob = os.environ.get(
        "FOSTER_DATASET_BLOB", "foster-top1-20261205/dataset_bundle.tar.gz"
    )
    ocr_cache_prefix = os.environ.get(
        "FOSTER_OCR_CACHE_PREFIX", "foster-top1-20261205/ocr_cache"
    )
    out_prefix = os.environ.get("FOSTER_OUT_PREFIX", "foster-top1-20261205/wave1")

    container = get_container_client()
    dataset_dir = download_and_extract_dataset_bundle(
        container, bundle_blob, work_root / "dataset"
    )
    print(f"[wave1] Dataset extracted at {dataset_dir} in {perf_counter() - t0:.1f}s", flush=True)

    cfg = Top1Config.from_env(dataset_dir, work_root, work_root / "unused_model")
    if not cfg.keera_base_url:
        raise RuntimeError("Wave 1 requires KEERA_BASE_URL / APERTUS_API_BASE_URL.")

    sqlite_path = dataset_dir / "elsinore.sqlite"
    store = ElsinoreReadOnlyStore(sqlite_path)
    vendor_hint = VendorLookupHint(sqlite_path)

    train_df = pd.read_csv(dataset_dir / "train.csv")
    splits_df = build_vendor_grouped_folds(train_df, store, n_splits=5, seed=2026)
    val_df = splits_df[splits_df["split_role"] == "val"].reset_index(drop=True)
    val_ids = [str(x) for x in val_df["id"].tolist()]

    tmpl_csv = dataset_dir / "submission.csv"
    if tmpl_csv.is_file():
        test_ids = [str(x) for x in pd.read_csv(tmpl_csv)["id"].tolist()]
    else:
        test_ids = [p.stem for p in sorted((dataset_dir / "test").glob("*.pdf"))]
    if len(test_ids) != EXPECTED_TEST_ROW_COUNT:
        raise RuntimeError(f"Expected {EXPECTED_TEST_ROW_COUNT} test IDs, found {len(test_ids)}")
    test_pdfs = [dataset_dir / "test" / f"{did}.pdf" for did in test_ids]

    ocr_cache_dir = work_root / "ocr_cache"
    pulled = download_ocr_cache_if_present(container, ocr_cache_prefix, ocr_cache_dir)
    print(f"[wave1] Pulled {pulled} pre-existing OCR cache files; test_count={len(test_ids)}", flush=True)

    t_ocr_test = perf_counter()
    test_bundles = process_pdf_batch(
        [(p.stem, p) for p in test_pdfs], ocr_cache_dir, workers=cfg.ocr_workers, dpi=cfg.render_dpi
    )
    print(f"[wave1] Perceived {len(test_bundles)} test PDFs in {perf_counter() - t_ocr_test:.1f}s", flush=True)

    keera_threads = int(os.environ.get("FOSTER_KEERA_THREADS", "48"))
    t_test = perf_counter()
    test_results = run_batch_keera_gateway(
        test_ids, test_bundles, store, vendor_hint, cfg, workers=keera_threads
    )
    out_dir = work_root / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    sub_csv = out_dir / "submission.csv"
    audit_jsonl = out_dir / "audit_trail.jsonl"
    sub_sha256 = export_submission_csv(test_results, test_ids, sub_csv, audit_jsonl=audit_jsonl)
    print(
        f"[wave1] Test ({len(test_ids)} docs) finished in {perf_counter() - t_test:.1f}s, "
        f"submission_sha256={sub_sha256}",
        flush=True,
    )

    pkg_root = Path(__file__).resolve().parent
    comp_src = verify_source_and_artifacts([pkg_root], enforce_line_limit_dirs=[pkg_root])
    comp_sub = verify_submission_file(sub_csv, expected_rows=EXPECTED_TEST_ROW_COUNT)
    if not (comp_src["passed"] and comp_sub["passed"]):
        raise RuntimeError(f"Compliance check failed: src={comp_src}, sub={comp_sub}")

    # Upload submission.csv immediately so Kaggle submission is unblocked right away
    upload_directory_parallel(container, out_dir, out_prefix, workers=8)
    print(f"[wave1] Uploaded verified submission.csv ({len(test_ids)} rows) to {out_prefix}!", flush=True)

    t_val = perf_counter()
    val_bundles = process_pdf_batch(
        [(did, dataset_dir / "train" / f"{did}.pdf") for did in val_ids],
        ocr_cache_dir,
        workers=cfg.ocr_workers,
        dpi=cfg.render_dpi,
    )
    upload_directory_parallel(container, ocr_cache_dir, ocr_cache_prefix, workers=16)
    val_results = run_batch_keera_gateway(
        val_ids, val_bundles, store, vendor_hint, cfg, workers=keera_threads
    )
    val_pred_df = results_to_submission_df(val_results)
    val_score = evaluate_predictions_official(val_df[["id", "extraction", "disposition"]], val_pred_df)
    val_diag = summarize_aggregate_field_errors(val_df[["id", "extraction", "disposition"]], val_pred_df)
    print(
        f"[wave1] Val ({val_score.invoice_count} docs) in {perf_counter() - t_val:.1f}s -> "
        f"extraction={val_score.extraction_score:.5f}, "
        f"classification={val_score.classification_score:.5f}, "
        f"leaderboard={val_score.leaderboard_score:.5f}",
        flush=True,
    )

    pay_count = sum(1 for r in test_results if r.disposition == "pay")
    val_report = {
        "wave": "wave1_keera_sovereign",
        "primary_model": cfg.keera_primary_model,
        "tiebreaker_model": cfg.keera_tiebreaker_model,
        "val_invoice_count": val_score.invoice_count,
        "val_extraction_score": round(val_score.extraction_score, 6),
        "val_classification_score": round(val_score.classification_score, 6),
        "val_leaderboard_score": round(val_score.leaderboard_score, 6),
        "val_diagnostics": val_diag,
        "test_row_count": len(test_results),
        "test_pay_count": pay_count,
        "test_not_pay_count": len(test_results) - pay_count,
        "submission_sha256": sub_sha256,
        "compliance": {"source": comp_src, "submission": comp_sub},
        "total_elapsed_s": round(perf_counter() - t0, 2),
    }
    (out_dir / "val_score.json").write_text(
        json.dumps(val_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    uploaded = upload_directory_parallel(container, out_dir, out_prefix, workers=8)
    print(f"[wave1] Uploaded {len(uploaded)} files to {out_prefix}: {list(uploaded)}", flush=True)


if __name__ == "__main__":
    main()
