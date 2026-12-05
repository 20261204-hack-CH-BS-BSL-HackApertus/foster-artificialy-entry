"""Wave 2 A100 80GB GPU runner: 600-PDF OCR + bf16 6-module xielu LoRA SFT + Calibrated Head + Test Submission."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from top1_pipeline.apertus_client import LocalApertusEngine
from top1_pipeline.azure_blob_io import (
    download_and_extract_dataset_bundle,
    download_model_snapshot_parallel,
    download_ocr_cache_if_present,
    get_container_client,
    upload_directory_parallel,
)
from top1_pipeline.case_file import extract_14_control_features, render_case_file_xml
from top1_pipeline.config import EXPECTED_TEST_ROW_COUNT, Top1Config
from top1_pipeline.export import (
    evaluate_predictions_official,
    export_submission_csv,
    results_to_submission_df,
    summarize_aggregate_field_errors,
    write_verify_collect_checkpoints,
)
from top1_pipeline.repairs import VendorLookupHint, repair_extraction
from top1_pipeline.runner import run_batch_local_gpu
from top1_pipeline.second_look import process_pdf_batch
from top1_pipeline.sft_builder import (
    build_auditor_messages,
    write_auditor_sft_jsonl,
    write_reader_sft_jsonl,
)
from top1_pipeline.splits import build_vendor_grouped_folds
from top1_pipeline.verify_compliance import verify_source_and_artifacts, verify_submission_file
from top1_pipeline.veto_engine import ElsinoreReadOnlyStore


def _extract_head_features_for_rows(
    rows_df: pd.DataFrame,
    bundles: dict,
    store: ElsinoreReadOnlyStore,
    vendor_hint: VendorLookupHint,
    engine: LocalApertusEngine,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    engine._activate_adapter("auditor")
    prompts: list[str] = []
    ctrl_list: list[list[float]] = []
    labels: list[int] = []
    groups: list[str] = []

    for _, row in rows_df.iterrows():
        did = str(row["id"])
        gt_ext = json.loads(str(row["extraction"]))
        ext, extras = repair_extraction(gt_ext, bundles[did], vendor_hint)
        vec, _v = extract_14_control_features(ext, extras, bundles[did], store)
        case_xml = render_case_file_xml(ext, extras, bundles[did], store)
        msgs = build_auditor_messages(case_xml)
        base_p = engine.tokenizer.apply_chat_template(
            msgs, add_generation_prompt=True, enable_thinking=False, tokenize=False
        )
        prompts.append(base_p + '{"triggered_controls":[],"disposition":"')
        ctrl_list.append(vec)
        labels.append(1 if str(row["disposition"]).strip() == "pay" else 0)
        groups.append(str(row["vendor_group"]))

    h_chunks: list[np.ndarray] = []
    margins: list[float] = []
    bs = 8
    for i in range(0, len(prompts), bs):
        enc = engine.tokenizer(
            prompts[i : i + bs],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=engine.cfg.max_context_tokens - 16,
        ).to(engine.device)
        with torch.inference_mode():
            out = engine.model(**enc, output_hidden_states=True, use_cache=False)
            lp = torch.log_softmax(out.logits[:, -1, :].float(), dim=-1)
            m = (lp[:, engine.pay_first_id] - lp[:, engine.not_pay_first_id]).cpu().tolist()
            h = out.hidden_states[-1][:, -1, :].float().cpu().numpy()
        margins.extend(m)
        h_chunks.append(h)

    return (
        np.concatenate(h_chunks, axis=0),
        np.asarray(ctrl_list, dtype=np.float32),
        np.asarray(margins, dtype=np.float32),
        np.asarray(labels, dtype=np.int64),
        groups,
    )


def main() -> None:
    from top1_lora.backbone import load_apertus_bf16_backbone
    from top1_lora.calibrated_head import fit_calibrated_head_oof
    from top1_lora.config import LoraRunConfig, assert_safetensors_only
    from top1_lora.train_sft import train_xielu_lora_sft

    t0 = perf_counter()
    shm_ok = Path("/dev/shm").is_dir() and shutil.disk_usage("/dev/shm").free >= 32 * (1024**3)
    default_root = Path("/dev/shm") if shm_ok else Path("/tmp")
    work_root = Path(os.environ.get("FOSTER_WORK_DIR", str(default_root / "foster_wave2")))
    work_root.mkdir(parents=True, exist_ok=True)

    bundle_blob = os.environ.get("FOSTER_DATASET_BLOB", "foster-top1-20261205/dataset_bundle.tar.gz")
    model_prefix = os.environ.get(
        "FOSTER_MODEL_PREFIX",
        "selfhost/models/swiss-ai/Apertus-v1.5-8B/1519de0ae7f3d114879291810a58259966f64c99",
    )
    ocr_cache_prefix = os.environ.get("FOSTER_OCR_CACHE_PREFIX", "foster-top1-20261205/ocr_cache")
    out_prefix = os.environ.get("FOSTER_OUT_PREFIX", "foster-top1-20261205/wave2")
    manifest_path = Path(__file__).resolve().parents[1] / "selfhost" / "checkpoint.json"

    container = get_container_client()
    dataset_dir = download_and_extract_dataset_bundle(container, bundle_blob, work_root / "dataset")
    model_dir = download_model_snapshot_parallel(
        container, model_prefix, manifest_path, work_root / "model_8b", workers=8
    )
    print(f"[wave2] Dataset + 8B bf16 snapshot staged in {perf_counter() - t0:.1f}s", flush=True)

    sqlite_path = dataset_dir / "elsinore.sqlite"
    ledger_sha = hashlib.sha256(sqlite_path.read_bytes()).hexdigest()
    store = ElsinoreReadOnlyStore(sqlite_path)
    vendor_hint = VendorLookupHint(sqlite_path)

    train_df = pd.read_csv(dataset_dir / "train.csv")
    splits_df = build_vendor_grouped_folds(train_df, store, n_splits=5, seed=2026)
    dev_df = splits_df[splits_df["split_role"] == "dev"].reset_index(drop=True)
    val_df = splits_df[splits_df["split_role"] == "val"].reset_index(drop=True)
    lockbox_df = splits_df[splits_df["split_role"] == "lockbox"].reset_index(drop=True)
    dev_val_df = splits_df[splits_df["split_role"].isin(["dev", "val"])].reset_index(drop=True)

    tmpl_csv = dataset_dir / "submission.csv"
    test_ids = (
        [str(x) for x in pd.read_csv(tmpl_csv)["id"].tolist()]
        if tmpl_csv.is_file()
        else [p.stem for p in sorted((dataset_dir / "test").glob("*.pdf"))]
    )
    test_pdfs = [dataset_dir / "test" / f"{did}.pdf" for did in test_ids]
    train_ids = [str(x) for x in splits_df["id"].tolist()]

    ocr_cache_dir = work_root / "ocr_cache"
    download_ocr_cache_if_present(container, ocr_cache_prefix, ocr_cache_dir)
    all_pdf_items = [(did, dataset_dir / "train" / f"{did}.pdf") for did in train_ids] + [
        (p.stem, p) for p in test_pdfs
    ]
    t_ocr = perf_counter()
    bundles = process_pdf_batch(all_pdf_items, ocr_cache_dir, workers=min(24, os.cpu_count() or 16))
    print(f"[wave2] Perceived all {len(bundles)} PDFs in {perf_counter() - t_ocr:.1f}s", flush=True)
    upload_directory_parallel(container, ocr_cache_dir, ocr_cache_prefix, workers=16)

    sft_dir = work_root / "sft_data"
    r_tr_p, r_va_p = sft_dir / "reader_train.jsonl", sft_dir / "reader_val.jsonl"
    a_tr_p, a_va_p = sft_dir / "auditor_train.jsonl", sft_dir / "auditor_val.jsonl"
    write_reader_sft_jsonl(dev_df, bundles, r_tr_p)
    write_reader_sft_jsonl(val_df, bundles, r_va_p)
    write_auditor_sft_jsonl(dev_df, bundles, store, vendor_hint, a_tr_p, augment_counterfactuals=True)
    write_auditor_sft_jsonl(val_df, bundles, store, vendor_hint, a_va_p, augment_counterfactuals=False)

    out_dir = work_root / "out"
    reader_out = out_dir / "reader_lora"
    auditor_out = out_dir / "auditor_lora"
    head_out = out_dir / "calibrated_head"

    r_epochs = int(os.environ.get("FOSTER_READER_EPOCHS", "3"))
    a_epochs = int(os.environ.get("FOSTER_AUDITOR_EPOCHS", "2"))
    mb_size = int(os.environ.get("FOSTER_TRAIN_MICRO_BATCH", "4"))
    g_accum = int(os.environ.get("FOSTER_TRAIN_GRAD_ACCUM", "4"))

    shared = load_apertus_bf16_backbone(model_dir, for_training=True)
    r_cfg = replace(LoraRunConfig.reader_preset(model_dir, r_tr_p, r_va_p, reader_out, epochs=r_epochs), micro_batch_size=mb_size, grad_accum_steps=g_accum)
    a_cfg = replace(LoraRunConfig.auditor_preset(model_dir, a_tr_p, a_va_p, auditor_out, epochs=a_epochs), micro_batch_size=mb_size, grad_accum_steps=g_accum)
    r_receipt = train_xielu_lora_sft(r_cfg, shared_backbone_and_tok=shared)
    print(f"[wave2] Reader LoRA trained: {r_receipt}", flush=True)
    a_receipt = train_xielu_lora_sft(a_cfg, shared_backbone_and_tok=shared)
    print(f"[wave2] Auditor LoRA trained: {a_receipt}", flush=True)
    del shared
    torch.cuda.empty_cache()

    base_cfg = Top1Config.from_env(dataset_dir, work_root, model_dir)
    infer_cfg = replace(
        base_cfg, reader_adapter_dir=reader_out, auditor_adapter_dir=auditor_out,
        batch_size=int(os.environ.get("FOSTER_BATCH_SIZE", "12")),
    )
    engine = LocalApertusEngine(infer_cfg)
    h_mat, c_mat, m_vec, y_vec, grp_list = _extract_head_features_for_rows(dev_val_df, bundles, store, vendor_hint, engine)
    cal_info = fit_calibrated_head_oof(h_mat, c_mat, m_vec, y_vec, grp_list, head_out, rank=32, seed=2026)
    print(f"[wave2] Calibrated head fit: {cal_info}", flush=True)

    infer_cfg = replace(infer_cfg, decision_head_path=head_out / "decision_head.safetensors", calibration_path=head_out / "calibration.json")
    engine.cfg = infer_cfg
    engine._load_calibrated_head()

    gen_cache = work_root / "gen_cache"
    train_results = run_batch_local_gpu(
        train_ids, bundles, store, vendor_hint, engine, infer_cfg, cache_dir=gen_cache
    )
    res_by_id = {r.doc_id: r for r in train_results}

    def _eval_subset(sub_df: pd.DataFrame) -> dict:
        sub_ids = [str(x) for x in sub_df["id"].tolist()]
        sub_pred = results_to_submission_df([res_by_id[i] for i in sub_ids])
        sc = evaluate_predictions_official(sub_df[["id", "extraction", "disposition"]], sub_pred)
        diag = summarize_aggregate_field_errors(sub_df[["id", "extraction", "disposition"]], sub_pred)
        return {
            "count": sc.invoice_count,
            "extraction_score": round(sc.extraction_score, 6),
            "classification_score": round(sc.classification_score, 6),
            "leaderboard_score": round(sc.leaderboard_score, 6),
            "diagnostics": diag,
        }

    val_metrics = _eval_subset(val_df)
    lockbox_metrics = _eval_subset(lockbox_df)
    all_train_metrics = _eval_subset(splits_df)
    print(f"[wave2] Lockbox metrics: {lockbox_metrics}", flush=True)
    print(f"[wave2] Full 400-doc train metrics: {all_train_metrics}", flush=True)

    test_results = run_batch_local_gpu(
        test_ids, bundles, store, vendor_hint, engine, infer_cfg, cache_dir=gen_cache
    )
    sub_csv = out_dir / "submission.csv"
    audit_jsonl = out_dir / "audit_trail.jsonl"
    sub_sha = export_submission_csv(test_results, test_ids, sub_csv, audit_jsonl=audit_jsonl)

    rows_dir = work_root / "collect_rows"
    write_verify_collect_checkpoints(train_results, bundles, "train", rows_dir, ledger_sha)
    write_verify_collect_checkpoints(test_results, bundles, "test", rows_dir, ledger_sha)
    collect_out = out_dir / "verify_collect"
    collect_out.mkdir(parents=True, exist_ok=True)
    collect_script = Path(__file__).resolve().parents[1] / "verify" / "collect.py"
    try:
        subprocess.run(
            [sys.executable, str(collect_script), "--data-dir", str(dataset_dir), "--rows-dir", str(rows_dir),
             "--manifest", str(manifest_path), "--output-dir", str(collect_out), "--run-id", "wave2-top1-a100"],
            check=True,
        )
    except Exception as exc:
        print(f"[wave2] Optional collect.py note: {exc}", flush=True)

    assert_safetensors_only(reader_out)
    assert_safetensors_only(auditor_out)
    assert_safetensors_only(head_out)
    pkg_root = Path(__file__).resolve().parent
    comp_src = verify_source_and_artifacts(
        [pkg_root], artifact_roots=[out_dir], enforce_line_limit_dirs=[pkg_root]
    )
    comp_sub = verify_submission_file(sub_csv, expected_rows=EXPECTED_TEST_ROW_COUNT)
    if not (comp_src["passed"] and comp_sub["passed"]):
        raise RuntimeError(f"Wave 2 compliance failed: {comp_src} / {comp_sub}")

    summary = {
        "wave": "wave2_a100_bf16_xielu_lora",
        "reader_receipt": r_receipt,
        "auditor_receipt": a_receipt,
        "calibration": cal_info,
        "val_80": val_metrics,
        "lockbox_80": lockbox_metrics,
        "train_400": all_train_metrics,
        "test_pay_count": sum(1 for r in test_results if r.disposition == "pay"),
        "test_not_pay_count": sum(1 for r in test_results if r.disposition == "not_pay"),
        "submission_sha256": sub_sha,
        "compliance": {"source_and_artifacts": comp_src, "submission": comp_sub},
        "elapsed_s": round(perf_counter() - t0, 2),
    }
    (out_dir / "eval_scores.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    uploaded = upload_directory_parallel(container, out_dir, out_prefix, workers=12)
    print(f"[wave2] Uploaded {len(uploaded)} artifacts to {out_prefix}; sha256={sub_sha}", flush=True)


if __name__ == "__main__":
    main()
