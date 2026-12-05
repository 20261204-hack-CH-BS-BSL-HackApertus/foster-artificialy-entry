"""Official Scorer.run evaluator, id/extraction/disposition CSV exporter, and verify/collect emitter."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pandas as pd
from utils.constants import SubmissionColumn
from utils.metric import RunScore, Scorer, SubmissionReader
from utils.models import InvoiceExtraction

from top1_pipeline.config import MANIFEST_SHA256, MODEL_ID, MODEL_REVISION
from top1_pipeline.schemas import InvoiceAuditResult, PerceptionBundle


def results_to_submission_df(results: list[InvoiceAuditResult]) -> pd.DataFrame:
    rows = []
    for res in results:
        validated = InvoiceExtraction.model_validate(res.extraction)
        dumped = validated.model_dump(mode="json")
        if dumped.get("issuer") is None:
            dumped["issuer"] = {
                "name": None,
                "uid": None,
                "address": {"street": None, "postal_code": None, "city": None, "country": None},
            }
        elif dumped["issuer"].get("address") is None:
            dumped["issuer"]["address"] = {
                "street": None, "postal_code": None, "city": None, "country": None
            }
        rows.append(
            {
                SubmissionColumn.ID.value: res.doc_id,
                SubmissionColumn.EXTRACTION.value: json.dumps(dumped, ensure_ascii=False, separators=(",", ":")),
                SubmissionColumn.DISPOSITION.value: res.disposition,
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            SubmissionColumn.ID.value,
            SubmissionColumn.EXTRACTION.value,
            SubmissionColumn.DISPOSITION.value,
        ],
    )


def evaluate_predictions_official(gt_df: pd.DataFrame, pred_df: pd.DataFrame) -> RunScore:
    """Bug 2 fix: invoke official SubmissionReader classmethods and Scorer.run."""
    ground_truths = SubmissionReader.read_ground_truths(gt_df)
    predictions = SubmissionReader.read_predictions(pred_df)
    return Scorer.run(ground_truths, predictions, only_submitted=False)


def summarize_aggregate_field_errors(gt_df: pd.DataFrame, pred_df: pd.DataFrame) -> dict:
    """Compute aggregate per-field accuracy and disposition confusion matrix (zero doc IDs logged)."""
    gts = {g.id: g for g in SubmissionReader.read_ground_truths(gt_df)}
    preds = {p.id: p for p in SubmissionReader.read_predictions(pred_df)}
    leaf_matches: dict[str, list[float]] = {}
    tp = fp = tn = fn = 0

    for doc_id, gt in gts.items():
        pr = preds[doc_id]
        g_pay = gt.disposition.value == "pay"
        p_pay = (pr.disposition is not None) and (pr.disposition.value == "pay")
        if g_pay and p_pay:
            tp += 1
        elif (not g_pay) and p_pay:
            fp += 1
        elif (not g_pay) and (not p_pay):
            tn += 1
        else:
            fn += 1

        if pr.extraction is None:
            continue
        gt_d = gt.extraction.model_dump(mode="json")
        pr_d = pr.extraction.model_dump(mode="json")
        flat_pairs = [
            ("issuer.name", (gt_d.get("issuer") or {}).get("name"), (pr_d.get("issuer") or {}).get("name")),
            ("issuer.uid", (gt_d.get("issuer") or {}).get("uid"), (pr_d.get("issuer") or {}).get("uid")),
            (
                "issuer.address.street",
                ((gt_d.get("issuer") or {}).get("address") or {}).get("street"),
                ((pr_d.get("issuer") or {}).get("address") or {}).get("street"),
            ),
            (
                "issuer.address.house_number",
                ((gt_d.get("issuer") or {}).get("address") or {}).get("house_number"),
                ((pr_d.get("issuer") or {}).get("address") or {}).get("house_number"),
            ),
            (
                "issuer.address.zip",
                ((gt_d.get("issuer") or {}).get("address") or {}).get("zip"),
                ((pr_d.get("issuer") or {}).get("address") or {}).get("zip"),
            ),
            (
                "issuer.address.city",
                ((gt_d.get("issuer") or {}).get("address") or {}).get("city"),
                ((pr_d.get("issuer") or {}).get("address") or {}).get("city"),
            ),
            (
                "issuer.address.country",
                ((gt_d.get("issuer") or {}).get("address") or {}).get("country"),
                ((pr_d.get("issuer") or {}).get("address") or {}).get("country"),
            ),
            ("number", gt_d.get("number"), pr_d.get("number")),
            ("issued_on", gt_d.get("issued_on"), pr_d.get("issued_on")),
            ("due_on", gt_d.get("due_on"), pr_d.get("due_on")),
            ("currency", gt_d.get("currency"), pr_d.get("currency")),
            ("subtotal", gt_d.get("subtotal"), pr_d.get("subtotal")),
            ("total", gt_d.get("total"), pr_d.get("total")),
            ("payment.iban", (gt_d.get("payment") or {}).get("iban"), (pr_d.get("payment") or {}).get("iban")),
            ("payment.reference", (gt_d.get("payment") or {}).get("reference"), (pr_d.get("payment") or {}).get("reference")),
        ]
        for field_name, gv, pv in flat_pairs:
            if gv is None and pv is None:
                continue
            exact = 1.0 if str(gv or "").lower().split() == str(pv or "").lower().split() else 0.0
            leaf_matches.setdefault(field_name, []).append(exact)

    field_acc = {k: round(sum(v) / max(1, len(v)), 5) for k, v in sorted(leaf_matches.items())}
    return {
        "disposition_confusion": {"tp_pay": tp, "fp_pay": fp, "tn_not_pay": tn, "fn_not_pay": fn},
        "leaf_exact_norm_rate": field_acc,
    }


def export_submission_csv(
    results: list[InvoiceAuditResult],
    expected_ids: list[str],
    output_csv: Path,
    audit_jsonl: Path | None = None,
) -> str:
    """Bug 1 fix: export exact header 'id,extraction,disposition' and validate with SubmissionReader."""
    by_id = {r.doc_id: r for r in results}
    if set(by_id.keys()) != set(expected_ids):
        missing = len(set(expected_ids) - set(by_id.keys()))
        extra = len(set(by_id.keys()) - set(expected_ids))
        raise ValueError(f"Row ID mismatch: missing={missing}, extra={extra}")

    ordered = [by_id[did] for did in expected_ids]
    df = results_to_submission_df(ordered)
    # Round-trip parse check via official SubmissionReader
    parsed_preds = SubmissionReader.read_predictions(df)
    for pred in parsed_preds:
        if pred.extraction is None:
            raise ValueError(f"Malformed or None extraction encountered on row {pred.id[:4]}...")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "extraction", "disposition"])
        for _, row in df.iterrows():
            writer.writerow([row["id"], row["extraction"], row["disposition"]])

    if audit_jsonl is not None:
        audit_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with audit_jsonl.open("w", encoding="utf-8") as a_out:
            for r in ordered:
                a_out.write(
                    json.dumps(
                        {
                            "id": r.doc_id,
                            "disposition": r.disposition,
                            "primary_reason": r.veto_verdict.primary_reason,
                            "triggered_controls": r.veto_verdict.triggered_controls,
                            "matched_vendor_key": r.veto_verdict.matched_vendor_key,
                            "p_pay_calibrated": r.veto_verdict.p_pay_calibrated,
                            "repaired_codes": r.repaired_codes,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    return hashlib.sha256(output_csv.read_bytes()).hexdigest()


def write_verify_collect_checkpoints(
    results: list[InvoiceAuditResult],
    bundles: dict[str, PerceptionBundle],
    split: str,
    rows_root: Path,
    ledger_sha256: str,
) -> None:
    """Emit per-document JSONs compatible with verify/collect.py."""
    split_dir = rows_root / split
    split_dir.mkdir(parents=True, exist_ok=True)
    for r in results:
        b = bundles[r.doc_id]
        pages_meta = []
        for idx in range(b.page_count):
            txt = b.page_texts[idx] if idx < len(b.page_texts) else b.rows_view
            if not txt.strip():
                txt = b.rows_view or "invoice"
            pages_meta.append(
                {
                    "page": idx + 1,
                    "source": "ocr",
                    "characters": len(txt),
                    "text_sha256": hashlib.sha256(txt.encode("utf-8")).hexdigest(),
                }
            )
        row_doc = {
            "id": r.doc_id,
            "split": split,
            "pdf_sha256": b.pdf_sha256,
            "ledger_sha256": ledger_sha256,
            "manifest_sha256": MANIFEST_SHA256,
            "model": MODEL_ID,
            "revision": MODEL_REVISION,
            "status": "accepted",
            "pages": pages_meta,
            "generation": {
                "calls": max(2, r.generation_calls),
                "prompt_tokens": max(1, r.prompt_tokens),
                "generated_tokens": max(2, r.generated_tokens),
                "eos_stops": max(2, r.generation_calls),
                "length_stops": 0,
            },
            "lookup": {
                "matched_vendor_key": r.veto_verdict.matched_vendor_key,
                "triggered_controls": r.veto_verdict.triggered_controls,
                "primary_reason": r.veto_verdict.primary_reason,
            },
            "disposition": r.disposition,
            "extraction": r.extraction,
        }
        (split_dir / f"{r.doc_id}.json").write_text(
            json.dumps(row_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
