"""End-to-end Sovereign Apertus extraction + R01-R28 repairs + 14-control audit runner."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from top1_pipeline.apertus_client import KeeraGatewayClient, LocalApertusEngine
from top1_pipeline.case_file import extract_14_control_features, render_case_file_xml
from top1_pipeline.config import Top1Config
from top1_pipeline.repairs import VendorLookupHint, parse_llm_json_lenient, repair_extraction
from top1_pipeline.schemas import InvoiceAuditResult, PerceptionBundle
from top1_pipeline.sft_builder import build_auditor_messages, build_reader_messages
from top1_pipeline.veto_engine import ElsinoreReadOnlyStore, evaluate_14_controls


def _resolve_threshold(cfg: Top1Config, engine: LocalApertusEngine | None) -> float:
    if engine and engine.calibration and "optimal_threshold" in engine.calibration:
        return float(engine.calibration["optimal_threshold"])
    return cfg.default_pay_threshold


def run_batch_local_gpu(
    doc_ids: list[str],
    bundles: dict[str, PerceptionBundle],
    store: ElsinoreReadOnlyStore,
    vendor_hint: VendorLookupHint,
    engine: LocalApertusEngine,
    cfg: Top1Config,
    *,
    cache_dir: Path | None = None,
) -> list[InvoiceAuditResult]:
    """Run batched Reader LoRA -> R01-R28 repairs -> Auditor LoRA + Head -> 14-control veto."""
    pay_tau = _resolve_threshold(cfg, engine)
    results: list[InvoiceAuditResult] = []
    bs = max(1, cfg.batch_size)

    for start in range(0, len(doc_ids), bs):
        chunk_ids = doc_ids[start : start + bs]
        reader_msgs = [build_reader_messages(bundles[did]) for did in chunk_ids]
        reader_outs = engine.generate_batch_json(
            reader_msgs,
            adapter_name="reader",
            max_new_tokens=cfg.max_extract_new_tokens,
            cache_dir=(cache_dir / "reader") if cache_dir else None,
        )

        repaired_exts: list[dict] = []
        extras_list = []
        ctrl_vecs: list[list[float]] = []
        auditor_msgs: list[list[dict[str, str]]] = []

        for did, (raw_json_txt, _pt, _gt) in zip(chunk_ids, reader_outs):
            raw_obj, _ok = parse_llm_json_lenient(raw_json_txt)
            ext, extras = repair_extraction(raw_obj, bundles[did], vendor_hint)
            vec, _pre_verdict = extract_14_control_features(ext, extras, bundles[did], store)
            case_xml = render_case_file_xml(ext, extras, bundles[did], store, shuffle_seed=None)
            repaired_exts.append(ext)
            extras_list.append(extras)
            ctrl_vecs.append(vec)
            auditor_msgs.append(build_auditor_messages(case_xml))

        auditor_outs = engine.score_auditor_batch(
            auditor_msgs,
            ctrl_vecs,
            cache_dir=(cache_dir / "auditor") if cache_dir else None,
        )

        for idx, did in enumerate(chunk_ids):
            _r_txt, r_pt, r_gt = reader_outs[idx]
            p_pay, aud_obj, a_pt, a_gt = auditor_outs[idx]
            # Fail-closed fusion: if Auditor explicitly emits "not_pay", cap p_pay below threshold
            if str(aud_obj.get("disposition", "")).strip() == "not_pay":
                p_pay = min(p_pay, pay_tau - 0.05)
            verdict = evaluate_14_controls(
                repaired_exts[idx],
                extras_list[idx],
                bundles[did],
                store,
                p_pay_calibrated=p_pay,
                pay_threshold=pay_tau,
            )
            results.append(
                InvoiceAuditResult(
                    doc_id=did,
                    extraction=repaired_exts[idx],
                    disposition=verdict.disposition,
                    veto_verdict=verdict,
                    repaired_codes=extras_list[idx].repaired_codes,
                    prompt_tokens=max(1, r_pt + a_pt),
                    generated_tokens=max(2, r_gt + a_gt),
                    generation_calls=2,
                )
            )
    return results


def run_batch_keera_gateway(
    doc_ids: list[str],
    bundles: dict[str, PerceptionBundle],
    store: ElsinoreReadOnlyStore,
    vendor_hint: VendorLookupHint,
    cfg: Top1Config,
    *,
    workers: int = 8,
) -> list[InvoiceAuditResult]:
    """Run Sovereign Keera Gateway (8B primary + 70B tie-breaker) when APERTUS_API_BASE_URL is set."""
    if not cfg.keera_base_url:
        raise ValueError("APERTUS_API_BASE_URL is required for KeeraGatewayClient mode.")
    client = KeeraGatewayClient(
        cfg.keera_base_url, cfg.keera_api_key, cfg.keera_primary_model, cfg.keera_tiebreaker_model
    )

    def _process_one(did: str) -> InvoiceAuditResult:
        bundle = bundles[did]
        r_msgs = build_reader_messages(bundle)
        r_txt, r_pt, r_gt = client.chat_json(r_msgs, cfg.max_extract_new_tokens, use_tiebreaker=False)
        raw_obj, ok = parse_llm_json_lenient(r_txt)
        calls = 2
        needs_70b = (
            not ok
            or not isinstance(raw_obj.get("issuer"), dict)
            or not raw_obj["issuer"].get("name")
            or raw_obj.get("total") is None
            or raw_obj.get("number") is None
        )
        if needs_70b:
            r_txt2, r_pt2, r_gt2 = client.chat_json(r_msgs, cfg.max_extract_new_tokens, use_tiebreaker=True)
            obj2, ok2 = parse_llm_json_lenient(r_txt2)
            if ok2:
                raw_obj = obj2
            r_pt += r_pt2
            r_gt += r_gt2
            calls += 1
        ext, extras = repair_extraction(raw_obj, bundle, vendor_hint)
        case_xml = render_case_file_xml(ext, extras, bundle, store)
        a_msgs = build_auditor_messages(case_xml)
        a_txt, a_pt, a_gt = client.chat_json(a_msgs, cfg.max_audit_new_tokens, use_tiebreaker=False)
        a_obj, a_ok = parse_llm_json_lenient(a_txt)
        if not a_ok or a_obj.get("disposition") not in ("pay", "not_pay"):
            a_txt, a_pt2, a_gt2 = client.chat_json(a_msgs, cfg.max_audit_new_tokens, use_tiebreaker=True)
            a_obj, _ = parse_llm_json_lenient(a_txt)
            a_pt += a_pt2
            a_gt += a_gt2
            calls += 1
        p_pay = 0.85 if a_obj.get("disposition") == "pay" else 0.15
        verdict = evaluate_14_controls(
            ext, extras, bundle, store, p_pay_calibrated=p_pay, pay_threshold=cfg.default_pay_threshold
        )
        return InvoiceAuditResult(
            doc_id=did,
            extraction=ext,
            disposition=verdict.disposition,
            veto_verdict=verdict,
            repaired_codes=extras.repaired_codes,
            prompt_tokens=max(1, r_pt + a_pt),
            generated_tokens=max(2, r_gt + a_gt),
            generation_calls=calls,
        )

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        return list(pool.map(_process_one, doc_ids))
