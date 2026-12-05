"""Unified Sovereign Apertus v1.5 runner: offline bf16 HF+PEFT GPU engine + optional stdlib Keera gateway."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import urllib.request

from top1_pipeline.config import APERTUS_EOS_TOKEN_IDS, Top1Config
from top1_pipeline.repairs import parse_llm_json_lenient


def _prompt_cache_key(tag: str, messages: list[dict[str, str]]) -> str:
    payload = json.dumps({"tag": tag, "messages": messages}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class KeeraGatewayClient:
    """Zero-SDK stdlib urllib client for sovereign OpenAI-compatible Apertus endpoints."""

    def __init__(self, base_url: str, api_key: str | None, primary_model: str, tiebreaker_model: str) -> None:
        self.endpoint = base_url.rstrip("/") + "/chat/completions"
        self.api_key = api_key
        self.primary_model = primary_model
        self.tiebreaker_model = tiebreaker_model

    def chat_json(
        self, messages: list[dict[str, str]], max_tokens: int, *, use_tiebreaker: bool = False
    ) -> tuple[str, int, int]:
        import time
        import urllib.error

        model = self.tiebreaker_model if use_tiebreaker else self.primary_model
        headers = {"Content-Type": "application/json", "User-Agent": "FosterTop1/1.0"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        last_exc: Exception | None = None
        for attempt in range(4):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            req = urllib.request.Request(self.endpoint, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=90) as resp:
                    envelope = json.loads(resp.read().decode("utf-8"))
                msg = envelope["choices"][0]["message"]
                content = msg.get("content") or ""
                usage = envelope.get("usage") or {}
                return str(content), int(usage.get("prompt_tokens", 1)), int(usage.get("completion_tokens", 1))
            except urllib.error.HTTPError as exc:
                last_exc = exc
                if exc.code in (400, 422) and "chat_template_kwargs" in payload:
                    payload.pop("chat_template_kwargs", None)
                    continue
                time.sleep(1.2 * (attempt + 1))
            except Exception as exc:
                last_exc = exc
                time.sleep(1.2 * (attempt + 1))
        raise RuntimeError(f"Keera gateway call failed after retries: {type(last_exc).__name__}")


class LocalApertusEngine:
    """Offline bf16 Apertus v1.5 8B engine supporting dual PEFT LoRAs + calibrated P(pay) head."""

    def __init__(self, cfg: Top1Config) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.cfg = cfg
        self.device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
        self.dtype = (
            torch.bfloat16
            if (self.device.type == "cuda" and torch.cuda.is_bf16_supported())
            else torch.float32
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(cfg.model_dir), local_files_only=True, trust_remote_code=False
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        cfg_json = json.loads((cfg.model_dir / "config.json").read_text(encoding="utf-8"))
        archs = cfg_json.get("architectures") or []
        if "Apertus1p5ForConditionalGeneration" in archs:
            from transformers import Apertus1p5ForConditionalGeneration

            cls_loader = Apertus1p5ForConditionalGeneration
        else:
            cls_loader = AutoModelForCausalLM
        base_model = cls_loader.from_pretrained(
            str(cfg.model_dir),
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            dtype=self.dtype,
            device_map={"": 0} if self.device.type == "cuda" else None,
        )
        base_model.eval()
        self.has_peft = False
        self.loaded_adapters: set[str] = set()
        self.model = base_model
        self._mount_adapters_if_present()
        self.head_tensors: dict | None = None
        self.calibration: dict | None = None
        self._load_calibrated_head()

        brace_ids = self.tokenizer.encode("{", add_special_tokens=False)
        self.brace_id = brace_ids[0] if len(brace_ids) == 1 else None
        self.pay_first_id = self.tokenizer.encode("pay", add_special_tokens=False)[0]
        self.not_pay_first_id = self.tokenizer.encode("not_pay", add_special_tokens=False)[0]

    def _mount_adapters_if_present(self) -> None:
        from peft import PeftModel

        pairs = [("reader", self.cfg.reader_adapter_dir), ("auditor", self.cfg.auditor_adapter_dir)]
        for name, path in pairs:
            if path and (path / "adapter_model.safetensors").is_file():
                if not self.has_peft:
                    self.model = PeftModel.from_pretrained(
                        self.model, str(path), adapter_name=name, is_trainable=False
                    )
                    self.has_peft = True
                else:
                    self.model.load_adapter(str(path), adapter_name=name, is_trainable=False)
                self.loaded_adapters.add(name)
        self.model.eval()

    def _load_calibrated_head(self) -> None:
        if self.cfg.decision_head_path and self.cfg.decision_head_path.is_file():
            from safetensors.torch import load_file

            self.head_tensors = load_file(str(self.cfg.decision_head_path), device=str(self.device))
        if self.cfg.calibration_path and self.cfg.calibration_path.is_file():
            self.calibration = json.loads(self.cfg.calibration_path.read_text(encoding="utf-8"))

    def _activate_adapter(self, adapter_name: str) -> None:
        if self.has_peft and adapter_name in self.loaded_adapters:
            self.model.set_adapter(adapter_name)

    def generate_batch_json(
        self,
        batch_messages: list[list[dict[str, str]]],
        *,
        adapter_name: str,
        max_new_tokens: int,
        cache_dir: Path | None = None,
    ) -> list[tuple[str, int, int]]:
        import torch
        from transformers import LogitsProcessor

        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
        results: list[tuple[str, int, int] | None] = [None] * len(batch_messages)
        uncached_indices: list[int] = []
        uncached_prompts: list[str] = []
        cache_paths: dict[int, Path] = {}

        for idx, msgs in enumerate(batch_messages):
            if cache_dir is not None:
                key = _prompt_cache_key(f"{adapter_name}:{max_new_tokens}", msgs)
                cp = cache_dir / f"{key}.json"
                cache_paths[idx] = cp
                if cp.is_file():
                    saved = json.loads(cp.read_text(encoding="utf-8"))
                    results[idx] = (saved["text"], int(saved["p_tok"]), int(saved["g_tok"]))
                    continue
            rendered = self.tokenizer.apply_chat_template(
                msgs, add_generation_prompt=True, enable_thinking=False, tokenize=False
            )
            uncached_indices.append(idx)
            uncached_prompts.append(rendered)

        if uncached_indices:
            self._activate_adapter(adapter_name)
            enc = self.tokenizer(
                uncached_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.cfg.max_context_tokens - max_new_tokens,
            ).to(self.device)
            in_len = enc.input_ids.shape[1]
            brace_id = self.brace_id
            processors = []
            if brace_id is not None:
                class ForceOpeningBrace(LogitsProcessor):
                    def __call__(self, input_ids, scores):
                        if input_ids.shape[1] == in_len:
                            scores.fill_(-float("inf"))
                            scores[:, brace_id] = 0.0
                        return scores

                processors.append(ForceOpeningBrace())

            with torch.inference_mode():
                gen = self.model.generate(
                    **enc,
                    do_sample=False,
                    use_cache=True,
                    max_new_tokens=max_new_tokens,
                    eos_token_id=list(APERTUS_EOS_TOKEN_IDS),
                    pad_token_id=self.tokenizer.pad_token_id,
                    logits_processor=processors,
                )
            for b_i, orig_idx in enumerate(uncached_indices):
                cont = gen[b_i, in_len:].tolist()
                trimmed: list[int] = []
                for tid in cont:
                    if tid in APERTUS_EOS_TOKEN_IDS:
                        break
                    trimmed.append(tid)
                txt = self.tokenizer.decode(trimmed, skip_special_tokens=True).strip()
                p_tok = int(enc.attention_mask[b_i].sum().item())
                g_tok = len(trimmed)
                results[orig_idx] = (txt, p_tok, g_tok)
                if orig_idx in cache_paths:
                    cache_paths[orig_idx].write_text(
                        json.dumps({"text": txt, "p_tok": p_tok, "g_tok": g_tok}, ensure_ascii=False),
                        encoding="utf-8",
                    )

        return [r if r is not None else ("{}", 0, 0) for r in results]

    def score_auditor_batch(
        self,
        batch_messages: list[list[dict[str, str]]],
        batch_ctrl_vecs: list[list[float]],
        *,
        cache_dir: Path | None = None,
    ) -> list[tuple[float, dict, int, int]]:
        """Run batched Auditor generation + continuous token log-prob margin + Bilinear head."""
        import torch

        gen_out = self.generate_batch_json(
            batch_messages,
            adapter_name="auditor",
            max_new_tokens=self.cfg.max_audit_new_tokens,
            cache_dir=cache_dir,
        )
        self._activate_adapter("auditor")
        decision_prompts: list[str] = []
        for msgs, (raw_txt, _pt, _gt) in zip(batch_messages, gen_out):
            base_p = self.tokenizer.apply_chat_template(
                msgs, add_generation_prompt=True, enable_thinking=False, tokenize=False
            )
            idx_d = raw_txt.find('"disposition":"')
            prefix = raw_txt[: idx_d + len('"disposition":"')] if idx_d != -1 else '{"triggered_controls":[],"disposition":"'
            decision_prompts.append(base_p + prefix)

        enc = self.tokenizer(
            decision_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.cfg.max_context_tokens - 16,
        ).to(self.device)
        with torch.inference_mode():
            out = self.model(**enc, output_hidden_states=True, use_cache=False)
            last_logits = out.logits[:, -1, :].float()
            log_probs = torch.log_softmax(last_logits, dim=-1)
            margins = (log_probs[:, self.pay_first_id] - log_probs[:, self.not_pay_first_id]).tolist()
            h_last_all = out.hidden_states[-1][:, -1, :].float()

        scored: list[tuple[float, dict, int, int]] = []
        for i, ((raw_txt, p_tok, g_tok), margin, c_list) in enumerate(
            zip(gen_out, margins, batch_ctrl_vecs)
        ):
            parsed, _ = parse_llm_json_lenient(raw_txt)
            comb_logit = float(margin)
            if self.head_tensors is not None:
                c_vec = torch.tensor(c_list, dtype=torch.float32, device=self.device)
                h_i = h_last_all[i]
                w_h = self.head_tensors["w_hidden"].float()
                w_c = self.head_tensors["w_ctrl"].float()
                w_bi = self.head_tensors["w_bilinear"].float()
                bias = self.head_tensors["bias"].float()
                h_proj = torch.tanh(w_h @ h_i)
                head_logit = float((w_c @ c_vec + (h_proj * (w_bi @ c_vec)).sum() + bias[0]).item())
                comb_logit = 0.60 * head_logit + 0.40 * comb_logit
            if self.calibration:
                a = float(self.calibration.get("platt_coef", 1.0))
                b = float(self.calibration.get("platt_intercept", 0.0))
                z = max(-30.0, min(30.0, a * comb_logit + b))
            else:
                z = max(-30.0, min(30.0, comb_logit))
            p_pay = 1.0 / (1.0 + math.exp(-z))
            scored.append((p_pay, parsed, p_tok, g_tok))
        return scored
