"""Native, locally verified Apertus inference for the invoice JSON endpoint."""
import hashlib
import json
from pathlib import Path
from time import perf_counter

MODEL_ID = "swiss-ai/Apertus-v1.5-8B"
REVISION = "1519de0ae7f3d114879291810a58259966f64c99"
MANIFEST_SHA256 = "267c7c5bc55ea0b30c6f2148bf0a8c172143524ee112d8cec6fa9ebbb59705e4"
DEFAULT_MANIFEST = Path("/opt/selfhost/checkpoint.json")
CONTEXT_TOKENS = 4096
MAX_OUTPUT_TOKENS = 1024


class ContextLimit(ValueError):
    """The template and requested completion do not fit the service profile."""


def verify_snapshot(snapshot, manifest, already_verified):
    raw = manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError("The official team checkpoint manifest fingerprint does not match.")
    checkpoint = json.loads(raw)
    if (checkpoint["repository"], checkpoint["revision"]) != (MODEL_ID, REVISION):
        raise ValueError("Unexpected checkpoint revision.")
    if {item.name for item in snapshot.iterdir()} != set(checkpoint["files"]):
        raise ValueError("Mount a read-only directory containing exactly the pinned snapshot files.")
    for name, expected in checkpoint["files"].items():
        path = snapshot / name
        if not path.is_file() or path.stat().st_size != expected["size"]:
            raise ValueError("Checkpoint file size mismatch.")
        if already_verified:
            continue
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected["sha256"]:
                raise ValueError("Checkpoint file content mismatch.")


class NativeModel:
    def __init__(self, snapshot, *, already_verified=False, manifest=None):
        import bitsandbytes as bnb
        import torch
        from transformers import Apertus1p5ForConditionalGeneration, AutoTokenizer, BitsAndBytesConfig

        start = perf_counter()
        snapshot = Path(snapshot).resolve(strict=True)
        verify_snapshot(snapshot, Path(manifest or DEFAULT_MANIFEST), already_verified)
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA device with NF4 support is required.")
        device = torch.device("cuda", 0)
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float32
        quant = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
            llm_int8_skip_modules=["lm_head", "model.vision_tokenizer", "model.audio_tokenizer"],
        )
        self.tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
        self.model, loading = Apertus1p5ForConditionalGeneration.from_pretrained(
            snapshot, local_files_only=True, use_safetensors=True, dtype=dtype,
            quantization_config=quant, device_map={"": 0}, output_loading_info=True,
        )
        self.model.eval()
        for category in ("missing_keys", "unexpected_keys", "mismatched_keys"):
            for item in loading[category]:
                name = item if isinstance(item, str) else item[0]
                if name.startswith(("model.language_model.", "lm_head.")):
                    raise RuntimeError("The released language tensors failed native loading checks.")
        if loading["error_msgs"]:
            raise RuntimeError("The native loader found an error in the released tensors.")
        language = self.model.model.language_model
        layers = [layer for layer in language.modules() if isinstance(layer, bnb.nn.Linear4bit)]
        if not layers or any(layer.compute_dtype != dtype or layer.weight.quant_state.quant_type != "nf4"
                             for layer in layers):
            raise RuntimeError("Language projection precision mismatch.")
        if self.model.lm_head.weight.dtype != dtype or language.embed_tokens.weight.dtype != dtype:
            raise RuntimeError("Unexpected embedding or head precision.")

        def finite_logits(_module, _inputs, logits):
            if not torch.isfinite(logits).all().item():
                raise FloatingPointError("The model returned non-finite logits.")

        self.model.lm_head.register_forward_hook(finite_logits)
        eos = self.model.generation_config.eos_token_id
        self.eos = {eos} if isinstance(eos, int) else set(eos)
        brace = self.tokenizer.encode("{", add_special_tokens=False)
        if len(brace) != 1 or self.tokenizer.decode(brace) != "{":
            raise RuntimeError("The tokenizer must encode an opening JSON brace as one token.")
        self.brace_id = brace[0]
        self.device = device
        torch.cuda.synchronize(device)
        self.metadata = {
            "model": MODEL_ID, "revision": REVISION, "native_class": type(self.model).__name__,
            "manifest_sha256": MANIFEST_SHA256, "context_tokens": CONTEXT_TOKENS,
            "device": torch.cuda.get_device_name(device), "dtype": str(dtype).removeprefix("torch."),
            "quantization": "NF4-double", "quantized_language_projections": len(layers),
            "load_s": perf_counter() - start, "checked_finite_logits": True,
            "decoding": "greedy with first output token constrained to opening JSON brace",
            "calls": 0, "eos_stops": 0, "length_stops": 0, "prompt_tokens": 0,
            "generated_tokens": 0, "generation_s": 0.0,
        }

    def generate(self, messages, max_tokens):
        import torch
        from transformers import LogitsProcessor

        batch = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, enable_thinking=False,
            tokenize=True, return_tensors="pt", return_dict=True,
        )
        prompt_tokens = batch.input_ids.shape[1]
        if prompt_tokens + max_tokens > CONTEXT_TOKENS:
            raise ContextLimit()
        batch = batch.to(self.device)

        brace_id = self.brace_id

        class StartObject(LogitsProcessor):
            def __call__(self, input_ids, scores):
                if input_ids.shape[1] == prompt_tokens:
                    scores.fill_(-float("inf"))
                    scores[:, brace_id] = 0.0
                return scores

        started = perf_counter()
        with torch.inference_mode():
            result = self.model.generate(**batch, do_sample=False, use_cache=True,
                                         max_new_tokens=max_tokens, logits_processor=[StartObject()])
        torch.cuda.synchronize(self.device)
        elapsed = perf_counter() - started
        continuation = result[0, prompt_tokens:].tolist()
        text = self.tokenizer.decode(continuation, skip_special_tokens=True)
        reason = "stop" if continuation and continuation[-1] in self.eos else "length"
        self.metadata["calls"] += 1
        self.metadata["eos_stops" if reason == "stop" else "length_stops"] += 1
        self.metadata["prompt_tokens"] += prompt_tokens
        self.metadata["generated_tokens"] += len(continuation)
        self.metadata["generation_s"] += elapsed
        self.metadata["peak_gpu_allocated_bytes"] = torch.cuda.max_memory_allocated(self.device)
        return text, reason, prompt_tokens, len(continuation)
