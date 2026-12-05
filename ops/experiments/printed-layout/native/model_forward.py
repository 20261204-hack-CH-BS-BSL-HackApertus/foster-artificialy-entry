"""One bounded native Apertus next-token measurement across the printed-option alphabet."""
from math import isfinite
from time import perf_counter

MAX_CALLS = 144
MAX_TOKENS = 3072
MAX_BYTES = 24576
ALPHABET = "ABCDEFGHI"


class PromptBudgetError(ValueError):
    """The original prompt exceeds a bound and cannot support a measurement."""


class NativeForward:
    def __init__(self, native):
        self.native = native
        self.forwards = 0
        self.tokens = 0
        ids = []
        for letter in ALPHABET:
            encoded = native.tokenizer.encode(letter, add_special_tokens=False)
            if (len(encoded) != 1 or type(encoded[0]) is not int
                    or native.tokenizer.decode(encoded) != letter or encoded[0] in native.eos
                    or encoded[0] in native.tokenizer.all_special_ids):
                raise ValueError("unregistered_choice_token")
            ids.append(encoded[0])
        if len(set(ids)) != len(ids):
            raise ValueError("ambiguous_choice_token")
        self.token_ids = tuple(ids)

    def __call__(self, prompt, count):
        if type(count) is not int or not 4 <= count <= len(ALPHABET) or self.forwards >= MAX_CALLS:
            raise ValueError("invalid_native_call_bound")
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("invalid_native_prompt")
        if len(prompt.encode()) > MAX_BYTES:
            raise PromptBudgetError("native_prompt_byte_limit")
        batch = self.native.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True, enable_thinking=False,
            tokenize=True, return_tensors="pt", return_dict=True,
        )
        length = int(batch.input_ids.shape[-1])
        if not 1 <= length <= MAX_TOKENS:
            raise PromptBudgetError("native_prompt_token_limit")
        import torch
        batch = batch.to(self.native.device)
        token_ids = self.token_ids[:count]
        torch.cuda.synchronize(self.native.device)
        start = perf_counter()
        self.forwards += 1
        self.tokens += length
        with torch.inference_mode():
            last = self.native.model(**batch, use_cache=False, logits_to_keep=1).logits[0, -1]
            scores = last[list(token_ids)].detach().float().cpu().tolist()
        torch.cuda.synchronize(self.native.device)
        seconds = perf_counter() - start
        if (len(scores) != count or any(type(v) not in (int, float) or not isfinite(v) for v in scores)
                or not isfinite(seconds) or seconds <= 0):
            raise ValueError("invalid_native_measurement")
        return {"logits": scores, "prompt_tokens": length, "seconds": seconds, "token_ids": list(token_ids)}
