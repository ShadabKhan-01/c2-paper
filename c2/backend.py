"""Model backends. torch/transformers are imported only inside HFBackend."""

from __future__ import annotations

import logging
import random
import time
from dataclasses import asdict, dataclass
from typing import Any

from c2.tree import CodeTree
from c2.utils import sha256_text

logger = logging.getLogger(__name__)

TURN_END = ("<|eot_id|>", "<|im_end|>", "<end_of_turn>")


def chunked_prefill(orig, chunk: int, active):
    """Wrap an attention function so a long prompt is attended in blocks of ``chunk`` rows.

    Each query row's softmax sees the same keys and the same causal mask as in one call, so the
    result is the same attention; only the peak memory changes (``chunk`` x prompt instead of
    prompt x prompt per head and beam). Used for D5: on a T4, 4 beams x ~2,500-token few-shot
    prompts made SDPA fall back to its math kernel and run out of memory. ``active()`` says
    whether to chunk; decoding steps (one query row) are never chunked.
    """
    def attend(module, query, key, value, attention_mask, **kw):
        import torch

        q_len = query.shape[2]
        if not active() or q_len <= chunk:
            return orig(module, query, key, value, attention_mask, **kw)
        kw.pop("is_causal", None)
        if attention_mask is None:
            # Same as SDPA's own causal path: prefill from an empty cache, keys cut to the prompt.
            key, value = key[:, :, :q_len], value[:, :, :q_len]
        outs = []
        for s in range(0, q_len, chunk):
            e = min(s + chunk, q_len)
            if attention_mask is None:
                rows = torch.arange(s, e, device=query.device)[:, None]
                cols = torch.arange(key.shape[2], device=query.device)[None, :]
                mask = (cols <= rows).view(1, 1, e - s, key.shape[2])
            elif attention_mask.shape[-2] == q_len:
                mask = attention_mask[:, :, s:e, :]
            else:
                mask = attention_mask
            out, _ = orig(module, query[:, :, s:e], key, value, mask, is_causal=False, **kw)
            outs.append(out)                  # (batch, rows, heads, dim)
        return torch.cat(outs, dim=1), None

    return attend


@dataclass
class GenOut:
    text: str
    prompt_tokens: int
    gen_tokens: int
    hit_cap: bool
    seconds: float

    def as_dict(self) -> dict:
        return asdict(self)


class HFBackend:
    """4-bit Hugging Face model on a GPU (batch size 1, so times are per note)."""

    name = "hf"

    def __init__(self, hf_id: str, quant: dict, system: str | None = None,
                 prefill_chunk: int = 0) -> None:
        self.hf_id, self.quant, self.system = hf_id, quant, system
        self.prefill_chunk = prefill_chunk      # 0: never chunk
        self._beam = False                      # True while a D5 (beam) call runs
        self.model: Any = None
        self.tok: Any = None
        self.eos_ids: list[int] = []

    def load_tokenizer(self) -> None:
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(self.hf_id)
        if self.tok.pad_token_id is None:
            self.tok.pad_token_id = self.tok.eos_token_id
        vocab = self.tok.get_vocab()
        self.eos_ids = [self.tok.eos_token_id]
        for t in TURN_END:
            if t in vocab and vocab[t] not in self.eos_ids:
                self.eos_ids.append(vocab[t])

    def load(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig

        if not torch.cuda.is_available():
            raise RuntimeError("No GPU. Kaggle: Settings > Accelerator > GPU T4 x2.")
        self.load_tokenizer()
        self.model = AutoModelForCausalLM.from_pretrained(
            self.hf_id,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=self.quant["type"],
                bnb_4bit_compute_dtype=getattr(torch, self.quant["compute_dtype"]),
                bnb_4bit_use_double_quant=self.quant["double_quant"],
            ),
            device_map="auto",
            use_safetensors=True,
        )
        self.model.eval()
        if self.prefill_chunk:
            from transformers import AttentionInterface

            impl = self.model.config._attn_implementation
            orig = AttentionInterface._global_mapping.get(impl)
            if orig is None:
                logger.warning("Attention %s not wrapped; D5 prefill is not chunked", impl)
            else:
                AttentionInterface.register(
                    impl, chunked_prefill(orig, self.prefill_chunk, lambda: self._beam))

    # ------------------------------------------------------------- tokenizer side

    def encode(self, texts: list[str]) -> list[list[int]]:
        return self.tok(texts, add_special_tokens=False)["input_ids"]

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=True)

    def format_chat(self, prompt: str) -> str:
        """Full prompt text, including the begin-of-sequence token when there is one."""
        if getattr(self.tok, "chat_template", None):
            # A system line only for a model that needs one (Nemotron: "detailed thinking off").
            sys_msg = [{"role": "system", "content": self.system}] if self.system else []
            return self.tok.apply_chat_template(
                [*sys_msg, {"role": "user", "content": prompt}], tokenize=False,
                add_generation_prompt=True,
            )
        return (self.tok.bos_token or "") + f"[INST] {prompt} [/INST]"

    def build_tree(self, codes: list[str]) -> CodeTree:
        return CodeTree.build(codes, self.encode, self.eos_ids, self.format_chat("x"))

    # ----------------------------------------------------------------- generation

    def generate(self, prompt: str, max_new_tokens: int, tree: CodeTree | None = None,
                 num_beams: int = 1) -> GenOut:
        import torch

        # The chat text already starts with the begin token, so none is added here.
        enc = self.tok(self.format_chat(prompt), return_tensors="pt", add_special_tokens=False)
        enc = {k: v.to(self.model.device) for k, v in enc.items()
               if k in ("input_ids", "attention_mask")}
        n_prompt = enc["input_ids"].shape[1]
        extra: dict[str, Any] = {}
        if tree is not None:
            extra["prefix_allowed_tokens_fn"] = tree.hook(n_prompt)
        kwargs = dict(
            **enc, do_sample=False, num_beams=num_beams, max_new_tokens=max_new_tokens,
            eos_token_id=self.eos_ids, pad_token_id=self.tok.pad_token_id,
            temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
            return_dict_in_generate=True, **extra,
        )
        self._beam = num_beams > 1
        t0 = time.perf_counter()
        try:
            with torch.no_grad():
                out = self.model.generate(**kwargs)
        except torch.cuda.OutOfMemoryError:
            # Long prompt x 4 beams can fail on a fragmented T4; free the cache, try once more.
            logger.warning("Out of GPU memory (%d prompt tokens, %d beams); retrying once",
                           n_prompt, num_beams)
            torch.cuda.empty_cache()
            t0 = time.perf_counter()
            with torch.no_grad():
                out = self.model.generate(**kwargs)
        seconds = time.perf_counter() - t0
        self._beam = False
        ids = out.sequences[0, n_prompt:].tolist()
        del out
        if num_beams > 1:
            torch.cuda.empty_cache()
        for i, t in enumerate(ids):
            if t in self.eos_ids:
                ids = ids[:i + 1]       # drop padding after the end token
                break
        ended = bool(ids) and ids[-1] in self.eos_ids
        return GenOut(self.decode(ids), n_prompt, len(ids),
                      not ended and len(ids) >= max_new_tokens, seconds)

    def info(self) -> dict:
        import bitsandbytes
        import torch
        import transformers

        return {
            "hf_id": self.hf_id, "gpu": torch.cuda.get_device_name(0),
            "revision": getattr(self.model.config, "_commit_hash", None),
            "torch": torch.__version__, "transformers": transformers.__version__,
            "bitsandbytes": bitsandbytes.__version__, "quantisation": self.quant,
        }


class MockBackend:
    """CPU stand-in for tests: one character = one token. Its output is never a result."""

    name = "mock"

    def __init__(self, vocab_codes: list[str]) -> None:
        self.codes = vocab_codes
        self.eos_ids = [0]

    def load_tokenizer(self) -> None: ...

    def load(self) -> None: ...

    def encode(self, texts: list[str]) -> list[list[int]]:
        return [[ord(ch) for ch in t] for t in texts]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(t) for t in ids if t != 0)

    def build_tree(self, codes: list[str]) -> CodeTree:
        return CodeTree.build(codes, self.encode, self.eos_ids, "[/INST]")

    def generate(self, prompt: str, max_new_tokens: int, tree: CodeTree | None = None,
                 num_beams: int = 1) -> GenOut:
        rng = random.Random(sha256_text(f"{prompt}|{num_beams}|{tree is not None}"))
        ids: list[int] = []
        if tree is None:
            lines = []
            for _ in range(rng.randint(1, 4)):
                c = rng.choice(self.codes)
                if rng.random() < 0.5:
                    c = c[:-1] + rng.choice("0123456789")
                lines.append(c)
            ids = [ord(ch) for ch in "\n".join(lines)][:max_new_tokens - 1] + [0]
        else:
            while len(ids) < max_new_tokens:
                allowed = tree.allowed(ids)
                stop = ids.count(10) + ids.count(44) >= 2 and 0 in allowed
                ids.append(0 if stop else rng.choice([a for a in allowed if a != 0] or [0]))
                if ids[-1] == 0:
                    break
        return GenOut(self.decode(ids), len(prompt), len(ids), ids[-1] != 0, 0.01)

    def info(self) -> dict:
        return {"hf_id": "mock", "gpu": "mock"}


def model_quant(cfg: dict, model: str) -> dict:
    """Quantisation settings of one model: the shared ones, with its compute_dtype if it sets one."""
    override = cfg["models"][model].get("compute_dtype")
    return {**cfg["quantisation"], "compute_dtype": override} if override else cfg["quantisation"]


def make_backend(kind: str, cfg: dict, model: str, vocab_codes: list[str]):
    if kind == "mock":
        return MockBackend(vocab_codes)
    return HFBackend(cfg["models"][model]["hf_id"], model_quant(cfg, model),
                     cfg["models"][model].get("system"),
                     cfg["decoding"].get("prefill_chunk", 0))
