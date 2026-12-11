"""D5 memory fix: attending a long prompt in row blocks gives the same model output.

Runs on CPU with tiny random models; skipped where torch/transformers are not installed.
"""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from transformers import AttentionInterface  # noqa: E402

from c2.backend import chunked_prefill  # noqa: E402

TINY = {
    "llama": dict(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                  num_attention_heads=8, num_key_value_heads=2, vocab_size=101),
    "gemma2": dict(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                   num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                   vocab_size=101, sliding_window=4096),
}


@pytest.mark.parametrize("arch", sorted(TINY))
def test_chunked_prefill_gives_the_same_beam_search(arch) -> None:
    torch.manual_seed(0)
    cfg = transformers.AutoConfig.for_model(arch, **TINY[arch])
    model = transformers.AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa").eval()
    ids = torch.randint(3, 100, (1, 45))
    on = {"v": False}
    orig = AttentionInterface._global_mapping["sdpa"]
    AttentionInterface.register("sdpa", chunked_prefill(orig, 8, lambda: on["v"]))
    try:
        def run():
            with torch.no_grad():
                logits = model(ids).logits
                seq = model.generate(ids, num_beams=4, max_new_tokens=12, do_sample=False,
                                     pad_token_id=0, eos_token_id=1)
            return logits, seq
        plain_logits, plain_seq = run()
        on["v"] = True
        chunk_logits, chunk_seq = run()
    finally:
        AttentionInterface.register("sdpa", orig)
    assert torch.allclose(plain_logits, chunk_logits, atol=1e-5)
    assert torch.equal(plain_seq, chunk_seq)
