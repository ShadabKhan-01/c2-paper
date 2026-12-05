"""The real generate() hook on a tiny random model (no download). Skipped without torch."""

import pytest

from c2.backend import HFBackend
from c2.codes import Vocabulary
from c2.parse import parse_codes
from c2.utils import load_config

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


class CharTokenizer:
    """One character = one token; just what HFBackend needs."""

    eos_token_id = pad_token_id = 0
    bos_token = ""
    chat_template = None

    def __call__(self, text, return_tensors=None, add_special_tokens=False):
        if isinstance(text, list):
            return {"input_ids": [[ord(c) % 128 for c in t] for t in text]}
        ids = torch.tensor([[ord(c) % 128 for c in text]])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids if i != 0)


@pytest.fixture(scope="module")
def backend():
    torch.manual_seed(0)
    b = HFBackend("tiny", {})
    b.tok, b.eos_ids = CharTokenizer(), [0]
    b.model = transformers.LlamaForCausalLM(transformers.LlamaConfig(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, max_position_embeddings=1024, bos_token_id=1, eos_token_id=0,
        pad_token_id=0)).eval()
    return b


@pytest.mark.parametrize("beams", [1, 4])
@pytest.mark.parametrize("cap", [12, 60])
def test_constrained_output_is_always_in_v(backend, beams, cap) -> None:
    vocab = Vocabulary.from_config(load_config("configs/c2.yaml"))
    tree = backend.build_tree(vocab.codes)
    for i in range(4):
        g = backend.generate(f"Note {i}: fever", cap, tree=tree, num_beams=beams)
        codes = parse_codes(g.text, g.hit_cap)
        assert all(c in vocab for c in codes), g.text
        items = [x.strip() for x in g.text.replace(",", "\n").split("\n")]
        complete = items[:-1] if g.hit_cap else items
        assert all(x in vocab.desc for x in complete if x), g.text
        assert g.hit_cap or not g.text.rstrip().endswith(","), g.text
        assert g.gen_tokens <= cap


@pytest.mark.parametrize("codes", [["I10"], ["I10", "I11.9"]])
def test_beam_search_survives_fewer_codes_than_beams(backend, codes) -> None:
    tree = backend.build_tree(codes)
    g = backend.generate("x", 30, tree=tree, num_beams=4)
    assert set(parse_codes(g.text, g.hit_cap)) <= set(codes)


def test_free_generation_is_deterministic(backend) -> None:
    assert backend.generate("x", 20).text == backend.generate("x", 20).text
