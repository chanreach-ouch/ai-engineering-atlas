"""Unit tests for Capstone 04 Mini-GPT Language Model."""

import sys
from pathlib import Path

import torch

CAP_SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(CAP_SRC))

from mini_gpt import CharTokenizer, MiniGPT


def test_causal_mask_no_future_leakage():
    torch.manual_seed(42)
    m = MiniGPT(vocab_size=12, d_model=16, n_heads=2, n_layers=1, block_size=16)
    m.eval()
    x1 = torch.tensor([[1, 2, 3, 4, 5]])
    x2 = torch.tensor([[1, 2, 3, 9, 8]])  # differs ONLY at positions 3, 4!
    with torch.no_grad():
        l1, _ = m(x1)
        l2, _ = m(x2)
    assert torch.allclose(l1[:, :3, :], l2[:, :3, :], atol=1e-6)


def test_tokenizer_and_generation():
    tok = CharTokenizer("abc 123\n")
    ids = tok.encode("ab 12")
    assert tok.decode(ids) == "ab 12"
    m = MiniGPT(tok.vocab_size, d_model=16, n_heads=2, n_layers=1, block_size=16)
    out = m.generate(torch.tensor([ids]), max_new_tokens=6, top_k=3)
    assert out.shape == (1, len(ids) + 6)
