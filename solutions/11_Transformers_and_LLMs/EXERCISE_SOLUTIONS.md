# Module 11 Exercise Solutions

Complete solutions for Section 11 exercises across `01`–`14`.

## Lesson 01 — RNN Limits & Transformer Overview
- `(T=256, d=768)`: $T^2 d = 50.3\\text{M} < T d^2 = 151.0\\text{M}$ (Attention cheaper).
- `(T=8192, d=768)`: $T^2 d = 51.5\\text{B} > T d^2 = 4.8\\text{B}$ (Quadratic attention dominates!).

## Lesson 02 — Scaled Dot-Product & Self-Attention
- Add `padding_mask` (`(B, 1, T)`): `scores = np.where(padding_mask[:, None, :], scores, -1e12)`.

## Lesson 03 — Multi-Head & Cross-Attention
- MHA (`768`, 12 heads): $4 \\times 768^2 = 2{,}359{,}296$ params.
- GQA (`768`, 12Q, 4KV): $2 \\times 768^2 + 2 \\times 768 \\times (4 \\cdot 64) = 1{,}179{,}648 + 393{,}216 = 1{,}572{,}864$ params (and 3x smaller KV cache).

## Lesson 04 — Positional Encoding & RoPE
- `ALiBi`: `dist = -(np.arange(T)[:, None] - np.arange(T)[None, :])` (causal lower triangle), scaled per head by geometric slopes $2^{-8h / H}$.

## Lesson 05 — Transformer Block
- `SwiGLUFFN(768, 2048)`: $3 \\times 768 \\times 2048 = 4{,}718{,}592$ params; standard 2-layer `FFN(768 -> 3072 -> 768)`: $2 \\times 768 \\times 3072 = 4{,}718{,}592$ (identical!).

## Lesson 06 — Encoder / Decoder Families
- BERT (Encoder-Only), GPT-4 (Decoder-Only), T5 (Encoder-Decoder), Whisper (Encoder-Decoder), BGE-large (Encoder-Only), LLaMA-3 (Decoder-Only).

## Lesson 07 — BPE Tokenization
- Add special token regex splitting (`re.split(r"(<\\|endoftext\\|>|<\\|pad\\|>)", text)`) before byte encoding so reserved strings map directly to fixed special IDs.

## Lesson 08 — Language Modeling & Perplexity
- Step-0 untrained loss for `V = 50257`: $\\ln(50257) \\approx 10.825$, PPL $\\approx 50257$.
- `BPB = (14000 * 2.15) / (50000 * ln(2)) = 0.8685` bits/byte.

## Lesson 09 — Mini-GPT
- Perturbing `xb[:, -1]` preserves `logits[:, :-1]` within `< 1e-6` due to strictly lower-triangular causal attention mask.

## Lesson 10 — Pretraining & SFT
- Masking `|` / `<EOS>` as `-100` stops the model from ever receiving loss penalty for failing to stop generation.

## Lesson 11 — PEFT, LoRA & Quantization
- Rank `r=16` on `q_proj, v_proj` across 32 layers (`d=4096`): `32 * 2 * (2 * 16 * 4096) = 8,388,608` trainable weights (~0.12% of a 7B model).

## Lesson 12 — RLHF, DPO, Distillation & MoE
- Uniform `f_e = 1/8, P_e = 1/8` across 8 experts: `aux_loss = 8 * sum_1^8 (1/64) = 1.0`.

## Lesson 13 — Decoding Strategies
```python
def apply_repetition_penalty(logits: torch.Tensor, generated_ids: list[int], penalty: float = 1.2) -> torch.Tensor:
    out = logits.clone()
    for tid in set(generated_ids):
        out[tid] = out[tid] / penalty if out[tid] > 0 else out[tid] * penalty
    return out
```

## Lesson 14 — KV Cache & Evaluation
- FP16 KV cache for 1 seq (`L=4096, 24 layers, 16 heads, d_head=64`): `2 * 1 * 24 * 16 * 64 * 4096 * 2 = 402,653,184` bytes (~`384 MiB`).
