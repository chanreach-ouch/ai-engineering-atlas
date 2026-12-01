# Capstone 04 — GPT Language Model From Scratch

## Problem Statement & Business Requirements
Implement an end-to-end decoder-only autoregressive language model (**Mini-GPT**) completely from scratch in PyTorch: character/BPE tokenizer $\to$ causal multi-head self-attention + Pre-Norm + SwiGLU/GELU MLP blocks $\to$ checkpoint save/reload $\to$ held-out Perplexity evaluation and Temperature/Top-$K$ text generation.

## Architecture Diagram
```mermaid
flowchart LR
    A["Curated Text Corpus"] --> B["Tokenizer + Train/Val Split"]
    B --> C["Token + Positional Embeddings"]
    C --> D["2x Pre-Norm Causal Transformer Blocks"]
    D --> E["Checkpoint Save/Load + Val Perplexity + Top-K Sampling"]
```

## Dataset Documentation
Trains on a deterministic structured **domain knowledge & arithmetic/finance pattern corpus** cleanly offline on CPU (`~20K` parameters) to demonstrate fast convergence and genuine autoregressive learning without downloading gigabyte corpora.

## Deployment & Testing
```bash
pytest 15_Capstone_Projects/Capstone_04_GPT_Language_Model_From_Scratch/tests
```

## Limitations & Portfolio Value
- Tiny CPU educational scale (`d_model=64, 2 layers`); real pretraining scales identically across distributed DDP/FSDP nodes with cosine LR warmup and `flash_attention`.
