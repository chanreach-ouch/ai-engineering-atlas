# Module 12 Exercise Solutions — Generative AI, RAG, and Agents

> Reference solutions for Beginner, Intermediate, and Advanced exercises across Lessons 01–12 in `12_Generative_AI_RAG_and_Agents/`.

---

## Lesson 01 — Autoencoders and Variational Autoencoders (VAE)
1. **Latent Linear Interpolation**: Compute `z_t = (1 - t) * z_a + t * z_b` for `t in np.linspace(0, 1, 6)` and decode each `z_t` via `vae.decode(z_t)`. Smooth intermediate shapes verify continuous latent geometry.
2. **$\beta$-VAE Tradeoff ($\beta \in \{0.1, 1.0, 4.0\}$)**: Small $\beta$ prioritizes sharp reconstructions at the cost of non-Gaussian holes in latent space; large $\beta$ enforces tightly disentangled $\mathcal{N}(0,I)$ posteriors with blurrier reconstructions (**posterior collapse** risk if too large).
3. **KL Annealing Schedule**: Linearly ramp `beta = min(1.0, epoch / 30.0)` so the decoder first learns useful features before strong KL regularization pulls $q(z|x)$ toward $\mathcal{N}(0, I)$.

---

## Lesson 02 — Generative Adversarial Networks (GANs)
1. **R1 / Label Smoothing**: Replace hard target `1.0` for real samples with `0.9` in BCE loss (`real_targets = torch.full(..., 0.9)`), preventing the discriminator from becoming overconfident and killing generator gradients.
2. **WGAN-GP Critic Loss intuition**: Replace `BCEWithLogitsLoss` with critic Wasserstein distance `D(fake).mean() - D(real).mean()` plus weight clipping `[-0.01, 0.01]` or gradient penalty `(||grad_D||_2 - 1)^2` on interpolated points.
3. **Mode Collapse Detector**: Compute distance from each generated point to nearest Gaussian mode center and count distinct modes capturing $\ge 5\%$ of generated samples; alert if `active_modes < true_modes`.

---

## Lesson 03 — Diffusion Models: Forward, Reverse, and Denoising
1. **Cosine Noise Schedule**: Define $\bar{\alpha}_t = \frac{f(t)}{f(0)}$ with $f(t) = \cos\left(\frac{t/T + s}{1 + s}\cdot \frac{\pi}{2}\right)^2$, avoiding overly rapid signal destruction near $t=T$ compared to linear $\beta_t$.
2. **1-Step $x_0$ Reconstruction Estimate**: Given predicted noise $\hat{\varepsilon}_\theta(x_t, t)$, compute $\hat{x}_0 = \frac{x_t - \sqrt{1-\bar{\alpha}_t}\,\hat{\varepsilon}_\theta}{\sqrt{\bar{\alpha}_t}}$.
3. **DDIM Deterministic Subsequence Sampling**: Step across strided timesteps $t \to t_{\text{prev}}$ with $\sigma_t = 0$: $x_{t_{\text{prev}}} = \sqrt{\bar{\alpha}_{t_{\text{prev}}}}\,\hat{x}_0 + \sqrt{1 - \bar{\alpha}_{t_{\text{prev}}}}\,\hat{\varepsilon}_\theta$, generating samples in 5–10 steps instead of 40.

---

## Lesson 04 — Multimodal AI and Vision-Language Models
1. **Symmetric Cross-Entropy Check**: Confirm `0.5 * (CE(logits, targets) + CE(logits.T, targets))` equals zero only when normalized embeddings align strictly on the diagonal with high temperature $\tau^{-1}$.
2. **Zero-Shot Classification**: Embed text prompts `["a photo of circle", "a photo of diagonal"]`, normalize vectors, embed a new image $v$, and predict `argmax_k (v @ T_k / temp)`.
3. **Hard Negative Mining**: Select in-batch off-diagonal negatives with highest cosine similarity before softmax or add a margin penalty $\max(0, \text{sim}_{i,j} - \text{sim}_{i,i} + m)$.

---

## Lesson 05 — Embeddings, Cosine Similarity, and ANN Indexing
1. **Normalized Dot vs Cosine**: On unit-norm vectors ($\|u\|_2 = \|v\|_2 = 1$), Euclidean squared distance satisfies $\|u - v\|_2^2 = 2(1 - u^\top v)$, making top-$K$ cosine search identical to minimum L2 and maximum inner product (`MIPS`).
2. **IVF Probe Tuning (`nprobe` recall curve)**: Sweep `nprobe` from `1` to `nlist`, plot recall@5 vs percentage of vectors scanned; observe diminishing returns once `nprobe >= sqrt(nlist)`.
3. **Random Hyperplane LSH**: Generate $B$ random Gaussian hyperplanes $R \in \mathbb{R}^{B \times d}$, hash vectors via binary signatures `sign(X @ R.T)`, and measure Hamming-radius recall vs exact scan.

---

## Lesson 06 — Document Ingestion, Chunking, and Metadata Filtering
1. **Token-Budget Recursive Splitter**: Split by paragraphs `\n\n`, then sentences `. `, then words, accumulating chunks up to `max_tokens` with `overlap_tokens` suffix carryover.
2. **Metadata Pre-Filtering**: Apply boolean filter `(meta["year"] >= 2025) & (meta["lang"] == "km")` *before* vector similarity scoring rather than post-filtering top-$K$ (which can yield fewer than $K$ results).
3. **Parent-Document Retrieval**: Index fine 40-token child chunks for tight semantic matching, then swap matched child IDs back to their 150-token parent section before LLM synthesis.

---

## Lesson 07 — Sparse (BM25), Dense, Hybrid Search, and Reranking
1. **BM25 Length Normalization ($b=0$ vs $b=0.75$)**: Setting $b=0$ disables document length penalization; $b=0.75$ prevents long verbose documents from winning unfairly just by matching extra words.
2. **Weighted RRF**: Assign domain weights `w_bm25 * 1/(k+r_s) + w_dense * 1/(k+r_d)`; boost `w_bm25` for exact SKUs/error codes and `w_dense` for conceptual paraphrases.
3. **Cross-Encoder Pairwise Reranker**: Concatenate `[CLS] query [SEP] doc` (or bi-interaction token feature scoring) over the top-10 hybrid candidates only, recovering precision at negligible latency cost.

---

## Lesson 08 — Query Rewriting, Context Citations, and RAG Evaluation
1. **HyDE (Hypothetical Document Embedding)**: Prompt/synthesize a hypothetical answer paragraph for a short question and embed *that* paragraph to align better with document phrasing during dense retrieval.
2. **Strict Citation Validator**: Regex-extract `[C\d+]` tags from generated answer, verify 100% belong to retrieved chunk IDs, and check lexical/semantic entailment per claim sentence.
3. **MRR & NDCG@K**: Compute `mrr = mean(1.0 / first_relevant_rank)` and `ndcg = dcg / idcg`, penalizing systems that bury the right chunk at rank 5 instead of rank 1.

---

## Lesson 09 — Prompt Engineering, Structured Outputs, Function Calling
1. **Pydantic Argument Coercion & Rejection**: Wrap `ToolCall.model_validate_json(raw)` inside `try/except ValidationError`, returning the validation message back to the agent as a self-correction observation.
2. **Few-Shot Format Anchoring**: Provide 2 concrete JSON input/output examples inside the system prompt; zero-shot fails edge formatting far more often than 2-shot examples.
3. **Deterministic Tool Sandbox**: Enforce allowlisted function dispatch dictionary (`TOOLS[name](**validated.model_dump())`) instead of `eval()` or dynamic `getattr()`.

---

## Lesson 10 — Agent Workflows, Planning, Memory, and State
1. **Cycle Detection Guard**: Hash `(tool_name, sorted_args)` into a `visited_actions` set; abort or force reflection if the identical call repeats twice consecutively.
2. **Sliding-Window + Summary Memory**: Keep the latest 4 raw messages verbatim and compress older turns into a running structured JSON state summary to bound prompt tokens.
3. **Step & Token Budget Termination**: Track `steps <= max_steps` and `tokens_used <= max_tokens`; return partial grounded state with `status="budget_exhausted"` on limit breach.

---

## Lesson 11 — Multi-Agent, Human-in-the-Loop, and MCP Fundamentals
1. **HITL Approval Gate**: Annotate high-impact tools (`transfer_funds`, `delete_record`) with `requires_approval=True`; pause execution in `"PENDING_APPROVAL"` state until an explicit signed approval boolean arrives.
2. **Supervisor vs Peer Routing**: A supervisor centralizes routing decisions cleanly for bounded workflows (`researcher -> writer -> reviewer`), making debugging and audit logging deterministic.
3. **JSON-RPC MCP Tool Schema**: Export `{"name": ..., "description": ..., "inputSchema": Model.model_json_schema()}` directly from Pydantic models so schema and validation stay synchronized.

---

## Lesson 12 — Observability, Security, Prompt Injection, and Cost Optimization
1. **Injection Canary Detector**: Flag retrieved chunks matching instruction patterns (`ignore previous instructions`, `system prompt`, `exfiltrate`) before inserting them into `<retrieved_data>` delimiters.
2. **Semantic Response Cache**: Hash exact normalized queries or look up cosine similarity $\ge 0.96$ against cached FAQ embeddings to serve verified answers at zero LLM cost.
3. **Span Trace Profiler**: Log `{trace_id, step, component, latency_ms, input_tokens, output_tokens, cost_usd}` per hop so retrieval latency vs generation cost bottlenecks are measurable.
