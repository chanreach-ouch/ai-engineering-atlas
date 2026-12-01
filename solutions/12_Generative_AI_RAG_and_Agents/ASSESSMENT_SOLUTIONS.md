# Module 12 Assessment Solutions

## Part A
1. **Reparameterization Trick**: Sampling $z \sim \mathcal{N}(\mu, \sigma^2)$ directly is stochastic and has zero pathwise derivative w.r.t. $\mu, \sigma$. Writing $z = \mu + \sigma \odot \varepsilon$ with external $\varepsilon \sim \mathcal{N}(0, I)$ turns $z$ into a deterministic differentiable function of $(\mu, \sigma)$, enabling standard backpropagation.
2. **GAN vs DDPM**: GANs solve a non-stationary two-player minimax saddle-point game where the generator can collapse onto one fooling mode (mode collapse) or oscillate as discriminator gradients saturate. Diffusion models train with a stationary L2 denoising regression objective against known Gaussian noise at randomly sampled $t$, yielding stable loss convergence and high mode coverage at the cost of slower iterative sampling.
3. **Why RRF Needs No Calibration**: BM25 scores lie on an unbounded scale ($0 \dots 40+$) depending on IDF and document length, while cosine similarity sits in $[-1, 1]$ or $[0.3, 0.9]$. Summing raw scores lets one scale dominate; RRF converts each list to reciprocal ranks $\frac{1}{k + r_i}$, making fusion invariant to monotonic score rescaling.
4. **Indirect Prompt Injection**: Adversarial text embedded inside an ingested webpage, email, or PDF gets retrieved into the agent's context and mistaken for system instructions, hijacking privileged tools (e.g., exfiltrating data). Mitigation separates untrusted retrieved data from system directives, enforces strict Pydantic argument allowlists, denies high-risk tool actions without human-in-the-loop (HITL) approval, and strips/sanitizes instruction-like markers.

## Part B
5. **Diagonal Gaussian KL**:
   $$D_{\text{KL}}(\mathcal{N}(\mu, \sigma^2) \| \mathcal{N}(0, I)) = -\frac{1}{2} \sum_{j=1}^d \left(1 + \log(\sigma_j^2) - \mu_j^2 - \sigma_j^2\right)$$
6. **Forward Diffusion Closed Form**:
   - $\alpha_1 = 1 - 0.02 = 0.98$, $\alpha_2 = 1 - 0.04 = 0.96$.
   - $\bar{\alpha}_2 = \alpha_1 \alpha_2 = 0.98 \times 0.96 = 0.9408$.
   - $x_2 = \sqrt{0.9408}\,x_0 + \sqrt{1 - 0.9408}\,\varepsilon \approx 0.9699\,x_0 + 0.2433\,\varepsilon$.
7. **RRF Comparison ($k=60$)**:
   - Doc A (ranks 1 and 4): $\frac{1}{61} + \frac{1}{64} = 0.016393 + 0.015625 = 0.032018$.
   - Doc B (ranks 2 and 2): $\frac{1}{62} + \frac{1}{62} = 0.032258 > 0.032018$ — Doc B wins slightly by being consistently near the top in both systems!

## Part C
8. Use `class TransferArgs(BaseModel): amount: float = Field(gt=0, le=10000); recipient: str` + `TOOL_REGISTRY = {"check_balance": ...}` + explicit `max_steps` termination guard and `PermissionError` on unknown tool names.
9. Iterate queries, check `any(gold in top_k)` for Recall@K, `1 / rank` for MRR, and verify every `[chunk_id]` cited in the answer belongs to the retrieved context set and shares factual overlap with supporting tokens.
