# Module 12 Assessment — Generative AI, RAG, and Agents

**Passing target**: $\ge 80\%$ across Conceptual, Mathematical, and Engineering checks. Reference answers are in `../solutions/12_Generative_AI_RAG_and_Agents/ASSESSMENT_SOLUTIONS.md`.

## Part A — Conceptual & Architectural (40 pts)
1. Why must a **VAE** optimize the reparameterized latent sample $z = \mu + \sigma \odot \varepsilon$ instead of sampling $z \sim \mathcal{N}(\mu, \sigma^2)$ directly inside backpropagation?
2. Contrast **GAN** training failure modes (**mode collapse**, **non-convergence**) with **DDPM Diffusion** training stability.
3. Explain why **Reciprocal Rank Fusion (RRF)** often outperforms raw linear combination of BM25 and Cosine similarity scores without score calibration.
4. Why is **indirect prompt injection** inside retrieved RAG documents more dangerous than direct user jailbreaks, and how do architectural privilege boundaries mitigate it?

## Part B — Mathematical Derivations (30 pts)
5. Derive the closed-form **KL divergence** between a diagonal Gaussian posterior $q(z|x) = \mathcal{N}(\mu, \operatorname{diag}(\sigma^2))$ and standard normal prior $p(z) = \mathcal{N}(0, I)$.
6. Given forward diffusion variance schedule $\beta_1 = 0.02, \beta_2 = 0.04$, compute $\alpha_t$, $\bar{\alpha}_2$, and the closed-form mean/std of $x_2$ given $x_0$.
7. Compute the **RRF score** ($k=60$) for a document ranked **#1** by BM25 and **#4** by Dense Cosine search vs a document ranked **#2** by both.

## Part C — Practical Engineering (30 pts)
8. Implement a schema-validated **Pydantic** tool call router (`BaseModel`) that rejects malformed negative amounts and executes only allowlisted tools with cycle/step budgets.
9. Write a deterministic **Recall@K**, **MRR**, and **Citation Grounding Check** suite over retrieved evidence chunks.
