# Module 10 Assessment Solutions

1. **Unicode Normalization and Khmer Segmentation**:
   - `NFD` decomposes characters into base code points plus canonical combining marks (e.g., `é` `U+00E9` $\to$ `e` `U+0065` + `\u0301`), whereas `NFC` recomposes canonical pairs into single precomposed code points. Without normalizing first, identical-looking strings fail exact equality, hashing, and vocabulary lookups.
   - Khmer does not use ASCII spaces between words (spaces mark clause/phrase pauses), so `.split()` returns entire clauses as single tokens. Moreover, Khmer characters stack vertically via the subscript sign `Coeng` (`U+17D2`) plus dependent vowels (`U+17B6`–`U+17C5`) and diacritics (`U+17C6`–`U+17D1`). Splitting by code points breaks orthographic clusters; segmenting first into syllable clusters and then applying longest-match / statistical word segmentation—after stripping/normalizing optional `U+200B` ZWSP—preserves valid linguistic boundaries.

2. **TF-IDF and N-Gram Perplexity**:
   - With smoothed IDF: $\text{idf}(t) = \ln\!\left(\frac{1 + 100}{1 + 25}\right) + 1 = \ln\!\left(\frac{101}{26}\right) + 1 \approx 1.3570 + 1 = 2.3570$. With sublinear TF $1 + \ln(3) \approx 2.0986$, score $= 2.0986 \times 2.3570 \approx 4.946$. (With raw TF $= 3$, $3 \times 2.3570 \approx 7.071$; with normalized TF $= 3/30 = 0.1$, $0.1 \times 2.3570 \approx 0.2357$.)
   - If any unseen bigram $(w_{i-1}, w_i)$ in the test sequence has $P(w_i \mid w_{i-1}) = 0$, then $\ln P = -\infty$, making the cross-entropy $-\frac{1}{M}\sum \ln P = +\infty$ and perplexity $\exp(+\infty) = \infty$. Add-$k$ (Laplace), interpolation, or Kneser-Ney smoothing assigns non-zero probability mass to unseen events.

3. **Word2Vec SGNS vs GloVe vs FastText**:
   - **SGNS** is a predictive local-window log-bilinear binary classifier maximizing $\ln \sigma(u_o^\top v_c) + \sum_{k=1}^K \mathbb{E}_{w_k \sim P_n}[\ln \sigma(-u_{w_k}^\top v_c)]$, iterating over corpus pairs.
   - **GloVe** directly factorizes global log co-occurrence counts $X_{ij}$ via weighted least squares: $J = \sum_{i,j} f(X_{ij})\left(w_i^\top \tilde{w}_j + b_i + \tilde{b}_j - \ln X_{ij}\right)^2$, combining global matrix statistics with local context.
   - **FastText** represents each word $w$ as the sum (or average) of its character $n$-gram vectors $v_w = \sum_{g \in \mathcal{G}_w} z_g$. Unseen OOV words or morphological/misspelled variants share character $n$-grams with known words and still receive meaningful embeddings.

4. **Vanishing Gradients in BPTT vs LSTM Gates**:
   - By the chain rule across $T - k$ steps, $\frac{\partial L_T}{\partial h_k} = \frac{\partial L_T}{\partial h_T} \prod_{t=k+1}^T \frac{\partial h_t}{\partial h_{t-1}}$, where $\frac{\partial h_t}{\partial h_{t-1}} = \text{diag}(1 - h_t^2)\, W_{hh}$. Because $|1 - h_t^2| \le 1$, if the largest singular value $\sigma_{\max}(W_{hh}) < 1$, the product decays exponentially to $0$ (vanishing gradients, losing long-range dependencies); if $\sigma_{\max}(W_{hh}) > 1$ in unsaturated regions, gradients explode exponentially (mitigated via norm clipping).
   - In an LSTM, $\frac{\partial c_t}{\partial c_{t-1}} \approx \text{diag}(f_t)$ (plus smaller gate-derivative terms). When the forget gate $f_t \approx 1$, the Jacobian is near the identity, allowing error signals to flow additively across many timesteps without squashing.

5. **Seq2Seq Attention and Evaluation Metrics**:
   - **Bahdanau (additive)** uses a learned 1-hidden-layer MLP $v_a^\top \tanh(W_s s_{t-1} + W_h h_i)$ over the previous decoder state $s_{t-1}$ and encoder states $h_i$, allowing flexible dimension mismatch and non-linear alignment. **Luong (dot-product)** computes $s_t^\top h_i$ (or $s_t^\top W_a h_i$) using the current decoder state $s_t$, requiring fewer parameters and faster matrix multiplication.
   - **BLEU** clips candidate $n$-gram counts at the maximum reference count so repeating `"the the the"` cannot artificially inflate precision, and multiplies by a brevity penalty $\text{BP} = \min(1, \exp(1 - r/c))$ so overly short translations are penalized.
   - **CRF/Viterbi** models transition scores $A_{y_{t-1}, y_t}$ between adjacent BIO tags, preventing illegal sequences like `O -> I-PER` that independent per-token softmax classifiers frequently produce.
