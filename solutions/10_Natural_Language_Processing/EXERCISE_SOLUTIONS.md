# Module 10 Exercise Solutions — Natural Language Processing

> Solutions correspond to **Beginner**, **Intermediate**, and **Advanced** exercises across Lessons 01–10 in `10_Natural_Language_Processing/`.

---

## Lesson 01 — Text Preprocessing, Unicode, and Khmer Challenges
1. **`count_script_chars(text)`**:
   ```python
   import unicodedata

   def count_script_chars(text: str) -> dict[str, int]:
       norm = unicodedata.normalize("NFC", text)
       counts = {"ascii": 0, "khmer": 0, "other": 0}
       for ch in norm:
           if "\u0000" <= ch <= "\u007f":
               counts["ascii"] += 1
           elif "\u1780" <= ch <= "\u17ff":
               counts["khmer"] += 1
           else:
               counts["other"] += 1
       return counts
   ```
2. **`backward_longest_match(text, lexicon)`**:
   ```python
   def backward_longest_match(text: str, lexicon: set[str]) -> list[str]:
       tokens = []
       end = len(text)
       while end > 0:
           matched = None
           for start in range(0, end):
               cand = text[start:end]
               if cand in lexicon:
                   matched = cand
                   break
           if matched:
               tokens.append(matched)
               end -= len(matched)
           else:
               tokens.append(text[end - 1 : end])
               end -= 1
       return list(reversed(tokens))
   ```
3. **Khmer-to-ASCII Numeral Normalizer**: Use `text.translate(str.maketrans("០១២៣៤៥៦៧៨៩", "0123456789"))` after `unicodedata.normalize("NFC", text)` so Khmer digits collapse into ASCII digits without mutating letters or subscripts.

---

## Lesson 02 — Tokenization, Stemming, and Lemmatization
1. **`tokenizer_fertility(tokenizer_fn, docs)`**:
   ```python
   def tokenizer_fertility(tokenizer_fn, docs: list[str]) -> float:
       words = sum(len(d.split()) for d in docs)
       pieces = sum(len(tokenizer_fn(d)) for d in docs)
       return float(pieces / max(words, 1))
   ```
2. **`ScratchBPE.encode_with_ids(text)`**: Build sorted piece vocab from all initial characters + learned merge tokens, reserve `0` for `"<UNK>"`, and return `[self.piece2id.get(p, 0) for p in self.tokenize(text)]`.
3. **WordPiece Merge Score**: Replace `max(pair_counts, key=pair_counts.get)` with `max(pair_counts, key=lambda p: pair_counts[p] / (sym_counts[p[0]] * sym_counts[p[1]]))`. WordPiece prioritizes tight mutual collocations (rare characters that almost always appear together) before ultra-frequent pairs.

---

## Lesson 03 — Bag of Words, TF-IDF, and N-Grams
1. **`top_k_terms(doc, vectorizer, k=3)`**: Transform `[doc]` into dense row `v`, extract `order = np.argsort(-v)[:k]`, and return `[(vectorizer.vocab_[i], float(v[i])) for i in order if v[i] > 0]`.
2. **Interpolated `TrigramLanguageModel`**: Compute $P(w_t \mid w_{t-2}, w_{t-1}) = \lambda_3 P_{\text{MLE}}(w_t \mid w_{t-2}, w_{t-1}) + \lambda_2 P_{\text{MLE}}(w_t \mid w_{t-1}) + \lambda_1 P_{\text{MLE}}(w_t)$ (e.g., $\lambda = (0.2, 0.3, 0.5)$); back-off probability from bigrams/unigrams lowers out-of-context perplexity sharply on held-out text.
3. **BM25 TF Saturation**:
   ```python
   def bm25_tf(tf: float, doc_len: int, avgdl: float, k1: float = 1.5, b: float = 0.75) -> float:
       return float((tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * (doc_len / max(avgdl, 1e-12)))))
   ```
   Unlike linear TF, BM25 saturates asymptotically toward $k_1 + 1 = 2.5$.

---

## Lesson 04 — Text Classification and Sentiment Analysis
1. **Log-Sum-Exp `predict_proba(X)`**:
   ```python
   def predict_proba(self, X: np.ndarray) -> np.ndarray:
       log_joint = X @ self.log_likelihood_.T + self.log_prior_
       m = np.max(log_joint, axis=1, keepdims=True)
       exps = np.exp(log_joint - m)
       return exps / np.sum(exps, axis=1, keepdims=True)
   ```
2. **Laplace Smoothing Grid ($\alpha \in \{0.01, 0.1, 1.0, 5.0\}$)**: Too little smoothing ($\alpha=0.01$) over-penalizes rare words seen once; too much ($\alpha=5.0$) flattens discriminative probabilities toward uniform.
3. **L1 Subgradient Descent**: Add `l1 * np.sign(self.W)` instead of `l2 * self.W` inside gradient updates (or soft-threshold with proximal step `np.sign(w) * np.maximum(0, np.abs(w) - lr * l1)`); proximal thresholding produces exact zeros rather than near-zero oscillation.

---

## Lesson 05 — Word Embeddings: Word2Vec, CBOW, and Skip-Gram
1. **`analogy_query(a, b, c, emb, vocab, word2id)`**:
   ```python
   def analogy_query(a: str, b: str, c: str, emb: np.ndarray, vocab: list[str], word2id: dict[str, int]):
       target = emb[word2id[b]] - emb[word2id[a]] + emb[word2id[c]]
       target = target / max(np.linalg.norm(target), 1e-12)
       sims = emb @ target
       excl = {word2id[a], word2id[b], word2id[c]}
       best = max((i for i in range(len(vocab)) if i not in excl), key=lambda i: sims[i])
       return vocab[best], float(sims[best])
   ```
2. **CBOW Gradient Step**: Compute $\bar{\mathbf{v}} = \frac{1}{|C|} \sum_{j \in C} \mathbf{W}_{j,:}$, evaluate SGNS loss and gradient $\mathbf{g}_{\bar{\mathbf{v}}}$ against true center word $o$ and $K$ negatives, then distribute $\frac{1}{|C|} \mathbf{g}_{\bar{\mathbf{v}}}$ equally to every context row $\mathbf{W}_{j,:}$.
3. **Frequent-Word Subsampling**: Before forming pairs, retain token $w$ with probability $\min(1, \sqrt{t / f(w)})$ where $f(w)$ is relative frequency; dropping repeated boilerplate tokens speeds up epochs and tightens topical clustering.

---

## Lesson 06 — GloVe, FastText, and Semantic Similarity
1. **Cosine Similarity**:
   ```python
   def cosine_sim(u: np.ndarray, v: np.ndarray) -> float:
       return float((u @ v) / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-12))
   ```
2. **SIF First-Principal-Component Removal**:
   ```python
   def remove_top_pc(S: np.ndarray) -> np.ndarray:
       _, _, vt = np.linalg.svd(S - S.mean(axis=0), full_matrices=False)
       pc1 = vt[0]
       return S - np.outer(S @ pc1, pc1)
   ```
3. **AdaGrad in GloVe**: Maintain `G_W`, `G_Wt`, `G_b`, `G_bt` initialized to `np.ones_like(...)` and divide each update by `np.sqrt(G_...)`, producing much smoother convergence without step-size decay tuning.

---

## Lesson 07 — RNNs and Backpropagation Through Time
1. **Autoregressive `sample_chars`**:
   ```python
   def sample_chars(rnn, start_id: int, length: int, vocab_size: int) -> list[int]:
       h = np.zeros(rnn.Whh.shape[0])
       cur = start_id
       out = []
       for _ in range(length):
           x = np.eye(vocab_size)[cur]
           h = np.tanh(rnn.Wxh @ x + rnn.Whh @ h + rnn.bh)
           cur = int(np.argmax(rnn.Why @ h + rnn.by))
           out.append(cur)
       return out
   ```
2. **Many-to-One BPTT**: Zero out `dy` for `t < T - 1`, applying `dy = ps[T-1] - y_one_hot` only at `t == T - 1`; `dWhh` still receives gradients at all steps via `dh_next`!
3. **Truncated BPTT**: Store `h_state = h_last.detach()` at the end of every 20-token window and pass it as `h_0` into the next chunk, keeping forward memory intact while bounding backprop graph depth.

---

## Lesson 08 — LSTM, GRU, and Bidirectional Networks
1. **NumPy GRU Step**:
   ```python
   def numpy_gru_step(x_t, h_prev, W_z, W_r, W_h, b_z, b_r, b_h):
       cat = np.concatenate([h_prev, x_t])
       z = sigmoid(W_z @ cat + b_z)
       r = sigmoid(W_r @ cat + b_r)
       h_til = np.tanh(W_h @ np.concatenate([r * h_prev, x_t]) + b_h)
       return (1.0 - z) * h_prev + z * h_til
   ```
2. **Aligned Bidirectional Endpoint Concatenation**: `feat = torch.cat([out[:, -1, :H], out[:, 0, H:]], dim=-1)` captures both forward reading at the end and backward reading at the start, solving long-gap tasks in far fewer epochs.
3. **Forget-Gate Bias Initialization**: Setting `lstm.bias_ih_l0.data[H:2*H].fill_(2.0)` starts $f_t \approx \sigma(2) \approx 0.88$, preserving long-horizon memory on epoch 1.

---

## Lesson 09 — Seq2Seq, Encoder-Decoder, and Attention
1. **Bahdanau Additive Attention in NumPy**:
   ```python
   def bahdanau_attention(s_prev, H, W1, W2, v_a):
       energies = np.tanh(H @ W2.T + s_prev @ W1.T) @ v_a
       e = energies - np.max(energies)
       alpha = np.exp(e) / np.sum(np.exp(e))
       return alpha @ H, alpha
   ```
2. **Width-$k$ Beam Search**: Keep a list of `[(log_prob, token_seq, hidden_state)]`, expand top-$k$ candidates per token, score with $\log P(\text{seq}) / |\text{seq}|^{0.7}$, and retain top-$k$ until `<EOS>` or `max_steps`.
3. **Scheduled Sampling**: At step $t$, draw $u \sim \text{Uniform}(0, 1)$; feed gold token `tgt_in[:, t]` if $u < p_{\text{tf}}$, else feed `prev_logits.argmax(-1)`. Anneal $p_{\text{tf}}$ linearly from `1.0` to `0.5`.

---

## Lesson 10 — NER, Summarization, and Machine Translation
1. **`rouge_n(candidate, reference, n=2)`**: Count bigram multisets `c_ng`, `r_ng`, compute overlap `ov = sum(min(c_ng[g], r_ng[g]) for g in c_ng)`, then `P = ov / len(c_ng)`, `R = ov / len(r_ng)`, `F1 = 2*P*R / (P+R)`.
2. **Repairing Illegal BIO Transitions**: Whenever `tag.startswith("I-")` and either previous tag was `"O"` or previous entity type $\neq$ `tag[2:]`, rewrite `"I-X"` $\to$ `"B-X"`, preventing fragmented invalid spans from lowering Span F1.
3. **Embedding-Based TextRank**: Replace TF-IDF matrix rows with averaged FastText/GloVe sentence vectors (L2-normalized), build `sim = S @ S.T` clipped at $\ge 0$ with `0` diagonal, and iterate PageRank identically; semantically related sentences connect even without exact word matches.
