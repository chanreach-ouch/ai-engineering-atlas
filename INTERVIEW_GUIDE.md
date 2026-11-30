# Technical Interview Guide — AI Engineering: Zero to Advanced

Use this guide alongside Section 12 of every notebook to prepare for **Data Scientist**, **ML Engineer**, **AI/LLM Engineer**, **CV Engineer**, **Data Engineer**, and **Financial Data Scientist** interviews.

## Core Pillars Tested in Technical Interviews
1. **Mathematics & Optimization**: Why does L1 regularization induce sparsity while L2 shrinks weights smoothly? Why do we scale dot-product attention by $1/\sqrt{d_k}$? Derive gradient descent for logistic regression.
2. **Data Leakage & Experiment Design**: How do you prevent leakage in imputation, scaling, target encoding, and SMOTE? When must you use `GroupKFold` or walk-forward validation instead of `KFold`?
3. **Classical ML Trade-offs**: Random Forest (variance reduction via bagging + feature subsampling) vs Gradient Boosting (sequential bias reduction). Linear vs tree models on extrapolation and tabular data.
4. **Deep Learning & Transformers**: Why residual connections and LayerNorm stabilize deep networks. Pre-LN vs Post-LN. BPE tokenization vs character/word level. KV cache memory scaling $O(B \cdot L \cdot n_{\text{layers}} \cdot d_{\text{model}})$.
5. **RAG, Agents & MLOps**: Hybrid BM25 + dense retrieval + cross-encoder reranking. Measuring faithfulness vs retrieval recall. Mitigating prompt injection with least-privilege tool boundaries. Monitoring data drift (PSI/KS) vs concept drift.
6. **System Design Prompts**: Design an end-to-end fraud detection pipeline under 50 ms latency, or a Khmer document OCR & extraction service, or a financial cash-flow forecasting dashboard with prediction intervals.
