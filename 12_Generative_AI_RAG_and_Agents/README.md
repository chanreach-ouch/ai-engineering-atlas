# Module 12 — Generative AI, RAG, and Agents

## Module Overview
This module spans **deep generative modeling** (VAEs, GANs, Diffusion Models, Multimodal CLIP contrast), **production Retrieval-Augmented Generation (RAG)** (dense/ANN indexing, chunking, BM25 + dense hybrid RRF retrieval, citation grounding, faithfulness evaluation), and **agentic AI systems** (structured Pydantic tool-calling, ReAct planning & memory, multi-agent HITL & MCP interfaces, observability, prompt-injection defense, and token cost control).

## Learning Objectives
1. Derive and implement from scratch the **ELBO/VAE reparameterization**, **GAN minimax game**, **DDPM forward/reverse noise schedule**, and **CLIP symmetric InfoNCE** loss.
2. Implement exact & approximate vector search (**IVF/LSH/HNSW intuition** in NumPy with optional `faiss` wrapper), metadata-aware chunkers, **BM25 + RRF hybrid search**, and retrieval/citation evaluation (**Recall@K**, **MRR**, **Faithfulness**).
3. Engineer deterministic **Pydantic tool-calling loops**, **ReAct state machines**, **multi-agent HITL workflows**, **MCP tool schemas**, and **prompt-injection guardrails** without external paid LLM API keys.
4. Ship an end-to-end **Khmer & English RAG + Tool-Calling Assistant** mini-project.

## Prerequisites
- [Module 08 — Deep Learning and PyTorch](../08_Deep_Learning_and_PyTorch/README.md)
- [Module 10 — Natural Language Processing](../10_Natural_Language_Processing/README.md)
- [Module 11 — Transformers and LLMs](../11_Transformers_and_LLMs/README.md)

## Recommended Study Order
1. `01_Autoencoders_and_Variational_Autoencoders.ipynb`
2. `02_Generative_Adversarial_Networks.ipynb`
3. `03_Diffusion_Models_Forward_Reverse_Denoising.ipynb`
4. `04_Multimodal_AI_and_Vision_Language_Models.ipynb`
5. `05_Embeddings_Cosine_Similarity_and_ANN_FAISS_pgvector_Qdrant.ipynb`
6. `06_Document_Ingestion_Chunking_and_Metadata_Filtering.ipynb`
7. `07_Sparse_BM25_Dense_Hybrid_Search_and_Reranking.ipynb`
8. `08_Query_Rewriting_Context_Citations_and_RAG_Evaluation.ipynb`
9. `09_Prompt_Engineering_Structured_Outputs_Function_Calling.ipynb`
10. `10_Agent_Workflows_Planning_Memory_and_State.ipynb`
11. `11_Multi_Agent_HITL_and_MCP_Fundamentals.ipynb`
12. `12_Agent_Observability_Security_Prompt_Injection_Cost.ipynb`
13. `13_Mini_Project_Khmer_English_RAG_Agent_Assistant.ipynb`

## Module Completion Checklist
- [ ] Completed all 12 core lessons and exercises (checked against [EXERCISE_SOLUTIONS.md](../solutions/12_Generative_AI_RAG_and_Agents/EXERCISE_SOLUTIONS.md)).
- [ ] Completed [13_Mini_Project_Khmer_English_RAG_Agent_Assistant.ipynb](13_Mini_Project_Khmer_English_RAG_Agent_Assistant.ipynb).
- [ ] Passed [ASSESSMENT.md](ASSESSMENT.md) and checked [ASSESSMENT_SOLUTIONS.md](../solutions/12_Generative_AI_RAG_and_Agents/ASSESSMENT_SOLUTIONS.md).

## References
- Kingma & Welling (2014), *Auto-Encoding Variational Bayes*.
- Goodfellow et al. (2014), *Generative Adversarial Nets*.
- Ho, Jain & Abbeel (2020), *Denoising Diffusion Probabilistic Models*.
- Radford et al. (2021), *Learning Transferable Visual Models From Natural Language Supervision* (CLIP).
- Lewis et al. (2020), *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*.
- Yao et al. (2023), *ReAct: Synergizing Reasoning and Acting in Language Models*.
