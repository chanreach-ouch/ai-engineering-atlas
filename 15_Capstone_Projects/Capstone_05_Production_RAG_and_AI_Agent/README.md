# Capstone 05 — Production RAG and AI Agent

## Problem Statement & Business Requirements
Enterprise customer & compliance assistants require grounded answers cited directly to verified evidence chunks (`[C_id]`), safe tool-calling execution with schema bounds, and automated protection against **indirect prompt injection** buried inside retrieved documents.

## Architecture Diagram
```mermaid
flowchart LR
    A["User Query + Lang/Year Metadata"] --> B["BM25 + Char-Dense RRF Retriever"]
    B --> C["Prompt-Injection Quarantine Filter"]
    C --> D["Pydantic Tool Dispatch + Grounded Synthesizer"]
    D --> E["Citation Audit + FastAPI /ask Endpoint"]
```

## Dataset Documentation
Operates offline on a synthetic bilingual banking knowledge base (`KB_DOCS` including Khmer & English policies, expired 2023 records, and an adversarial prompt-injection trap).

## Deployment & Testing
```bash
pytest 15_Capstone_Projects/Capstone_05_Production_RAG_and_AI_Agent/tests
```

## Limitations & Portfolio Value
- Deterministic rule/extractive synthesizer avoids paid external LLM dependencies so CI tests run cleanly in milliseconds; swapping in any OpenAI/Anthropic/vLLM generator client preserves the exact retriever, firewall, Pydantic tool router, and citation auditor!
