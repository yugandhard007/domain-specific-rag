# Domain-Specific RAG over the Hugging Face Docs

A production-style retrieval-augmented generation (RAG) pipeline that answers questions about the Hugging Face ecosystem (Transformers, Datasets, Gradio, Optimum, …) from its documentation. It **cites its sources, refuses when the docs don't contain the answer, and measures itself.**

**Walk-through:** a short captioned tour of this case study ([full video](assets/walkthrough.mp4)).

![Walk-through](assets/walkthrough.gif)

![Milvus](https://img.shields.io/badge/Milvus_Lite-vector_DB-00A1EA) ![BGE](https://img.shields.io/badge/BAAI%2Fbge--small--en--v1.5-embeddings-orange) ![Qwen](https://img.shields.io/badge/Qwen2.5--1.5B--Instruct-generator-6f42c1) ![CPU/GPU](https://img.shields.io/badge/runs_on-CPU_or_GPU-555)

## Architecture
```
HF docs (2,647 pages) ─► sliding-window chunker (1000 chars / 200 overlap, lineage metadata)
   ─► bge-small-en-v1.5 (384-d, batched, L2-normalised) ─► Milvus collection (inner product = cosine)
   ─► retriever (top-k, score threshold, source filters)
   ─► Qwen2.5-1.5B-Instruct with a grounded prompt ─► guardrails ─► answer + [n] citations
   ─► evaluation: precision@k · recall@k · MRR · hit@k · LLM-judged relevance & hallucination
```

## What makes it more than a demo
| Concern | How it's handled |
|---|---|
| **Out-of-scope questions** | Three guardrail layers: (1) refuse when no chunk clears the retrieval score threshold, which costs no LLM call; (2) the prompt tells the model to give a fixed "insufficient information" answer; (3) post-checks flag degenerate output and **numbers that don't appear in the context** |
| **Noisy corpus** | Found that changelogs and translated READMEs outrank real guide pages for broad questions, so they're fixed with a retrieval-side source filter rather than prompt tweaks |
| **Honest evaluation** | 12-question labelled test set (10 answerable plus 2 designed to trigger refusals), plus 150 automatic self-retrieval queries. Thresholds were **declared before looking at results**, and each failure is diagnosed as retrieval, generation or guardrail |
| **Small-model reality** | The memory-aware loader picks fp32 or bf16, or falls back to 0.5B, based on free RAM and a measured tokens/s probe. A lexical attribution fallback covers missing citations |
| **Reproducibility** | Idempotent collection setup, an insert count verified against the chunk count, a persistence check, checkpoint lines after every stage, and a run manifest |
| **Secrets** | Nothing is hard-coded. `get_secret()` reads from the environment or an untracked `secrets.env`, and every key is optional |

## Results
From the latest full run (Colab, Tesla T4 GPU, Qwen2.5-1.5B-Instruct in float16). The notebook in this repo is saved **with all outputs**, so every number below can be checked cell by cell.

| Check | Result |
|---|---|
| Index | 500 docs → 5,535 chunks → 5,535 vectors inserted and verified (384-d, inner product) |
| Retrieval, self-retrieval (200 chunks) | Hit@1 0.78 · Hit@5 0.915 · Hit@10 0.945 |
| Retrieval, labelled set (12 questions) | MRR 0.80 · precision@3 0.50 · doc-level hit@5 0.80 |
| Retrieval latency (embed + search, top-5) | median 17.7 ms · p95 21.3 ms |
| Guardrails | out-of-scope and unanswerable questions refused **100%** (score threshold 0.655) |
| Answer quality (LLM judge, answered questions) | relevance 0.75 · hallucination **0.00** · unsupported numbers 0 |
| Generation latency | median 3.2 s per answer |
| Pre-declared quality thresholds passed | **6 / 8** |

The two misses are both retrieval recall on broad questions: normalised recall@5 is 0.42 against a 0.50 target, and doc-level hit@5 is 0.80 against 0.90. The per-query diagnosis in Stage 5 shows these questions have many relevant pages (median 11 chunks), so the next step is hybrid (BM25 + dense) retrieval or a re-ranker, not a bigger generator.

## Run it
```bash
pip install -r requirements.txt
# optional: export HF_TOKEN=...   (faster model downloads)
# optional: export OPENAI_API_KEY=... (enables the Opik LLM-judge cell)
jupyter notebook notebooks/rag_huggingface_docs.ipynb
```
On a CPU it takes about 20 minutes end to end: ~5 min for embeddings, ~2 min to download the model, ~4 min for generation tests and ~9 min for evaluation. If the kernel is interrupted, the evaluation stage resumes from disk.

## Design trade-offs
- **bge-small vs bge-base/large:** 3 to 10× faster with a smaller index, for a few points of retrieval quality. `EMBEDDING_DIM` is read from the model, so swapping it is a one-line change.
- **Qwen2.5-1.5B vs Phi-3-mini (3.8B):** fits a CPU box with interactive latency. The cost is weaker citation compliance, which the attribution fallback mitigates. On a GPU, a 7B model or an API model is the better choice.
- **1000 / 200 chunking:** about 200 to 250 tokens, well inside BGE's 512-token limit, with 20% overlap so sentences survive the boundaries.

## Repository structure
```
├── notebooks/rag_huggingface_docs.ipynb   # 7 parts: setup → chunking → vectors → retrieval → generation → evaluation → manifest
├── data/README.md                         # corpus source
└── requirements.txt · LICENSE
```

## Tech stack
Python · sentence-transformers · Milvus Lite (pymilvus) · Hugging Face Transformers · Qwen2.5 · PyTorch · Opik (optional)

---
**Yugandhar Dhande** · [LinkedIn](https://www.linkedin.com/in/yugandhar-dhande/) · [GitHub](https://github.com/yugandhard007)
