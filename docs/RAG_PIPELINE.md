# RAG Pipeline — Architecture & Chunk Overlap Guide

## Overview

Retrieval-Augmented Generation (RAG) addresses a fundamental limitation of LLMs: their knowledge is frozen at training time and they cannot access private or real-time data. RAG solves this by retrieving relevant passages from an external knowledge base at inference time and injecting them into the prompt before generation.

```
User Query
    │
    ▼
┌─────────────────────────────────────────────────────────┐
│  RETRIEVAL                                              │
│  ┌──────────┐   embed    ┌──────────┐   top-k search   │
│  │  Query   │ ─────────► │  FAISS   │ ───────────────► │
│  └──────────┘            │  Index   │                  │
│                          └──────────┘   Retrieved      │
│                               ▲          Chunks        │
│                               │               │        │
│                          ┌──────────┐         │        │
│                          │ Embedded │         │        │
│                          │  Chunks  │         │        │
│                          └──────────┘         │        │
└───────────────────────────────────────────────┼────────┘
                                                │
                                                ▼
                                        ┌──────────────┐
                                        │  GENERATION  │
                                        │   (Gemini)   │
                                        └──────────────┘
                                                │
                                                ▼
                                           Final Answer
```

---

## Pipeline Stages

### 1. Document Loading

Raw documents (`.txt`, `.pdf`, etc.) are loaded into memory as plain strings. The `load_documents()` function in `rag_pipeline.py` accepts a list of file paths and returns a list of raw text strings.

**Key point:** Load each logical document separately. This lets you tag metadata (author, date, source URL) per document for filtered retrieval later.

---

### 2. Chunking with Overlap

This is the most consequential design decision in a RAG pipeline.

#### Why chunk at all?

Embedding models have a maximum token context (typically 512–8192 tokens). Even when the limit is large, embedding an entire 50-page document into a single vector averages out the semantics — the resulting vector represents everything and nothing precisely. Smaller, focused chunks produce embeddings that are tightly centred on a specific idea, making similarity search far more accurate.

#### The chunk boundary problem

Naive chunking splits text at fixed intervals with no regard for content boundaries. A chunk boundary might fall:

- In the middle of a sentence
- Between a premise and its conclusion
- Between a definition and its explanation

When the boundary slices through an idea, neither of the resulting chunks fully captures it. A query targeting that idea retrieves a partial, incomplete chunk — the generated answer is then either wrong or vague.

#### How overlap solves it

Overlap repeats the tail of chunk *n* at the head of chunk *n+1*:

```
Original text (40 chars):
  "The quick brown fox jumps over the lazy dog"

chunk_size=20, chunk_overlap=5:

  Chunk 1: "The quick brown fox "      ← ends with "fox "
  Chunk 2: "n fox jumps over the"      ← starts with "n fox" (shared)
  Chunk 3: "r the lazy dog"            ← starts with "r the" (shared)
```

Any information that sits at a boundary is now fully contained in at least one chunk. The retriever can find it regardless of where the boundary fell.

#### Overlap parameter selection

| Parameter | Effect | Typical value |
|---|---|---|
| `chunk_size` | Length of each chunk in characters | 256 – 1024 |
| `chunk_overlap` | Characters shared between adjacent chunks | 20 – 30% of `chunk_size` |

This project uses `chunk_size=512` and `chunk_overlap=128` (25%). This is a well-tested starting point for English prose.

**Increase overlap when:**
- Documents are dense technical writing with long sentences
- You see retrieval misses on queries that should match
- Chunk size is small (≤ 256 chars)

**Decrease overlap when:**
- Storage or embedding cost is a concern
- Documents have very short, self-contained paragraphs
- Chunk size is large (≥ 1024 chars)

#### The splitter: `RecursiveCharacterTextSplitter`

This project uses LangChain's `RecursiveCharacterTextSplitter`, which attempts separators in order: `["\n\n", "\n", ". ", " ", ""]`. It prefers paragraph breaks, falls back to sentence breaks, and only falls back to mid-word splitting as a last resort. This keeps semantic units intact.

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=512,
    chunk_overlap=128,
    separators=["\n\n", "\n", ". ", " ", ""],
)
chunks = splitter.split_text(document_text)
```

---

### 3. Embedding

Each chunk is converted to a dense vector using **Gemini `text-embedding-004`** (768 dimensions). The embedding model is task-aware:

| `task_type` | When to use |
|---|---|
| `RETRIEVAL_DOCUMENT` | Embedding chunks for indexing |
| `RETRIEVAL_QUERY` | Embedding the user's query at retrieval time |
| `SEMANTIC_SIMILARITY` | Symmetric similarity (not asymmetric search) |

Using the correct task type is important. Asymmetric retrieval models are fine-tuned so that a short query embedding is close to the relevant document embeddings even though they are different lengths and styles.

---

### 4. Vector Index (FAISS)

FAISS (`IndexFlatIP`) performs exact inner-product search over the chunk embeddings. When vectors are L2-normalised before indexing, inner product equals cosine similarity:

```
cosine_similarity(a, b) = a · b   (when ||a|| = ||b|| = 1)
```

L2-normalisation is applied both at index time (chunks) and at query time (query vector) before search.

For very large corpora (millions of documents), `IndexIVFFlat` or `IndexHNSWFlat` can be used for approximate nearest-neighbour search with much lower latency.

---

### 5. Retrieval

The query is embedded with `task_type="RETRIEVAL_QUERY"` and the top-*k* nearest chunks are returned. This project defaults to `top_k=4`.

**Choosing top-k:**
- Too low → relevant context may be missed
- Too high → the prompt bloats with noise, reducing answer quality

A good heuristic is to retrieve slightly more than you need (`top_k=5-8`), then apply a re-ranker (e.g. a cross-encoder) to select the best 3-4 before passing to the generator.

---

### 6. Generation

Retrieved chunks are concatenated into a structured context block and injected into the Gemini prompt:

```
CONTEXT:
[Chunk 1 | score=0.91]
...chunk text...

---

[Chunk 2 | score=0.87]
...chunk text...

QUESTION: <user question>

ANSWER:
```

The system instruction explicitly tells the model to answer using only the provided context and to state when the answer is not there. This prevents hallucination by grounding the model in retrieved evidence.

---

## Impact of Chunk Overlap on Retrieval Quality

The table below summarises empirical patterns observed when tuning overlap:

| Overlap ratio | Retrieval recall | Index size | Answer quality |
|---|---|---|---|
| 0% | ❌ Misses boundary-spanning content | Smallest | Gaps for multi-sentence facts |
| 10-15% | ⚠️ Partial improvement | Small | Better, still some gaps |
| 20-30% | ✅ Good recall | Moderate | Strong for most queries |
| 50%+ | ✅ Very high recall | Large | Marginal gain, rising cost |

The 20-30% range offers the best quality-to-cost ratio for general English text. Specialised domains (legal, medical, code) may benefit from tuning this independently.

---

## Configuration Reference

All parameters are set at the top of `rag_pipeline.py`:

```python
CHUNK_SIZE    = 512    # Characters per chunk
CHUNK_OVERLAP = 128    # Characters shared between adjacent chunks (25%)
TOP_K         = 4      # Chunks retrieved per query
EMBEDDING_MODEL   = "models/text-embedding-004"
GENERATION_MODEL  = "gemini-1.5-flash"
```

---

## Running the Demo

```bash
# From the project root
python rag_pipeline.py
```

The demo runs entirely in-memory: it writes a small built-in text to a temporary file, indexes it, and answers three questions to exercise the full pipeline.

---

## Extending the Pipeline

**Add PDF support:**
```python
import pdfplumber

def load_pdf(path: str) -> str:
    with pdfplumber.open(path) as pdf:
        return "\n\n".join(page.extract_text() or "" for page in pdf.pages)
```

**Add metadata filtering:**
Store `(chunk_text, metadata_dict)` pairs. Filter by metadata before similarity search using FAISS ID maps or a metadata-aware store like ChromaDB.

**Add a re-ranker:**
Use a cross-encoder (e.g. `sentence-transformers/cross-encoder/ms-marco-MiniLM-L-6-v2`) to re-score retrieved chunks before generation. This typically adds 5-15% answer accuracy at a small latency cost.
