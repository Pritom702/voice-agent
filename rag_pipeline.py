"""
RAG Pipeline with Chunk Overlap
================================
Demonstrates a production-quality Retrieval-Augmented Generation pipeline
using Google Gemini embeddings, FAISS vector store, and LangChain text
splitters with configurable chunk overlap.

Pipeline stages:
  1. Load documents  →  plain text or PDF files
  2. Split into chunks  →  RecursiveCharacterTextSplitter with overlap
  3. Embed chunks  →  Google Gemini text-embedding-004
  4. Store in FAISS  →  in-memory vector index (persist to disk optional)
  5. Retrieve  →  top-k similarity search
  6. Generate  →  Gemini 1.5 Flash with retrieved context
"""

from __future__ import annotations

import os
import pickle
import textwrap
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
import google.generativeai as genai

load_dotenv()

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
if not GEMINI_API_KEY:
    raise EnvironmentError("Set GEMINI_API_KEY in your .env file.")

genai.configure(api_key=GEMINI_API_KEY)

EMBEDDING_MODEL = "models/text-embedding-004"   # 768-dim, free tier available
GENERATION_MODEL = "gemini-1.5-flash"

# ── Chunking parameters ──────────────────────
CHUNK_SIZE = 512        # Target character length per chunk
CHUNK_OVERLAP = 128     # Characters shared between adjacent chunks (25% overlap)
# Rule of thumb: overlap ≈ 20-30% of chunk_size gives the best recall without
# too much redundancy in the retrieved context.

# ── Retrieval parameters ─────────────────────
TOP_K = 4               # Number of chunks to retrieve per query

INDEX_PATH = Path("faiss.index")
CHUNKS_PATH = Path("chunks.pkl")


# ──────────────────────────────────────────────
# 1. Document loading
# ──────────────────────────────────────────────
def load_text_file(path: str | Path) -> str:
    """Load a plain-text file and return its contents."""
    return Path(path).read_text(encoding="utf-8")


def load_documents(sources: list[str | Path]) -> list[str]:
    """
    Load multiple documents from file paths.
    Returns a list of raw text strings (one per document).
    """
    docs = []
    for src in sources:
        p = Path(src)
        if not p.exists():
            print(f"[WARN] File not found, skipping: {p}")
            continue
        print(f"[INFO] Loading: {p.name} ({p.stat().st_size // 1024} KB)")
        docs.append(load_text_file(p))
    return docs


# ──────────────────────────────────────────────
# 2. Chunking with overlap
# ──────────────────────────────────────────────
def split_documents(
    documents: list[str],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """
    Split raw documents into overlapping chunks using
    RecursiveCharacterTextSplitter.

    Why RecursiveCharacterTextSplitter?
    ------------------------------------
    It tries a hierarchy of separators [\n\n, \n, " ", ""] in order,
    so it preferentially breaks on paragraph → sentence → word → character
    boundaries. This keeps semantically coherent units together and avoids
    splitting mid-sentence wherever possible.

    Overlap strategy:
    -----------------
    Each chunk shares `chunk_overlap` characters with the next chunk.
    This ensures that information spanning a chunk boundary is fully captured
    in at least one of the two adjacent chunks.

    Example (chunk_size=20, chunk_overlap=5):
        Text:  "The quick brown fox jumps over the lazy dog"
        Chunk 1: "The quick brown fox"
        Chunk 2: "n fox jumps over th"   ← shares "n fox" with chunk 1
        Chunk 3: "ver the lazy dog"      ← shares "ver t" with chunk 2
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    all_chunks: list[str] = []
    for doc in documents:
        chunks = splitter.split_text(doc)
        all_chunks.extend(chunks)

    print(f"[INFO] Split {len(documents)} document(s) → {len(all_chunks)} chunks")
    print(f"       chunk_size={chunk_size}, chunk_overlap={chunk_overlap}")
    return all_chunks


# ──────────────────────────────────────────────
# 3. Embedding
# ──────────────────────────────────────────────
def embed_texts(texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> np.ndarray:
    """
    Embed a list of text strings using Gemini text-embedding-004.

    task_type options:
      RETRIEVAL_DOCUMENT  – for indexing chunks (optimised for asymmetric search)
      RETRIEVAL_QUERY     – for embedding user queries
      SEMANTIC_SIMILARITY – for symmetric similarity tasks
    """
    embeddings = []
    batch_size = 100  # API limit per request

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        result = genai.embed_content(
            model=EMBEDDING_MODEL,
            content=batch,
            task_type=task_type,
        )
        embeddings.extend(result["embedding"])

    arr = np.array(embeddings, dtype=np.float32)
    print(f"[INFO] Embedded {len(texts)} chunks → shape {arr.shape}")
    return arr


# ──────────────────────────────────────────────
# 4. FAISS vector store
# ──────────────────────────────────────────────
def build_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """
    Build a FAISS Inner Product (cosine) index.

    We use IndexFlatIP with L2-normalised vectors, which is equivalent to
    cosine similarity search and avoids the distance-threshold tuning that
    IndexFlatL2 requires.
    """
    # L2-normalise so inner product == cosine similarity
    faiss.normalize_L2(embeddings)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    print(f"[INFO] FAISS index built: {index.ntotal} vectors, dim={dim}")
    return index


def save_index(index: faiss.IndexFlatIP, chunks: list[str]):
    """Persist the FAISS index and chunk texts to disk."""
    faiss.write_index(index, str(INDEX_PATH))
    with open(CHUNKS_PATH, "wb") as f:
        pickle.dump(chunks, f)
    print(f"[INFO] Saved index → {INDEX_PATH}, chunks → {CHUNKS_PATH}")


def load_index() -> tuple[faiss.IndexFlatIP, list[str]]:
    """Load a previously saved FAISS index and chunk texts from disk."""
    index = faiss.read_index(str(INDEX_PATH))
    with open(CHUNKS_PATH, "rb") as f:
        chunks = pickle.load(f)
    print(f"[INFO] Loaded index with {index.ntotal} vectors")
    return index, chunks


# ──────────────────────────────────────────────
# 5. Retrieval
# ──────────────────────────────────────────────
def retrieve(
    query: str,
    index: faiss.IndexFlatIP,
    chunks: list[str],
    top_k: int = TOP_K,
) -> list[tuple[float, str]]:
    """
    Embed the query and retrieve the top_k most similar chunks.

    Returns a list of (score, chunk_text) tuples sorted by descending score.
    """
    query_embedding = embed_texts([query], task_type="RETRIEVAL_QUERY")
    faiss.normalize_L2(query_embedding)

    scores, indices = index.search(query_embedding, top_k)
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx != -1:          # -1 means no result found
            results.append((float(score), chunks[idx]))

    return results


# ──────────────────────────────────────────────
# 6. Generation
# ──────────────────────────────────────────────
def generate_answer(query: str, retrieved_chunks: list[tuple[float, str]]) -> str:
    """
    Build a RAG prompt from retrieved context and ask Gemini to answer.
    """
    context_blocks = "\n\n---\n\n".join(
        f"[Chunk {i+1} | score={score:.3f}]\n{text}"
        for i, (score, text) in enumerate(retrieved_chunks)
    )

    prompt = f"""You are a helpful assistant. Answer the user's question using ONLY
the provided context. If the answer is not in the context, say so clearly.

CONTEXT:
{context_blocks}

QUESTION: {query}

ANSWER:"""

    gen_model = genai.GenerativeModel(GENERATION_MODEL)
    response = gen_model.generate_content(prompt)
    return response.text.strip()


# ──────────────────────────────────────────────
# High-level API
# ──────────────────────────────────────────────
class RAGPipeline:
    """
    Convenience wrapper around the RAG pipeline stages.

    Usage:
        rag = RAGPipeline()
        rag.ingest(["doc1.txt", "doc2.txt"])
        answer = rag.query("What is chunk overlap?")
        print(answer)
    """

    def __init__(
        self,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
        top_k: int = TOP_K,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        self.index: Optional[faiss.IndexFlatIP] = None
        self.chunks: list[str] = []

    # ── Build ──────────────────────────────────
    def ingest(self, sources: list[str | Path]) -> "RAGPipeline":
        """Load, chunk, embed, and index documents."""
        documents = load_documents(sources)
        if not documents:
            raise ValueError("No documents were loaded. Check your file paths.")

        self.chunks = split_documents(documents, self.chunk_size, self.chunk_overlap)
        embeddings = embed_texts(self.chunks)
        self.index = build_index(embeddings)
        return self

    def save(self) -> "RAGPipeline":
        """Persist the index and chunks to disk for later reuse."""
        if self.index is None:
            raise RuntimeError("Call ingest() before save().")
        save_index(self.index, self.chunks)
        return self

    def load(self) -> "RAGPipeline":
        """Load a previously persisted index from disk."""
        self.index, self.chunks = load_index()
        return self

    # ── Query ──────────────────────────────────
    def query(self, question: str, verbose: bool = True) -> str:
        """Retrieve relevant chunks and generate an answer."""
        if self.index is None:
            raise RuntimeError("No index loaded. Call ingest() or load() first.")

        retrieved = retrieve(question, self.index, self.chunks, self.top_k)

        if verbose:
            print(f"\n🔍 Retrieved {len(retrieved)} chunks for: '{question}'")
            for i, (score, chunk) in enumerate(retrieved, 1):
                preview = chunk[:120].replace("\n", " ")
                print(f"  [{i}] score={score:.4f}  {preview}…")
            print()

        return generate_answer(question, retrieved)


# ──────────────────────────────────────────────
# Demo / smoke test
# ──────────────────────────────────────────────
DEMO_TEXT = """
Retrieval-Augmented Generation (RAG) is a technique that improves the accuracy
of large language models by retrieving relevant documents from an external
knowledge base before generating a response.

Chunk overlap is a critical parameter in RAG pipelines. When documents are split
into chunks for indexing, a boundary between two chunks can separate closely
related sentences or even cut a single idea in half. Without overlap, any
information that spans a chunk boundary may not appear in any single retrieved
chunk, causing the model to miss it entirely.

By repeating a portion of each chunk at the start of the next chunk, overlap
ensures that boundary-spanning context is always fully represented in at least
one chunk. A typical overlap of 20-30% of the chunk size strikes a good balance:
enough overlap to capture cross-boundary information without bloating the index
with excessive redundancy.

Retrieval quality is also affected by embedding model choice, chunk size, and the
number of chunks retrieved (top-k). Smaller chunks give more precise retrieval
but may lose broader context; larger chunks preserve context but can dilute the
embedding with unrelated content.

The FAISS library provides fast approximate nearest-neighbour search, making it
suitable for vector stores with millions of vectors. When normalised embeddings
are used with inner-product search, the result is equivalent to cosine similarity.
"""


def demo():
    """Run a quick end-to-end demo without external files."""
    print("=" * 60)
    print("  RAG Pipeline Demo (in-memory, no files needed)")
    print("=" * 60)

    # Write demo text to a temp file so load_documents can read it
    tmp = Path("_demo_doc.txt")
    tmp.write_text(DEMO_TEXT, encoding="utf-8")

    try:
        rag = RAGPipeline(chunk_size=200, chunk_overlap=50, top_k=3)
        rag.ingest([tmp])

        questions = [
            "What is chunk overlap and why does it matter?",
            "How does FAISS perform similarity search?",
            "What is RAG and how does it improve LLM accuracy?",
        ]

        for q in questions:
            print(f"\n{'='*60}")
            print(f"Q: {q}")
            answer = rag.query(q)
            print(f"\nA: {textwrap.fill(answer, 70)}")

    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    demo()
