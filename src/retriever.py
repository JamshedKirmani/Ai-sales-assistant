"""
Retriever Module.

Purpose:
1. Convert chunks (text) into embeddings (numbers)
2. Build a FAISS index and save it to disk
3. Find the most relevant chunks for a user query
"""

import os
import json
from unittest import loader
import numpy as np
try:
    import faiss
except Exception:  # pragma: no cover - optional dependency
    faiss = None
from sentence_transformers import SentenceTransformer

try:
    from src.config import (
        EMBEDDING_MODEL_NAME, FAISS_INDEX_PATH, METADATA_PATH,
        VECTOR_STORE_DIR, TOP_K, SIMILARITY_THRESHOLD
    )
    from src.data_loader import load_excel_as_chunks
except ImportError:
    from config import (
        EMBEDDING_MODEL_NAME, FAISS_INDEX_PATH, METADATA_PATH,
        VECTOR_STORE_DIR, TOP_K, SIMILARITY_THRESHOLD
    )
    from data_loader import load_excel_as_chunks

class Retriever:
    def __init__(self):
        # The embedding model is loaded only once and stays in memory
        print("Loading embedding model (once)...")
        self.model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        self.index = None
        self.metadata = []  # har vector ke corresponding chunk info

    # ---------------- BUILD ----------------
    def build_index(self, excel_path: str = None):
        """
        Extract chunks from Excel, embed them, build a FAISS index,
        and save it to disk so they do not need to be embedded again.
        """
        chunks = load_excel_as_chunks(excel_path)
        texts = [c["text"] for c in chunks]

        print(f"Embedding {len(texts)} chunks...")
        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=True,
            normalize_embeddings=True  # normalize -> cosine similarity ke liye zaroori
        )

        if faiss is None:
            raise ImportError("faiss library is not available. Install faiss to build the index.")

        dimension = embeddings.shape[1]
        # IndexFlatIP = Inner Product search; normalized vectors ke sath ye cosine similarity ban jata hai
        index = faiss.IndexFlatIP(dimension)
        index.add(embeddings.astype("float32"))

        os.makedirs(VECTOR_STORE_DIR, exist_ok=True)
        faiss.write_index(index, FAISS_INDEX_PATH)

        with open(METADATA_PATH, "w", encoding="utf-8") as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)

        self.index = index
        self.metadata = chunks
        print(f"Index built and saved: {FAISS_INDEX_PATH}")

    # ---------------- LOAD ----------------
    def load_index(self):
        """Load the saved index and metadata from disk (no rebuild required)."""
        if faiss is None:
            raise ImportError("faiss library is not available. Install faiss to load the index.")

        if not os.path.exists(FAISS_INDEX_PATH):
            raise FileNotFoundError("Index not found. Run build_index() first.")

        self.index = faiss.read_index(FAISS_INDEX_PATH)
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)
        print(f"Index loaded: {len(self.metadata)} chunks")

    # ---------------- SEARCH ----------------
    def search(self, query: str, top_k: int = TOP_K):
        """
        Query ko embed karta hai, FAISS se sabse relevant chunks dhoondta hai.
        Returns: list of {"text":..., "score":..., "raw_row":...}
        """
        if faiss is None:
            raise ImportError("faiss library is not available. Install faiss to perform searches.")

        if self.index is None:
            raise RuntimeError("Index is not loaded. Run load_index() or build_index() first.")

        query_vec = self.model.encode(
            [query], convert_to_numpy=True, normalize_embeddings=True
        ).astype("float32")

        scores, indices = self.index.search(query_vec, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            chunk = self.metadata[idx]
            results.append({
                "text": chunk["text"],
                "score": float(score),
                "raw_row": chunk["raw_row"]
            })
        return results

    def search_with_threshold(self, query: str, top_k: int = TOP_K):
        """
        Search for results, but remove any with a score below the similarity threshold.
        This is the first layer of hallucination prevention.
        If no result passes the threshold, an empty list is returned.
        """
        results = self.search(query, top_k)
        filtered = [r for r in results if r["score"] >= SIMILARITY_THRESHOLD]
        return filtered


if __name__ == "__main__":
    retriever = Retriever()
    retriever.build_index()

    print("\n" + "=" * 50)
    print("TEST QUERIES")
    print("=" * 50)

    test_queries = [
        "smart watch ki price kya hai",
        "kya air fryer available hai",
        "wireless earbuds ka warranty",
        "UPS in stock hai ya nahi",
        "sabse sasta product kaunsa hai"  # ye jaanbojh kar tricky query hai
    ]

    for q in test_queries:
        print(f"\nQuery: {q}")
        results = retriever.search_with_threshold(q, top_k=3)
        if not results:
            print("  -> No relevant result found (below threshold)")
        for r in results:
            print(f"  [score={r['score']:.3f}] {r['text'][:90]}...")