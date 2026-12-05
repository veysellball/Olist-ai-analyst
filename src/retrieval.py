import re

import chromadb
from rank_bm25 import BM25Okapi

from src.config import CHROMA_DIR
from src.knowledge import Chunk

COLLECTION = "olist_docs"


class VectorIndex:
    def __init__(self, chunks: list[Chunk], path=CHROMA_DIR, rebuild: bool = False):
        self.client = chromadb.PersistentClient(path=str(path))
        if rebuild:
            try:
                self.client.delete_collection(COLLECTION)
            except Exception:
                pass  # didn't exist yet
        self.col = self.client.get_or_create_collection(COLLECTION)
        if self.col.count() == 0:
            self.col.add(
                ids=[c.id for c in chunks],
                documents=[c.text for c in chunks],
                metadatas=[{"kind": c.kind, "title": c.title} for c in chunks],
            )

    def search(self, query: str, k: int) -> list[str]:
        return self.col.query(query_texts=[query], n_results=k)["ids"][0]


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


class BM25Index:
    """Keyword baseline. If embeddings can't beat this, they aren't earning their place."""

    def __init__(self, chunks: list[Chunk]):
        self.ids = [c.id for c in chunks]
        self.bm25 = BM25Okapi([_tokens(c.text) for c in chunks])

    def search(self, query: str, k: int) -> list[str]:
        scores = self.bm25.get_scores(_tokens(query))
        ranked = sorted(zip(self.ids, scores), key=lambda t: t[1], reverse=True)
        return [i for i, _ in ranked[:k]]


def recall_at_k(retrieved: list[str], relevant: list[str]) -> float:
    return len(set(retrieved) & set(relevant)) / len(relevant) if relevant else float("nan")


def reciprocal_rank(retrieved: list[str], relevant: list[str]) -> float:
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return 1 / rank
    return 0.0
