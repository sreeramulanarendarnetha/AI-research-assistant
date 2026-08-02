"""
Vector database indexing and hybrid (dense + sparse) retrieval, backed by
ChromaDB for dense vector search and BM25 for sparse keyword search.
"""
from typing import List, Dict, Any, Optional
import os

import chromadb
from chromadb.config import Settings as ChromaSettings
from chromadb.utils import embedding_functions
from rank_bm25 import BM25Okapi

from config.settings import settings


class VectorStoreManager:
    def __init__(self, persist_dir: Optional[str] = None):
        self.persist_dir = persist_dir or settings.vector_db_dir
        os.makedirs(self.persist_dir, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=self.persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=settings.embedding_model.replace("sentence-transformers/", "")
        )
        self.collection = self.client.get_or_create_collection(
            name="document_chunks",
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )
        # In-memory BM25 index, rebuilt lazily from the collection contents.
        self._bm25 = None
        self._bm25_corpus_ids: List[str] = []

    # ---------------- Indexing ----------------

    def add_chunks(self, chunks: List[Dict[str, Any]], file_name: str):
        """Embed and persist a list of chunk dicts produced by DocumentProcessor."""
        if not chunks:
            return

        ids = [c["chunk_id"] for c in chunks]
        documents = [c["text"] for c in chunks]
        metadatas = [
            {
                "doc_id": c["doc_id"],
                "file_name": file_name,
                "page_number": c["page_number"],
            }
            for c in chunks
        ]

        self.collection.add(ids=ids, documents=documents, metadatas=metadatas)
        self._bm25 = None  # invalidate cached BM25 index

    def delete_document(self, doc_id: str):
        self.collection.delete(where={"doc_id": doc_id})
        self._bm25 = None

    # ---------------- Search ----------------

    def semantic_search(self, query: str, k: int = 4, doc_ids: Optional[List[str]] = None):
        where = {"doc_id": {"$in": doc_ids}} if doc_ids else None
        results = self.collection.query(query_texts=[query], n_results=k, where=where)
        return self._format_results(results)

    def _build_bm25(self):
        all_data = self.collection.get()
        self._bm25_corpus_ids = all_data["ids"]
        self._bm25_docs = all_data["documents"]
        self._bm25_metas = all_data["metadatas"]
        tokenized = [doc.lower().split() for doc in self._bm25_docs]
        self._bm25 = BM25Okapi(tokenized) if tokenized else None

    def keyword_search(self, query: str, k: int = 4, doc_ids: Optional[List[str]] = None):
        if self._bm25 is None:
            self._build_bm25()
        if self._bm25 is None:
            return []

        scores = self._bm25.get_scores(query.lower().split())
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

        hits = []
        for i in ranked:
            meta = self._bm25_metas[i]
            if doc_ids and meta.get("doc_id") not in doc_ids:
                continue
            hits.append({
                "chunk_id": self._bm25_corpus_ids[i],
                "text": self._bm25_docs[i],
                "metadata": meta,
                "score": float(scores[i]),
            })
            if len(hits) >= k:
                break
        return hits

    def hybrid_search(self, query: str, k: int = 4, doc_ids: Optional[List[str]] = None,
                       dense_weight: float = 0.6):
        """Combine normalized dense (cosine similarity) and sparse (BM25)
        scores into a single ranked list."""
        dense_hits = self.semantic_search(query, k=max(k * 2, 8), doc_ids=doc_ids)
        sparse_hits = self.keyword_search(query, k=max(k * 2, 8), doc_ids=doc_ids)

        def normalize(hits, score_key):
            if not hits:
                return {}
            scores = [h[score_key] for h in hits]
            lo, hi = min(scores), max(scores)
            span = (hi - lo) or 1.0
            return {h["chunk_id"]: (h[score_key] - lo) / span for h in hits}

        dense_norm = normalize(dense_hits, "score")
        sparse_norm = normalize(sparse_hits, "score")

        combined: Dict[str, Dict[str, Any]] = {}
        for h in dense_hits + sparse_hits:
            combined.setdefault(h["chunk_id"], h)

        ranked_ids = sorted(
            combined.keys(),
            key=lambda cid: dense_weight * dense_norm.get(cid, 0.0)
            + (1 - dense_weight) * sparse_norm.get(cid, 0.0),
            reverse=True,
        )

        return [combined[cid] for cid in ranked_ids[:k]]

    def get_chunks_for_document(self, doc_id: str):
        data = self.collection.get(where={"doc_id": doc_id})
        return self._format_get(data)

    # ---------------- Helpers ----------------

    @staticmethod
    def _format_results(results) -> List[Dict[str, Any]]:
        formatted = []
        ids = results.get("ids", [[]])[0]
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]
        for i in range(len(ids)):
            similarity = 1 - dists[i] if dists else None  # cosine distance -> similarity
            formatted.append({
                "chunk_id": ids[i],
                "text": docs[i],
                "metadata": metas[i],
                "score": similarity,
            })
        return formatted

    @staticmethod
    def _format_get(data) -> List[Dict[str, Any]]:
        formatted = []
        for i in range(len(data.get("ids", []))):
            formatted.append({
                "chunk_id": data["ids"][i],
                "text": data["documents"][i],
                "metadata": data["metadatas"][i],
            })
        return formatted

    def count(self) -> int:
        return self.collection.count()
