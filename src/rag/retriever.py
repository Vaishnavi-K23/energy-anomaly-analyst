"""Hybrid retrieval for the battery RAG corpus."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
from langchain_core.documents import Document

if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from src.rag.vectorstore import VectorStoreManager


class HybridRetriever:
    """Combine dense retrieval, BM25, RRF fusion, and cross-encoder reranking."""

    def __init__(self, chunks: list[Document], vector_manager: VectorStoreManager) -> None:
        """Initialize chunk corpus, vector manager, BM25 index, and reranker."""
        self.chunks = chunks
        self.vector_manager = vector_manager
        self.bm25: Any | None = None
        self.reranker: Any | None = None
        self.corpus_texts = [chunk.page_content for chunk in chunks]
        self._build_bm25()
        self._load_reranker()

    def _build_bm25(self) -> None:
        """Build BM25 index over chunk corpus for keyword search."""
        from rank_bm25 import BM25Okapi

        tokenized_corpus = [text.lower().split() for text in self.corpus_texts]
        self.bm25 = BM25Okapi(tokenized_corpus)
        print(f"Built BM25 index: {len(tokenized_corpus)} documents")

    def _load_reranker(self) -> None:
        """Load cross-encoder reranker for precision boosting."""
        from sentence_transformers import CrossEncoder

        self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        print("Loaded cross-encoder reranker")

    def _dense_search(self, query: str, k: int = 10) -> list[tuple[Document, float]]:
        """Semantic similarity search via ChromaDB embeddings.

        Returns list of (Document, score) tuples.
        """
        return self.vector_manager.similarity_search(query, k=k)

    def _bm25_search(self, query: str, k: int = 10) -> list[tuple[Document, float]]:
        """Keyword-based BM25 search over chunk corpus.

        Returns list of (Document, score) tuples.
        """
        if self.bm25 is None:
            raise ValueError("BM25 index is not built.")

        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)
        top_indices = np.argsort(scores)[::-1][:k]
        return [
            (self.chunks[index], float(scores[index]))
            for index in top_indices
            if float(scores[index]) != 0.0
        ]

    def _reciprocal_rank_fusion(
        self,
        dense_results: list[tuple[Document, float]],
        bm25_results: list[tuple[Document, float]],
        k: int = 60,
    ) -> list[Document]:
        """Merge dense and BM25 results using Reciprocal Rank Fusion.

        RRF score = sum(1 / (k + rank)) across both result lists. Higher RRF
        score means more relevant.
        """
        fused: dict[str, dict[str, Any]] = {}

        for result_list in (dense_results, bm25_results):
            for rank, (document, _) in enumerate(result_list, start=1):
                key = document.page_content
                if key not in fused:
                    fused[key] = {"document": document, "score": 0.0}
                fused[key]["score"] += 1 / (k + rank)

        ranked = sorted(fused.values(), key=lambda item: item["score"], reverse=True)
        return [item["document"] for item in ranked[:20]]

    def _rerank(self, query: str, documents: list[Document], k: int = 5) -> list[Document]:
        """Cross-encoder reranking for final precision boost.

        Scores each (query, chunk) pair and returns top-k.
        """
        if self.reranker is None:
            raise ValueError("Reranker is not loaded.")
        if not documents:
            return []

        pairs = [[query, document.page_content] for document in documents]
        scores = self.reranker.predict(pairs)
        ranked_indices = np.argsort(scores)[::-1][:k]
        return [documents[index] for index in ranked_indices]

    def retrieve(self, query: str, k: int = 5) -> list[Document]:
        """Run dense search, BM25, RRF fusion, and cross-encoder reranking."""
        dense_results = self._dense_search(query, k=15)
        bm25_results = self._bm25_search(query, k=15)
        fused = self._reciprocal_rank_fusion(dense_results, bm25_results)
        return self._rerank(query, fused, k=k)

    def compare_retrieval_methods(self, query: str, k: int = 3) -> None:
        """Compare dense-only vs hybrid results for a query."""
        print(f"\nQuery: {query}")
        print("=" * 60)

        dense_only = self._dense_search(query, k=k)
        print(f"\nDENSE ONLY (top {k}):")
        for i, (doc, score) in enumerate(dense_only):
            print(
                f"  [{i + 1}] {doc.metadata['source_file']} "
                f"(score: {score:.4f})"
            )
            print(f"       {doc.page_content[:80]}...")

        hybrid = self.retrieve(query, k=k)
        print(f"\nHYBRID + RERANKED (top {k}):")
        for i, doc in enumerate(hybrid):
            print(f"  [{i + 1}] {doc.metadata['source_file']}")
            print(f"       {doc.page_content[:80]}...")

    def evaluate_retrieval(
        self,
        test_queries: list[str],
        expected_keywords: list[str],
    ) -> float:
        """Evaluate retrieval precision using keyword matching.

        Args:
            test_queries: list of query strings.
            expected_keywords: list of keywords that should appear in retrieved
                chunks for each query.

        Returns:
            Mean precision@5 across all queries.
        """
        precisions: list[float] = []
        for query, keyword in zip(test_queries, expected_keywords):
            results = self.retrieve(query, k=5)
            hits = sum(
                1 for doc in results if keyword.lower() in doc.page_content.lower()
            )
            precision = hits / len(results) if results else 0.0
            precisions.append(precision)
            print(f"Query: {query[:50]}...")
            print(
                f"  Keyword '{keyword}' found in "
                f"{hits}/5 chunks (precision: {precision:.2f})"
            )

        mean_precision = sum(precisions) / len(precisions) if precisions else 0.0
        print(f"\nMean Precision@5: {mean_precision:.3f}")
        return mean_precision


if __name__ == "__main__":
    from src.rag.loader import DocumentLoader

    loader = DocumentLoader()
    chunks = loader.load_and_chunk()

    manager = VectorStoreManager()
    if not manager.load():
        manager.build(chunks)

    retriever = HybridRetriever(chunks, manager)

    retriever.compare_retrieval_methods(
        "What voltage level triggers fault code F-02?", k=3
    )
    retriever.compare_retrieval_methods(
        "When should I replace a battery based on capacity?", k=3
    )

    print("\n--- Retrieval Evaluation ---")
    eval_queries = [
        "What is fault code F-02?",
        "What is the replacement capacity threshold?",
        "What causes lithium plating?",
        "What is the NASA discharge cutoff voltage?",
        "How does high temperature affect charging?",
    ]
    expected_keywords = [
        "undervoltage",
        "1.6",
        "plating",
        "2.7",
        "temperature",
    ]
    retriever.evaluate_retrieval(eval_queries, expected_keywords)
