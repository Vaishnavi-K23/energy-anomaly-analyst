"""Chroma vector store management for the battery RAG corpus."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"


class VectorStoreManager:
    """Build, load, inspect, and query the battery document vector store."""

    def __init__(self) -> None:
        """Initialize embedding and Chroma persistence configuration."""
        self.project_root = Path(__file__).resolve().parents[2]
        self.embedding_model_name = "all-MiniLM-L6-v2"
        self.persist_dir = self.project_root / "data" / "vectorstore"
        self.collection_name = "battery_docs"
        self.embeddings: Any | None = None
        self.vectorstore: Any | None = None
        self.chunk_count = 0

    def _load_embeddings(self) -> None:
        """Load sentence-transformers embedding model locally.

        No API key needed; runs fully offline after the model is available locally.
        """
        from langchain_huggingface import HuggingFaceEmbeddings

        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.embedding_model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        print(f"Loaded embedding model: {self.embedding_model_name}")

    def build(self, chunks: list[Document]) -> None:
        """Embed all chunks and store in ChromaDB on disk."""
        if self.embeddings is None:
            self._load_embeddings()

        from langchain_chroma import Chroma

        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=str(self.persist_dir),
            collection_name=self.collection_name,
        )
        self.chunk_count = len(chunks)
        print(f"Built vectorstore: {self.chunk_count} chunks embedded and persisted")
        print("Location: data/vectorstore/")

    def load(self) -> bool:
        """Load existing vectorstore from disk if it exists.

        Returns True if loaded, False if needs rebuild.
        """
        if not self.persist_dir.exists() or not any(self.persist_dir.iterdir()):
            print("No vectorstore found - rebuild needed")
            return False

        if self.embeddings is None:
            self._load_embeddings()

        from langchain_chroma import Chroma

        self.vectorstore = Chroma(
            persist_directory=str(self.persist_dir),
            embedding_function=self.embeddings,
            collection_name=self.collection_name,
        )
        self.chunk_count = int(self.vectorstore._collection.count())
        print(f"Loaded existing vectorstore ({self.chunk_count} chunks)")
        return True

    def similarity_search(self, query: str, k: int = 5) -> list[tuple[Document, float]]:
        """Search for most relevant chunks to a query.

        Returns list of (Document, float) tuples sorted by relevance. Lower score
        means more similar because Chroma returns L2 distance for this index.
        """
        if self.vectorstore is None:
            raise ValueError("Vectorstore is not loaded. Call load() or build() first.")
        return self.vectorstore.similarity_search_with_score(query, k=k)

    def get_stats(self) -> dict[str, Any]:
        """Return vectorstore statistics."""
        stats = {
            "collection": self.collection_name,
            "embedding_model": self.embedding_model_name,
            "documents_indexed": self.chunk_count,
            "persist_directory": "data/vectorstore/",
        }
        print("--- Vector Store Stats ---")
        print(f"Collection: {stats['collection']}")
        print(f"Embedding model: {stats['embedding_model']}")
        print(f"Documents indexed: {stats['documents_indexed']}")
        print(f"Persist directory: {stats['persist_directory']}")
        return stats


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from src.rag.loader import DocumentLoader

    loader = DocumentLoader()
    chunks = loader.load_and_chunk()

    manager = VectorStoreManager()

    if not manager.load():
        manager.build(chunks)

    manager.get_stats()

    print("\n--- Test Queries ---")
    test_queries = [
        "What voltage level triggers a fault condition?",
        "When should a battery be replaced?",
        "What causes capacity fade in lithium ion batteries?",
        "What is the discharge cutoff voltage in NASA tests?",
        "How does temperature affect charging protocol?",
    ]

    for query in test_queries:
        print(f"\nQ: {query}")
        results = manager.similarity_search(query, k=2)
        for doc, score in results:
            print(
                f"  Score: {score:.4f} | Source: "
                f"{doc.metadata['source_file']}"
            )
            print(f"  Text: {doc.page_content[:100]}...")
