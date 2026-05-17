"""Document loading and chunking utilities for the battery RAG corpus."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


class DocumentLoader:
    """Load battery domain documents and split them into retrieval chunks."""

    def __init__(self) -> None:
        """Initialize document path and chunking configuration."""
        self.project_root = Path(__file__).resolve().parents[2]
        self.docs_path = self.project_root / "data" / "docs"
        self.chunk_size = 512
        self.chunk_overlap = 64

    def load_documents(self) -> list[Document]:
        """Load all .txt and .pdf files from data/docs/."""
        documents: list[Document] = []

        for path in sorted(self.docs_path.glob("*.txt")):
            text = path.read_text(encoding="utf-8")
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source_file": path.name,
                        "file_type": "txt",
                        "word_count": len(text.split()),
                    },
                )
            )

        for path in sorted(self.docs_path.glob("*.pdf")):
            reader = PdfReader(path)
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source_file": path.name,
                        "file_type": "pdf",
                        "word_count": len(text.split()),
                    },
                )
            )

        filenames = [document.metadata["source_file"] for document in documents]
        print(f"Loaded {len(documents)} documents: {filenames}")
        return documents

    def chunk_documents(self, documents: list[Document]) -> list[Document]:
        """Split documents into overlapping chunks for retrieval."""
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " "],
        )
        all_chunks: list[Document] = []

        for document in documents:
            chunks = splitter.split_documents([document])
            total_chunks = len(chunks)
            source_file = document.metadata["source_file"]

            for index, chunk in enumerate(chunks):
                chunk.metadata.update(
                    {
                        "source_file": source_file,
                        "chunk_index": index,
                        "total_chunks": total_chunks,
                        "char_count": len(chunk.page_content),
                    }
                )
                all_chunks.append(chunk)

            avg_chars = (
                sum(len(chunk.page_content) for chunk in chunks) / total_chunks
                if total_chunks
                else 0
            )
            print(f"{source_file}: {total_chunks} chunks, avg {avg_chars:.0f} chars/chunk")

        print(f"Total: {len(all_chunks)} chunks across {len(documents)} documents")
        return all_chunks

    def load_and_chunk(self) -> list[Document]:
        """Full pipeline: load docs then chunk them."""
        documents = self.load_documents()
        return self.chunk_documents(documents)

    def get_chunk_stats(self, chunks: list[Document]) -> dict[str, Any]:
        """Return statistics about the chunk corpus."""
        chunk_lengths = [len(chunk.page_content) for chunk in chunks]
        chunks_per_doc: dict[str, int] = {}
        for chunk in chunks:
            source_file = chunk.metadata["source_file"]
            chunks_per_doc[source_file] = chunks_per_doc.get(source_file, 0) + 1

        return {
            "total_chunks": len(chunks),
            "avg_chunk_length": (
                sum(chunk_lengths) / len(chunk_lengths) if chunk_lengths else 0.0
            ),
            "min_chunk_length": min(chunk_lengths) if chunk_lengths else 0,
            "max_chunk_length": max(chunk_lengths) if chunk_lengths else 0,
            "chunks_per_doc": chunks_per_doc,
        }


if __name__ == "__main__":
    loader = DocumentLoader()
    chunks = loader.load_and_chunk()
    stats = loader.get_chunk_stats(chunks)

    print("\n--- Chunk Statistics ---")
    print(f"Total chunks: {stats['total_chunks']}")
    print(f"Avg chunk length: {stats['avg_chunk_length']:.0f} chars")
    print(f"Min chunk length: {stats['min_chunk_length']} chars")
    print(f"Max chunk length: {stats['max_chunk_length']} chars")
    print("\nChunks per document:")
    for doc, count in stats["chunks_per_doc"].items():
        print(f"  {doc}: {count} chunks")

    print("\nSample chunk from battery_fault_manual.txt:")
    fault_chunks = [
        chunk
        for chunk in chunks
        if "fault_manual" in chunk.metadata["source_file"]
    ]
    if fault_chunks:
        sample_index = min(2, len(fault_chunks) - 1)
        print(fault_chunks[sample_index].page_content)
        print(f"Metadata: {fault_chunks[sample_index].metadata}")
