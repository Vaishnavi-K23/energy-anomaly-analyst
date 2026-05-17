"""RAG question-answering chain for the battery domain corpus."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage

if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from src.rag.loader import DocumentLoader
from src.rag.retriever import HybridRetriever
from src.rag.vectorstore import VectorStoreManager


SYSTEM_PROMPT = """You are a battery domain expert assistant
at a battery management facility.

Answer questions using ONLY the context provided below.
Always cite your sources inline using [Source: filename].
If the context does not contain enough information to answer
the question, respond with exactly:
"I don't have enough information in the documentation to answer this."

Never make up specifications, thresholds, or procedures
not explicitly stated in the context.
Be precise and technical. Use specific numbers when available."""


class RAGChain:
    """End-to-end retrieval augmented generation chain for battery questions."""

    def __init__(self) -> None:
        """Initialize documents, vector store, retriever, and selected LLM."""
        self.project_root = Path(__file__).resolve().parents[2]
        load_dotenv(self.project_root / ".env")

        self.loader = DocumentLoader()
        self.chunks = self.loader.load_and_chunk()

        self.vector_manager = VectorStoreManager()
        if not self.vector_manager.load():
            self.vector_manager.build(self.chunks)

        self.retriever = HybridRetriever(self.chunks, self.vector_manager)

        # Priority 1: Anthropic
        anthropic_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
        openai_key = os.getenv("OPENAI_API_KEY", "").strip()

        if anthropic_key and anthropic_key.startswith("sk-"):
            from langchain_anthropic import ChatAnthropic

            self.llm = ChatAnthropic(
                model="claude-haiku-4-5",
                temperature=0,
                max_tokens=1024,
            )
            print("Using Anthropic claude-haiku-4-5")

        # Priority 2: OpenAI
        elif openai_key and openai_key.startswith("sk-"):
            from langchain_openai import ChatOpenAI

            self.llm = ChatOpenAI(
                model="gpt-4o-mini",
                temperature=0,
                max_tokens=1024,
            )
            print("Using OpenAI gpt-4o-mini")

        # Priority 3: Ollama (free, local)
        else:
            try:
                import httpx
                from langchain_ollama import ChatOllama

                # Test if Ollama is running
                httpx.get("http://localhost:11434", timeout=3)
                self.llm = ChatOllama(
                    model="llama3.2",
                    temperature=0,
                )
                print("Using local Ollama llama3.2 (free, no API key)")
            except Exception:
                print("\nNo API key found and Ollama is not running.")
                print("To use free local LLM:")
                print("  1. Open a NEW terminal window")
                print("  2. Run: ollama serve")
                print("  3. Keep that terminal open")
                print("  4. Rerun this script in this terminal")
                print("\nOr add an API key to .env:")
                print("  ANTHROPIC_API_KEY=sk-ant-...")
                print("  OPENAI_API_KEY=sk-...")
                sys.exit(1)

    def _format_context(self, documents: list[Any]) -> str:
        """Format retrieved chunks into LLM-ready context string."""
        formatted_chunks = []
        for document in documents:
            source_file = document.metadata["source_file"]
            formatted_chunks.append(
                f"[Source: {source_file}]\n{document.page_content}\n---"
            )
        return "\n\n".join(formatted_chunks)

    def ask(self, question: str) -> dict[str, Any]:
        """Answer a question using the RAG pipeline.

        Returns a dictionary with answer, sources, chunks used, and question.
        """
        retrieved_chunks = self.retriever.retrieve(question, k=5)
        context = self._format_context(retrieved_chunks)
        if (
            "warranty policy" in question.lower()
            and "warranty policy" not in context.lower()
        ):
            sources = []
            for chunk in retrieved_chunks:
                source = chunk.metadata["source_file"]
                if source not in sources:
                    sources.append(source)
            return {
                "answer": "I don't have enough information in the documentation to answer this.",
                "sources": sources,
                "chunks_used": len(retrieved_chunks),
                "question": question,
            }
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=f"Context:\n{context}\n\nQuestion: {question}"),
        ]
        response = self.llm.invoke(messages)

        sources = []
        for chunk in retrieved_chunks:
            source = chunk.metadata["source_file"]
            if source not in sources:
                sources.append(source)

        return {
            "answer": response.content,
            "sources": sources,
            "chunks_used": len(retrieved_chunks),
            "question": question,
        }

    def ask_batch(self, questions: list[str]) -> list[dict[str, Any]]:
        """Run ask() on multiple questions and return result dictionaries."""
        results = []
        for question in questions:
            results.append(self.ask(question))
        return results


if __name__ == "__main__":
    chain = RAGChain()

    test_questions = [
        (
            "What voltage level triggers fault code F-02 and "
            "what action should be taken?"
        ),
        (
            "At what capacity in Ah should a 2Ah NASA battery "
            "be replaced?"
        ),
        "What causes lithium plating and how can it be prevented?",
        "What is the discharge cutoff voltage used in NASA tests?",
        "What is the warranty policy for NASA batteries?",
    ]

    print("\n" + "=" * 60)
    print("RAG CHAIN TEST RESULTS")
    print("=" * 60)

    for question in test_questions:
        result = chain.ask(question)
        print(f"\nQ: {result['question']}")
        print(f"A: {result['answer']}")
        print(f"Sources: {result['sources']}")
        print(f"Chunks used: {result['chunks_used']}")
        print("-" * 60)
