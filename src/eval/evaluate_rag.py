"""Lightweight RAG evaluation utilities for the battery assistant."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from src.rag.chain import RAGChain


class RAGEvaluator:
    """Evaluate RAG answers against a curated golden QA file."""

    def __init__(self) -> None:
        """Initialize paths and lazy chain state."""
        self.project_root = Path(__file__).resolve().parents[2]
        self.golden_path = self.project_root / "data" / "eval" / "golden_qa.json"
        self.results_path = self.project_root / "data" / "eval" / "ragas_results.csv"
        self.chain: RAGChain | None = None
        self.results: pd.DataFrame | None = None

    def _load_questions(self) -> list[dict[str, Any]]:
        """Load golden QA records from disk."""
        return json.loads(self.golden_path.read_text(encoding="utf-8"))

    def _get_chain(self) -> RAGChain:
        """Create the RAG chain on first use."""
        if self.chain is None:
            self.chain = RAGChain()
        return self.chain

    def run_evaluation(self, category: str | None = None) -> pd.DataFrame:
        """Run RAGChain on golden QA questions and save results to CSV."""
        questions = self._load_questions()
        if category:
            questions = [item for item in questions if item["category"] == category]

        rows = []
        chain = self._get_chain()
        for item in questions:
            result = chain.ask(item["question"])
            answer = result["answer"]
            ground_truth = item["ground_truth"]
            expected_sources = set(item["relevant_docs"])
            actual_sources = set(result["sources"])
            abstained = "I don't have enough information" in answer

            if item["category"] == "out_of_scope":
                correct = abstained
            else:
                correct = any(
                    token.lower() in answer.lower()
                    for token in ground_truth.replace(".", "").split()
                    if len(token) > 2
                )

            source_hit = (
                bool(expected_sources & actual_sources)
                if expected_sources
                else abstained
            )

            rows.append(
                {
                    "question": item["question"],
                    "category": item["category"],
                    "ground_truth": ground_truth,
                    "answer": answer,
                    "sources": ";".join(result["sources"]),
                    "expected_sources": ";".join(item["relevant_docs"]),
                    "correct": correct,
                    "source_hit": source_hit,
                    "abstained": abstained,
                    "chunks_used": result["chunks_used"],
                }
            )

        self.results = pd.DataFrame(rows)
        self.results_path.parent.mkdir(parents=True, exist_ok=True)
        self.results.to_csv(self.results_path, index=False)
        print(f"Saved evaluation results to {self.results_path}")
        self.print_summary()
        return self.results

    def run_adversarial_test(self) -> pd.DataFrame:
        """Evaluate hallucination resistance on out-of-scope questions."""
        print("Running adversarial out-of-scope test...")
        return self.run_evaluation(category="out_of_scope")

    def print_summary(self) -> None:
        """Print aggregate evaluation metrics."""
        if self.results is None:
            if self.results_path.exists():
                self.results = pd.read_csv(self.results_path)
            else:
                print("No evaluation results available.")
                return

        total = len(self.results)
        accuracy = float(self.results["correct"].mean()) if total else 0.0
        source_accuracy = float(self.results["source_hit"].mean()) if total else 0.0
        abstention = float(self.results["abstained"].mean()) if total else 0.0

        print("\n--- RAG Evaluation Summary ---")
        print(f"Questions evaluated: {total}")
        print(f"Answer accuracy: {accuracy:.2%}")
        print(f"Source hit rate: {source_accuracy:.2%}")
        print(f"Abstention rate: {abstention:.2%}")
        print("\nBy category:")
        for category, group in self.results.groupby("category"):
            print(
                f"  {category}: accuracy={group['correct'].mean():.2%}, "
                f"source_hit={group['source_hit'].mean():.2%}, n={len(group)}"
            )


if __name__ == "__main__":
    evaluator = RAGEvaluator()
    evaluator.run_evaluation()
