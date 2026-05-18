"""Planner and CLI orchestrator for specialist battery agents."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from src.agents.specialists import AnomalyAgent, ForecastAgent, RetrieverAgent


class PlannerAgent:
    """Route user questions to one or more specialist agents with keyword matching."""

    anomaly_keywords = ["anomaly", "fault", "health", "sensor"]
    retriever_keywords = ["manual", "protocol", "document", "fault code"]
    forecast_keywords = ["forecast", "predict", "remaining", "cycles left"]

    def __init__(self) -> None:
        """Initialize specialists lazily when first needed."""
        self._agents: dict[str, Any] = {}

    def _get_agent(self, name: str) -> Any:
        """Return a cached specialist agent by route name."""
        if name not in self._agents:
            if name == "AnomalyAgent":
                self._agents[name] = AnomalyAgent()
            elif name == "RetrieverAgent":
                self._agents[name] = RetrieverAgent()
            elif name == "ForecastAgent":
                self._agents[name] = ForecastAgent()
            else:
                raise ValueError(f"Unknown agent: {name}")
        return self._agents[name]

    def route(self, query: str) -> list[str]:
        """Select specialist names for a query."""
        query_lower = query.lower()
        routes = []
        if any(keyword in query_lower for keyword in self.anomaly_keywords):
            routes.append("AnomalyAgent")
        if any(keyword in query_lower for keyword in self.retriever_keywords):
            routes.append("RetrieverAgent")
        if any(keyword in query_lower for keyword in self.forecast_keywords):
            routes.append("ForecastAgent")
        if not routes:
            routes.append("RetrieverAgent")
        return routes

    def run(self, query: str) -> dict[str, Any]:
        """Route a query, run selected specialists, and return combined results."""
        routes = self.route(query)
        answers = []
        tools_used = []

        for route in routes:
            result = self._get_agent(route).run(query)
            if "Agent stopped" in result["answer"]:
                result["answer"] = (
                    "Agent encountered an issue. "
                    "Please try rephrasing your question."
                )
            answers.append(f"[{route}]\n{result['answer']}")
            tools_used.extend(result.get("tools_called", []))

        return {
            "answer": "\n\n".join(answers),
            "agents_used": routes,
            "tools_used": tools_used,
        }

    def run_interactive(self) -> None:
        """Run an interactive command-line loop."""
        print("Battery Agent Orchestrator. Type 'exit' to quit.")
        while True:
            query = input("\nQuestion: ").strip()
            if query.lower() in {"exit", "quit"}:
                break
            result = self.run(query)
            print("\nAnswer:")
            print(result["answer"])
            print(f"Agents used: {result['agents_used']}")
            print(f"Tools used: {result['tools_used']}")


if __name__ == "__main__":
    PlannerAgent().run_interactive()
