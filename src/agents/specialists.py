"""Specialist ReAct agents for battery analysis workflows."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_classic.agents import AgentExecutor, create_react_agent

if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from src.agents.tools import (
    forecast_capacity,
    get_battery_status,
    query_sensor_data,
    run_anomaly_check,
    search_battery_docs,
)


REACT_TEMPLATE = """You are {agent_name}, a specialist in battery health analysis.

Use the available tools when they are needed. Be concise, technical, and cite
tool outputs when relevant. If a battery id or cycle number is missing, ask for
the missing detail instead of guessing.

You have access to these tools:
{tools}

Use this format:

Question: the input question
Thought: think about what to do
Action: one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... repeat Thought/Action/Action Input/Observation as needed
Thought: I know the final answer
Final Answer: the answer to the original question

Question: {input}
Thought: {agent_scratchpad}"""


ANOMALY_PROMPT = """You are a battery analyst.
Answer the question using the tools provided.
Always end with "Final Answer:" followed by your answer.

Tools: {tools}
Tool names: {tool_names}

Question: {input}
Thought: I need to check the battery data.
Action: get_battery_status
Action Input: {{"battery_id": "B0005"}}
Observation: (tool result will appear here)
Thought: I have the information needed.
Final Answer: (your answer here)

{agent_scratchpad}"""


def get_llm() -> Any:
    """Return Anthropic, OpenAI, or local Ollama depending on available config."""
    project_root = Path(__file__).resolve().parents[2]
    load_dotenv(project_root / ".env")
    anthropic_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()

    if anthropic_key and anthropic_key.startswith("sk-"):
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model="claude-haiku-4-5", temperature=0, max_tokens=1024)

    if openai_key and openai_key.startswith("sk-"):
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model="gpt-4o-mini", temperature=0, max_tokens=1024)

    from langchain_ollama import ChatOllama

    return ChatOllama(model="llama3.2", temperature=0)


class BaseSpecialistAgent:
    """Base wrapper around a LangChain ReAct agent executor."""

    name = "BaseSpecialist"
    tools: list[Any] = []
    prompt_template = REACT_TEMPLATE

    def __init__(self) -> None:
        """Initialize the specialist LLM and ReAct executor."""
        self.llm = get_llm()
        prompt = PromptTemplate.from_template(self.prompt_template)
        if "{agent_name}" in self.prompt_template:
            prompt = prompt.partial(agent_name=self.name)
        agent = create_react_agent(self.llm, self.tools, prompt)
        self.executor = AgentExecutor(
            agent=agent,
            tools=self.tools,
            max_iterations=3,
            max_execution_time=30,
            handle_parsing_errors="Please provide Final Answer now.",
            return_intermediate_steps=True,
            verbose=False,
        )

    def run(self, query: str) -> dict[str, Any]:
        """Run the specialist on a query and return answer, tools called, and steps."""
        try:
            result = self.executor.invoke({"input": query})
            answer = result.get("output", "")
            if not answer or "Agent stopped" in answer or len(answer) < 10:
                raise ValueError("Agent failed to produce answer")
            steps = result.get("intermediate_steps", [])
            tools_called = [getattr(step[0], "tool", "unknown") for step in steps]
            if not steps or all(tool_name == "_Exception" for tool_name in tools_called):
                raise ValueError("Agent did not call a useful tool")
            return {
                "answer": answer,
                "tools_called": tools_called,
                "steps": len(steps),
            }
        except Exception:
            return self._fallback(query)

    def _extract_battery_id(self, query: str, default: str = "B0005") -> str:
        """Extract a battery id from text, falling back to a default."""
        battery_match = re.search(r"B\d{4}", query, flags=re.IGNORECASE)
        return battery_match.group().upper() if battery_match else default

    def _extract_cycle_count(self, query: str, default: int = 20) -> int:
        """Extract a cycle count from text, falling back to a default."""
        cycle_match = re.search(r"(\d+)\s*(?:cycles?|cycle)", query, flags=re.IGNORECASE)
        return int(cycle_match.group(1)) if cycle_match else default

    def _fallback(self, query: str) -> dict[str, Any]:
        """Return a generic fallback response when a specialist fails."""
        return {
            "answer": "Agent encountered an issue. Please try rephrasing your question.",
            "tools_called": [],
            "steps": 0,
        }


class AnomalyAgent(BaseSpecialistAgent):
    """Specialist for anomaly checks, health status, and sensor inspection."""

    name = "AnomalyAgent"
    tools = [run_anomaly_check, query_sensor_data, get_battery_status]
    prompt_template = ANOMALY_PROMPT

    def _fallback(self, query: str) -> dict[str, Any]:
        """Fallback to direct battery status lookup."""
        battery_id = self._extract_battery_id(query)
        tool_result = get_battery_status.invoke({"battery_id": battery_id})
        return {
            "answer": tool_result,
            "tools_called": ["get_battery_status"],
            "steps": 1,
        }


class RetrieverAgent(BaseSpecialistAgent):
    """Specialist for battery documentation and domain knowledge retrieval."""

    name = "RetrieverAgent"
    tools = [search_battery_docs]

    def _fallback(self, query: str) -> dict[str, Any]:
        """Fallback to direct documentation search."""
        tool_result = search_battery_docs.invoke({"query": query})
        return {
            "answer": tool_result,
            "tools_called": ["search_battery_docs"],
            "steps": 1,
        }


class ForecastAgent(BaseSpecialistAgent):
    """Specialist for capacity forecasting and remaining useful life questions."""

    name = "ForecastAgent"
    tools = [forecast_capacity, query_sensor_data, get_battery_status]

    def _fallback(self, query: str) -> dict[str, Any]:
        """Fallback to direct capacity forecast."""
        battery_id = self._extract_battery_id(query)
        n_cycles = self._extract_cycle_count(query, default=20)
        tool_result = forecast_capacity.invoke(
            {"battery_id": battery_id, "n_cycles": n_cycles}
        )
        return {
            "answer": tool_result,
            "tools_called": ["forecast_capacity"],
            "steps": 1,
        }


if __name__ == "__main__":
    agent = AnomalyAgent()
    print(agent.run("Check battery B0005 at cycle 150 for anomalies."))
