"""Specialist ReAct agents for battery analysis workflows."""

from __future__ import annotations

import os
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

    def __init__(self) -> None:
        """Initialize the specialist LLM and ReAct executor."""
        self.llm = get_llm()
        prompt = PromptTemplate.from_template(REACT_TEMPLATE).partial(agent_name=self.name)
        agent = create_react_agent(self.llm, self.tools, prompt)
        self.executor = AgentExecutor(
            agent=agent,
            tools=self.tools,
            max_iterations=4,
            handle_parsing_errors=True,
            return_intermediate_steps=True,
            verbose=False,
        )

    def run(self, query: str) -> dict[str, Any]:
        """Run the specialist on a query and return answer, tools called, and steps."""
        result = self.executor.invoke({"input": query})
        steps = result.get("intermediate_steps", [])
        tools_called = []
        formatted_steps = []
        for action, observation in steps:
            tool_name = getattr(action, "tool", "unknown")
            tools_called.append(tool_name)
            formatted_steps.append(
                {
                    "tool": tool_name,
                    "tool_input": getattr(action, "tool_input", ""),
                    "observation": str(observation),
                }
            )
        return {
            "answer": result.get("output", ""),
            "tools_called": tools_called,
            "steps": formatted_steps,
        }


class AnomalyAgent(BaseSpecialistAgent):
    """Specialist for anomaly checks, health status, and sensor inspection."""

    name = "AnomalyAgent"
    tools = [run_anomaly_check, query_sensor_data, get_battery_status]


class RetrieverAgent(BaseSpecialistAgent):
    """Specialist for battery documentation and domain knowledge retrieval."""

    name = "RetrieverAgent"
    tools = [search_battery_docs]


class ForecastAgent(BaseSpecialistAgent):
    """Specialist for capacity forecasting and remaining useful life questions."""

    name = "ForecastAgent"
    tools = [forecast_capacity, query_sensor_data, get_battery_status]


if __name__ == "__main__":
    agent = AnomalyAgent()
    print(agent.run("Check battery B0005 at cycle 150 for anomalies."))
