"""Streamlit UI for the Energy Anomaly Analyst project."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.agents.orchestrator import PlannerAgent


PROJECT_ROOT = Path(__file__).resolve().parent
BATTERY_CLEAN_PATH = PROJECT_ROOT / "data" / "processed" / "battery_clean.parquet"
EVAL_RESULTS_PATH = PROJECT_ROOT / "data" / "eval" / "ragas_results.csv"


@st.cache_data
def load_battery_data() -> pd.DataFrame:
    """Load cleaned battery cycle data for the dashboard."""
    return pd.read_parquet(BATTERY_CLEAN_PATH)


@st.cache_resource
def load_planner() -> PlannerAgent:
    """Create and cache the planner agent."""
    return PlannerAgent()


def render_chat_tab() -> None:
    """Render the agent chat interface."""
    st.subheader("Chat with Agent")
    query = st.chat_input("Ask about a battery, anomaly, forecast, or procedure")
    if query:
        st.chat_message("user").write(query)
        with st.spinner("Routing to specialist agents..."):
            result = load_planner().run(query)
        answer = result["answer"]
        if "Agent stopped" in answer:
            answer = (
                "The agent had trouble processing that query. "
                "Try being more specific, for example: "
                "'What is the health status of battery B0005?'"
            )
        st.chat_message("assistant").write(answer)
        with st.expander("Agent trace"):
            st.write("Agents used:", result["agents_used"])
            st.write("Tools used:", result["tools_used"])


def render_dashboard_tab() -> None:
    """Render anomaly dashboard with capacity chart and metrics."""
    st.subheader("Anomaly Dashboard")
    df = load_battery_data()
    battery_ids = sorted(df["battery_id"].unique())
    battery_id = st.selectbox("Battery", battery_ids)
    battery_df = df[df["battery_id"] == battery_id].sort_values("cycle_number")

    min_cycle = int(battery_df["cycle_number"].min())
    max_cycle = int(battery_df["cycle_number"].max())
    start_cycle, end_cycle = st.slider(
        "Cycle range",
        min_value=min_cycle,
        max_value=max_cycle,
        value=(min_cycle, max_cycle),
    )
    filtered = battery_df[
        (battery_df["cycle_number"] >= start_cycle)
        & (battery_df["cycle_number"] <= end_cycle)
    ]

    latest = battery_df.iloc[-1]
    initial_capacity = float(battery_df["Capacity"].iloc[0])
    health_pct = float(latest["Capacity"] / initial_capacity * 100)
    anomaly_count = int(battery_df["is_anomaly"].sum())

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Current Capacity", f"{latest['Capacity']:.3f} Ah")
    col2.metric("Health", f"{health_pct:.1f}%")
    col3.metric("Cycles", f"{len(battery_df)}")
    col4.metric("Anomalies", f"{anomaly_count}")

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=filtered["cycle_number"],
            y=filtered["Capacity"],
            mode="lines+markers",
            name="Capacity",
        )
    )
    anomalies = filtered[filtered["is_anomaly"]]
    fig.add_trace(
        go.Scatter(
            x=anomalies["cycle_number"],
            y=anomalies["Capacity"],
            mode="markers",
            marker={"color": "red", "size": 9},
            name="Anomaly",
        )
    )
    fig.add_hline(y=1.6, line_dash="dash", line_color="orange", annotation_text="EOL threshold 1.6 Ah")
    fig.update_layout(
        xaxis_title="Cycle",
        yaxis_title="Capacity (Ah)",
        height=520,
        margin={"l": 20, "r": 20, "t": 40, "b": 20},
    )
    st.plotly_chart(fig, use_container_width=True)


def render_eval_tab() -> None:
    """Render saved evaluation metrics and table."""
    st.subheader("Evaluation Results")
    if not EVAL_RESULTS_PATH.exists():
        st.info("No evaluation results found yet. Run `python src/eval/evaluate_rag.py`.")
        return

    results = pd.read_csv(EVAL_RESULTS_PATH)
    col1, col2, col3 = st.columns(3)
    col1.metric("Questions", len(results))
    col2.metric("Accuracy", f"{results['correct'].mean() * 100:.1f}%")
    col3.metric("Source Hit Rate", f"{results['source_hit'].mean() * 100:.1f}%")
    st.dataframe(results, use_container_width=True)


def main() -> None:
    """Run the Streamlit app."""
    st.set_page_config(page_title="Energy Anomaly Analyst", layout="wide")
    st.sidebar.title("Energy Anomaly Analyst")
    st.sidebar.write("Multi-agent battery health monitoring with RAG, tools, and time-series ML.")
    st.sidebar.markdown(
        "[GitHub](https://github.com/Vaishnavi-K23/energy-anomaly-analyst)"
    )
    st.sidebar.divider()
    st.sidebar.write("Stack")
    st.sidebar.write("Python, Pandas, scikit-learn, PyTorch, LangChain, ChromaDB, Ollama, Streamlit")

    tab_chat, tab_dashboard, tab_eval = st.tabs(
        ["Chat with Agent", "Anomaly Dashboard", "Eval Results"]
    )
    with tab_chat:
        render_chat_tab()
    with tab_dashboard:
        render_dashboard_tab()
    with tab_eval:
        render_eval_tab()


if __name__ == "__main__":
    main()
