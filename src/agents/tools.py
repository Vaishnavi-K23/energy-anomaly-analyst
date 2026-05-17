"""LangChain tools for battery analysis agents."""

from __future__ import annotations

import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from langchain_core.tools import tool

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

BATTERY_CLEAN_PATH = PROJECT_ROOT / "data" / "processed" / "battery_clean.parquet"
FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "features.parquet"
ISOLATION_FOREST_PATH = PROJECT_ROOT / "configs" / "isolation_forest.pkl"


def _recommendation_from_health(health_pct: float) -> str:
    """Return an operational recommendation from health percentage."""
    if health_pct < 70:
        return "CRITICAL - immediate replacement required"
    if health_pct < 80:
        return "WARNING - schedule replacement soon"
    if health_pct < 85:
        return "MONITOR - approaching threshold"
    return "HEALTHY - continue normal operation"


@tool
def query_sensor_data(battery_id: str, start_cycle: int, end_cycle: int) -> str:
    """Query sensor statistics for a battery over a cycle range.
    Use this when you need voltage, current, temperature,
    or capacity readings for a specific battery and cycle range.
    Input: battery_id like 'B0005', start_cycle and end_cycle
    as integers. Returns summary statistics as formatted string."""
    df = pd.read_parquet(BATTERY_CLEAN_PATH)
    subset = df[
        (df["battery_id"] == battery_id)
        & (df["cycle_number"] >= start_cycle)
        & (df["cycle_number"] <= end_cycle)
    ]

    if subset.empty:
        return f"No data found for {battery_id} cycles {start_cycle}-{end_cycle}"

    total_cycles = len(subset)
    anomaly_count = int(subset["is_anomaly"].sum())
    anomaly_pct = anomaly_count / total_cycles * 100

    return (
        f"Battery {battery_id} | Cycles {start_cycle}-{end_cycle}\n"
        f"| Total cycles: {total_cycles}\n"
        f"| Capacity: mean={subset['Capacity'].mean():.3f}, "
        f"min={subset['Capacity'].min():.3f}, "
        f"max={subset['Capacity'].max():.3f} Ah\n"
        f"| Voltage: mean={subset['mean_voltage'].mean():.3f}, "
        f"min={subset['min_voltage'].min():.3f}, "
        f"max={subset['max_voltage'].max():.3f} V\n"
        f"| Temperature: mean={subset['mean_temperature'].mean():.1f}°C\n"
        f"| Anomalies detected: {anomaly_count} ({anomaly_pct:.1f}% of cycles)"
    )


@tool
def run_anomaly_check(battery_id: str, cycle: int) -> str:
    """Check if a specific battery cycle is anomalous.
    Use when asked about faults, anomalies, or unusual behavior
    at a particular cycle number.
    Input: battery_id like 'B0005', cycle as integer.
    Returns anomaly verdict with health metrics."""
    df = pd.read_parquet(FEATURES_PATH)
    subset = df[(df["battery_id"] == battery_id) & (df["cycle_number"] == cycle)]

    if subset.empty:
        return f"No data for {battery_id} cycle {cycle}"

    row = subset.iloc[[0]]
    with ISOLATION_FOREST_PATH.open("rb") as file:
        payload: dict[str, Any] = pickle.load(file)

    model = payload["model"]
    scaler = payload["scaler"]
    feature_cols = payload["feature_cols"]
    threshold = payload.get("threshold")
    scaled = scaler.transform(row[feature_cols])
    score = float(model.decision_function(scaled)[0])
    pred = int(score < threshold) if threshold is not None else int(model.predict(scaled)[0] == -1)

    health_pct = float(row["health_pct"].iloc[0])
    capacity = float(row["Capacity"].iloc[0])
    is_domain_anomaly = bool(row["is_anomaly"].iloc[0])
    recommendation = _recommendation_from_health(health_pct)

    return (
        f"Battery: {battery_id} | Cycle: {cycle}\n"
        f"| Health: {health_pct:.1f}%\n"
        f"| Capacity: {capacity:.3f} Ah\n"
        f"| IF Anomaly Score: {score:.4f}\n"
        f"| IF Verdict: {'ANOMALY' if pred == 1 else 'NORMAL'}\n"
        f"| Domain Rule: {'ANOMALY' if is_domain_anomaly else 'NORMAL'}\n"
        f"| Recommendation: {recommendation}"
    )


@tool
def search_battery_docs(query: str) -> str:
    """Search battery domain documentation for technical info.
    Use when asked about fault codes, charging protocols,
    thresholds, specifications, or any domain knowledge.
    Input: query string describing what to find.
    Returns relevant documentation excerpts with sources."""
    from src.rag.loader import DocumentLoader
    from src.rag.retriever import HybridRetriever
    from src.rag.vectorstore import VectorStoreManager

    loader = DocumentLoader()
    chunks = loader.load_and_chunk()
    manager = VectorStoreManager()
    if not manager.load():
        manager.build(chunks)

    retriever = HybridRetriever(chunks, manager)
    results = retriever.retrieve(query, k=3)
    return "\n---\n".join(
        f"[Source: {doc.metadata['source_file']}]\n{doc.page_content}"
        for doc in results
    )


@tool
def forecast_capacity(battery_id: str, n_cycles: int) -> str:
    """Forecast future capacity for a battery over next N cycles.
    Use when asked about remaining useful life, future health,
    or how many cycles a battery has left.
    Input: battery_id like 'B0005', n_cycles as integer (1-50).
    Returns capacity forecast and EOL estimate."""
    df = pd.read_parquet(BATTERY_CLEAN_PATH)
    subset = df[df["battery_id"] == battery_id].sort_values("cycle_number")

    if len(subset) < 5:
        return "Insufficient data"

    n_cycles = max(1, min(int(n_cycles), 50))
    recent = subset.tail(20)
    slope, intercept = np.polyfit(recent["cycle_number"], recent["Capacity"], 1)

    last_cycle = int(subset["cycle_number"].iloc[-1])
    current_cap = float(subset["Capacity"].iloc[-1])
    future_cycles = np.arange(last_cycle + 1, last_cycle + n_cycles + 1)
    predicted = np.clip(slope * future_cycles + intercept, 0.0, None)

    lines = [
        f"Battery: {battery_id}",
        f"| Current cycle: {last_cycle}",
        f"| Current capacity: {current_cap:.3f} Ah",
        f"| Degradation rate: {slope:.4f} Ah/cycle",
        f"| Forecast ({n_cycles} cycles):",
    ]

    for cycle_num, capacity in zip(future_cycles, predicted):
        if (cycle_num - future_cycles[0]) % 5 == 0 or cycle_num == future_cycles[-1]:
            lines.append(
                f"  Cycle {int(cycle_num)}: {float(capacity):.3f} Ah "
                f"({float(capacity) / 2.0 * 100:.1f}%)"
            )

    if current_cap < 1.6:
        lines.append("| Estimated EOL: Battery past EOL threshold")
    else:
        eol_cycle = None
        for cycle_num, capacity in zip(future_cycles, predicted):
            if capacity < 1.6:
                eol_cycle = int(cycle_num)
                break

        if eol_cycle is None and slope < 0:
            eol_cycle = int(np.ceil((1.6 - intercept) / slope))

        if eol_cycle is not None and eol_cycle > last_cycle:
            remaining = eol_cycle - last_cycle
            lines.append(
                f"| Estimated EOL: cycle {eol_cycle} "
                f"({remaining} cycles remaining)"
            )
        else:
            lines.append("| Estimated EOL: not reached in forecast horizon")

    return "\n".join(lines)


@tool
def get_battery_status(battery_id: str) -> str:
    """Get current overall health status of a battery.
    Use when asked for a summary, overview, or current state.
    Input: battery_id like 'B0005'.
    Returns comprehensive status report."""
    df = pd.read_parquet(BATTERY_CLEAN_PATH)
    subset = df[df["battery_id"] == battery_id].sort_values("cycle_number")

    if subset.empty:
        available = sorted(df["battery_id"].unique().tolist())
        return f"Battery {battery_id} not found. Available: {available}"

    latest = subset.iloc[-1]
    initial_capacity = float(subset["Capacity"].iloc[0])
    current_capacity = float(latest["Capacity"])
    health_pct = current_capacity / initial_capacity * 100
    anomaly_count = int(subset["is_anomaly"].sum())
    anomaly_pct = anomaly_count / len(subset) * 100

    if health_pct >= 85:
        status = "HEALTHY"
    elif health_pct >= 80:
        status = "DEGRADING"
    elif health_pct >= 70:
        status = "WARNING"
    else:
        status = "CRITICAL"

    action = _recommendation_from_health(health_pct)

    return (
        f"=== Battery Status Report: {battery_id} ===\n"
        f"| Total cycles completed: {len(subset)}\n"
        f"| Initial capacity: {initial_capacity:.3f} Ah\n"
        f"| Current capacity: {current_capacity:.3f} Ah\n"
        f"| Health: {health_pct:.1f}% [{status}]\n"
        f"| Total anomalies: {anomaly_count} ({anomaly_pct:.1f}% of cycles)\n"
        f"| Ambient temperature: {subset['ambient_temperature'].mean():.1f}°C average\n"
        f"| Status: {status}\n"
        f"| Action required: {action}"
    )


if __name__ == "__main__":
    print("Testing all 5 tools...\n")

    print("1. query_sensor_data:")
    print(query_sensor_data.invoke({
        "battery_id": "B0005",
        "start_cycle": 1,
        "end_cycle": 20,
    }))

    print("\n2. run_anomaly_check:")
    print(run_anomaly_check.invoke({
        "battery_id": "B0005",
        "cycle": 150,
    }))

    print("\n3. search_battery_docs:")
    print(search_battery_docs.invoke({
        "query": "voltage fault threshold",
    }))

    print("\n4. forecast_capacity:")
    print(forecast_capacity.invoke({
        "battery_id": "B0006",
        "n_cycles": 20,
    }))

    print("\n5. get_battery_status:")
    print(get_battery_status.invoke({
        "battery_id": "B0005",
    }))
