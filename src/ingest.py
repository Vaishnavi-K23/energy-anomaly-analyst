"""Ingest and aggregate the NASA battery cycle dataset."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from tqdm import tqdm


logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


class NASABatteryIngestor:
    """Load NASA battery metadata and aggregate per-cycle discharge features."""

    def __init__(self, project_root: Path | None = None) -> None:
        """Initialize dataset paths relative to the project root."""
        self.project_root = project_root or Path(__file__).resolve().parents[1]
        self.raw_dir = self.project_root / "data" / "raw"
        self.metadata_path = self.raw_dir / "metadata.csv"
        self.cycle_dir = self.raw_dir / "data"
        self.output_path = self.project_root / "data" / "processed" / "battery_clean.parquet"

    def load_metadata(self) -> pd.DataFrame:
        """Load and clean discharge-only metadata with valid capacity values."""
        metadata = pd.read_csv(self.metadata_path)
        metadata = metadata.loc[metadata["type"] == "discharge"].copy()
        metadata["Capacity"] = pd.to_numeric(metadata["Capacity"], errors="coerce")
        metadata = metadata.loc[metadata["Capacity"].notna() & (metadata["Capacity"] > 0)]

        columns = ["battery_id", "filename", "Capacity", "ambient_temperature", "test_id"]
        clean_metadata = metadata.loc[:, columns].copy()
        clean_metadata["ambient_temperature"] = pd.to_numeric(
            clean_metadata["ambient_temperature"], errors="coerce"
        )
        clean_metadata["test_id"] = pd.to_numeric(clean_metadata["test_id"], errors="coerce")
        return clean_metadata

    def load_discharge_cycles(self, metadata_df: pd.DataFrame) -> pd.DataFrame:
        """Load discharge cycle files and return one aggregated feature row per cycle."""
        rows: list[dict[str, float | int | str]] = []

        for row in tqdm(
            metadata_df.itertuples(index=False),
            total=len(metadata_df),
            desc="Loading discharge cycles",
        ):
            cycle_path = self.cycle_dir / str(row.filename)

            try:
                cycle_df = pd.read_csv(cycle_path)
                required_columns = [
                    "Voltage_measured",
                    "Current_measured",
                    "Temperature_measured",
                    "Time",
                ]
                missing_columns = [
                    column for column in required_columns if column not in cycle_df.columns
                ]
                if missing_columns:
                    logger.warning(
                        "Skipping malformed file %s; missing columns: %s",
                        cycle_path,
                        ", ".join(missing_columns),
                    )
                    continue

                voltage = pd.to_numeric(cycle_df["Voltage_measured"], errors="coerce")
                current = pd.to_numeric(cycle_df["Current_measured"], errors="coerce")
                temperature = pd.to_numeric(cycle_df["Temperature_measured"], errors="coerce")
                time = pd.to_numeric(cycle_df["Time"], errors="coerce")

                min_voltage = float(voltage.min())
                max_voltage = float(voltage.max())
                min_time = float(time.min())
                max_time = float(time.max())

                rows.append(
                    {
                        "battery_id": str(row.battery_id),
                        "filename": str(row.filename),
                        "Capacity": float(row.Capacity),
                        "ambient_temperature": float(row.ambient_temperature),
                        "test_id": int(row.test_id),
                        "min_voltage": min_voltage,
                        "max_voltage": max_voltage,
                        "mean_voltage": float(voltage.mean()),
                        "mean_current": float(current.mean()),
                        "max_current": float(current.max()),
                        "mean_temperature": float(temperature.mean()),
                        "max_temperature": float(temperature.max()),
                        "voltage_range": max_voltage - min_voltage,
                        "duration": max_time - min_time,
                    }
                )
            except Exception as exc:
                logger.warning("Skipping bad file %s: %s", cycle_path, exc)
                continue

        cycles = pd.DataFrame(rows)
        if cycles.empty:
            return cycles

        cycles["cycle_number"] = cycles.groupby("battery_id").cumcount() + 1
        return cycles

    def clean_dataset(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean aggregated cycles and add capacity fade and anomaly labels."""
        if df.empty:
            print("Removed 0 batteries due to low initial capacity: []")
            print("Removed 0 batteries due to insufficient cycles: []")
            print("Remaining: 0 batteries, 0 total cycles")
            print("Anomaly rate: 0.00% of cycles flagged")
            return df.copy()

        cleaned = df.sort_values(["battery_id", "cycle_number"]).copy()

        initial_capacity = cleaned.groupby("battery_id")["Capacity"].first()
        low_initial_batteries = sorted(
            initial_capacity.loc[initial_capacity < 0.8].index.tolist()
        )
        cleaned = cleaned.loc[~cleaned["battery_id"].isin(low_initial_batteries)].copy()

        cleaned = cleaned.loc[cleaned["cycle_number"] > 2].copy()
        cleaned["cycle_number"] = cleaned.groupby("battery_id").cumcount() + 1

        remaining_counts = cleaned.groupby("battery_id")["cycle_number"].count()
        insufficient_batteries = sorted(
            remaining_counts.loc[remaining_counts < 20].index.tolist()
        )
        cleaned = cleaned.loc[~cleaned["battery_id"].isin(insufficient_batteries)].copy()
        cleaned["cycle_number"] = cleaned.groupby("battery_id").cumcount() + 1

        clean_initial_capacity = cleaned.groupby("battery_id")["Capacity"].transform("first")
        cleaned["capacity_fade_pct"] = (
            (clean_initial_capacity - cleaned["Capacity"]) / clean_initial_capacity * 100
        )
        cleaned["is_anomaly"] = cleaned["Capacity"] < (0.8 * clean_initial_capacity)

        anomaly_rate = float(cleaned["is_anomaly"].mean() * 100) if len(cleaned) else 0.0

        print(
            "Removed "
            f"{len(low_initial_batteries)} batteries due to low initial capacity: "
            f"{low_initial_batteries}"
        )
        print(
            "Removed "
            f"{len(insufficient_batteries)} batteries due to insufficient cycles: "
            f"{insufficient_batteries}"
        )
        print(
            f"Remaining: {cleaned['battery_id'].nunique()} batteries, "
            f"{len(cleaned)} total cycles"
        )
        print(f"Anomaly rate: {anomaly_rate:.2f}% of cycles flagged")
        return cleaned

    def save(self, df: pd.DataFrame) -> None:
        """Save the aggregated dataframe to parquet using the pyarrow engine."""
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(self.output_path, engine="pyarrow", index=False)
        print(f"Saved {len(df)} cycles to battery_clean.parquet")

    def get_stats(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute and print battery-level summary statistics."""
        stats = (
            df.sort_values(["battery_id", "cycle_number"])
            .groupby("battery_id")
            .agg(
                total_cycles=("cycle_number", "count"),
                initial_capacity=("Capacity", "first"),
                final_capacity=("Capacity", "last"),
                mean_temperature=("mean_temperature", "mean"),
                anomaly_count=("is_anomaly", "sum"),
            )
            .reset_index()
        )
        stats["capacity_fade_pct"] = (
            (stats["initial_capacity"] - stats["final_capacity"])
            / stats["initial_capacity"]
            * 100
        )
        stats["anomaly_count"] = stats["anomaly_count"].astype(int)
        stats = stats[
            [
                "battery_id",
                "total_cycles",
                "initial_capacity",
                "final_capacity",
                "capacity_fade_pct",
                "mean_temperature",
                "anomaly_count",
            ]
        ]

        print(stats.to_string(index=False))
        return stats


if __name__ == "__main__":
    ingestor = NASABatteryIngestor()
    metadata_df = ingestor.load_metadata()
    cycles_df = ingestor.load_discharge_cycles(metadata_df)
    clean_df = ingestor.clean_dataset(cycles_df)
    ingestor.get_stats(clean_df)
    ingestor.save(clean_df)
