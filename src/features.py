"""Feature engineering for the cleaned NASA battery dataset."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier


class FeatureEngineer:
    """Build model-ready features from cleaned battery discharge cycles."""

    def __init__(self, project_root: Path | None = None) -> None:
        """Initialize input, output, and figure paths relative to the project root."""
        self.project_root = project_root or Path(__file__).resolve().parents[1]
        self.input_path = (
            self.project_root / "data" / "processed" / "battery_clean.parquet"
        )
        self.output_path = self.project_root / "data" / "processed" / "features.parquet"
        self.figure_dir = self.project_root / "docs" / "figures"
        self.figure_path = self.figure_dir / "feature_importance.png"

    def load(self) -> pd.DataFrame:
        """Load the cleaned battery cycle parquet file."""
        return pd.read_parquet(self.input_path)

    def add_rolling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add rolling capacity and voltage features over a 5-cycle battery window."""
        featured = df.sort_values(["battery_id", "cycle_number"]).copy()

        def rolling_slope(values: np.ndarray) -> float:
            """Return the linear slope for values in the current rolling window."""
            if len(values) < 2:
                return np.nan
            x = np.arange(len(values))
            return float(np.polyfit(x, values, 1)[0])

        grouped = featured.groupby("battery_id", group_keys=False)
        featured["rolling_mean_capacity"] = grouped["Capacity"].transform(
            lambda series: series.rolling(window=5, min_periods=5).mean()
        )
        featured["rolling_std_capacity"] = grouped["Capacity"].transform(
            lambda series: series.rolling(window=5, min_periods=5).std()
        )
        featured["rolling_mean_voltage"] = grouped["mean_voltage"].transform(
            lambda series: series.rolling(window=5, min_periods=5).mean()
        )
        featured["rolling_std_voltage"] = grouped["mean_voltage"].transform(
            lambda series: series.rolling(window=5, min_periods=5).std()
        )
        featured["rolling_capacity_slope"] = grouped["Capacity"].transform(
            lambda series: series.rolling(window=5, min_periods=5).apply(
                rolling_slope, raw=True
            )
        )

        rolling_columns = [
            "rolling_mean_capacity",
            "rolling_std_capacity",
            "rolling_mean_voltage",
            "rolling_std_voltage",
            "rolling_capacity_slope",
        ]
        featured[rolling_columns] = grouped[rolling_columns].transform(
            lambda group: group.ffill().bfill()
        )
        return featured

    def add_rate_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add per-battery first and second derivative rate features."""
        featured = df.sort_values(["battery_id", "cycle_number"]).copy()
        grouped = featured.groupby("battery_id", group_keys=False)

        featured["capacity_drop_rate"] = grouped["Capacity"].pct_change()
        featured["voltage_drop_rate"] = grouped["mean_voltage"].pct_change()
        featured["capacity_acceleration"] = grouped["capacity_drop_rate"].diff()

        rate_columns = [
            "capacity_drop_rate",
            "voltage_drop_rate",
            "capacity_acceleration",
        ]
        featured[rate_columns] = featured[rate_columns].fillna(0)
        return featured

    def add_health_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add per-battery health and EOL distance features."""
        featured = df.sort_values(["battery_id", "cycle_number"]).copy()
        first_capacity = featured.groupby("battery_id")["Capacity"].transform("first")

        featured["health_pct"] = featured["Capacity"] / first_capacity * 100
        featured["cycles_since_start"] = featured["cycle_number"] - 1
        featured["capacity_to_eol"] = featured["Capacity"] - (0.8 * first_capacity)
        featured["is_near_eol"] = featured["health_pct"] < 85
        return featured

    def add_statistical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add row-level voltage, current, thermal, and power proxy features."""
        featured = df.copy()
        featured["voltage_efficiency"] = featured["mean_voltage"] / featured["max_voltage"]
        featured["current_stability"] = 1 - (
            (featured["max_current"] - featured["mean_current"])
            / (featured["max_current"] + 1e-6)
        )
        featured["thermal_stress"] = (
            featured["max_temperature"] - featured["mean_temperature"]
        )
        featured["power_proxy"] = featured["mean_voltage"] * featured["mean_current"].abs()
        return featured

    def build(self) -> pd.DataFrame:
        """Build, save, and return the final feature matrix."""
        df = self.load()
        original_columns = set(df.columns)

        featured = self.add_rolling_features(df)
        featured = self.add_rate_features(featured)
        featured = self.add_health_features(featured)
        featured = self.add_statistical_features(featured)

        featured = featured.drop(
            columns=["filename", "test_id", "start_time"], errors="ignore"
        )
        new_columns = [column for column in featured.columns if column not in original_columns]

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        featured.to_parquet(self.output_path, engine="pyarrow", index=False)

        anomaly_rate = float(featured["is_anomaly"].mean() * 100)
        print(f"Built feature matrix: {featured.shape[0]} rows x {featured.shape[1]} columns")
        print(f"Features added: {new_columns}")
        print(f"Anomaly rate: {anomaly_rate:.2f}%")
        return featured

    def get_feature_importance(self, df: pd.DataFrame) -> pd.DataFrame:
        """Train a random forest and save a top-15 feature importance plot."""
        excluded_columns = {"Capacity", "is_anomaly", "cycle_number", "capacity_fade_pct"}
        numeric_columns = df.select_dtypes(include=["number", "bool"]).columns
        feature_columns = [
            column for column in numeric_columns if column not in excluded_columns
        ]

        x = df[feature_columns].copy()
        y = df["is_anomaly"].astype(bool)

        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(x, y)

        importance_df = pd.DataFrame(
            {
                "feature_name": feature_columns,
                "importance_score": model.feature_importances_,
            }
        ).sort_values("importance_score", ascending=False)
        importance_df.insert(0, "rank", range(1, len(importance_df) + 1))

        top_15 = importance_df.head(15).sort_values("importance_score")
        self.figure_dir.mkdir(parents=True, exist_ok=True)
        plt.figure(figsize=(10, 7))
        plt.barh(top_15["feature_name"], top_15["importance_score"])
        plt.xlabel("Importance")
        plt.title("Top 15 Battery Anomaly Feature Importances")
        plt.tight_layout()
        plt.savefig(self.figure_path, dpi=200)
        plt.close()

        print(importance_df.head(10).to_string(index=False))
        return importance_df


if __name__ == "__main__":
    engineer = FeatureEngineer()
    feature_df = engineer.build()
    engineer.get_feature_importance(feature_df)
    print("Feature engineering complete.")
