"""Anomaly detection models for engineered NASA battery features."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


FEATURE_COLS = [
    "rolling_mean_capacity",
    "rolling_std_capacity",
    "rolling_mean_voltage",
    "rolling_std_voltage",
    "rolling_capacity_slope",
    "capacity_drop_rate",
    "voltage_drop_rate",
    "capacity_acceleration",
    "health_pct",
    "capacity_to_eol",
    "is_near_eol",
    "cycles_since_start",
    "voltage_efficiency",
    "current_stability",
    "thermal_stress",
    "power_proxy",
    "min_voltage",
    "max_voltage",
    "mean_voltage",
    "mean_current",
    "mean_temperature",
    "voltage_range",
    "duration",
]


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    """Return numeric feature columns used by anomaly detectors."""
    return [column for column in FEATURE_COLS if column in df.columns]


class IsolationForestDetector:
    """Detects statistical outliers in sensor space.

    Not tuned to capacity-based labels by design.
    """

    def __init__(self, contamination: float = 0.31) -> None:
        """Initialize the scaler and Isolation Forest model."""
        self.contamination = contamination
        self.model = IsolationForest(
            contamination=contamination,
            random_state=42,
            n_estimators=300,
        )
        self.scaler = StandardScaler()
        self.feature_cols: list[str] | None = None
        self.threshold: float | None = None

    def fit(self, df: pd.DataFrame) -> "IsolationForestDetector":
        """Scale features, fit the detector, and return this instance."""
        self.feature_cols = get_feature_cols(df)
        x = self.scaler.fit_transform(df[self.feature_cols])
        self.model.fit(x)
        scores = self.model.decision_function(x)
        self.threshold = float(np.percentile(scores, self.contamination * 100))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict per-cycle anomalies as 1 for anomaly and 0 for normal."""
        if self.feature_cols is None:
            self.feature_cols = get_feature_cols(df)
        if self.threshold is None:
            raise ValueError("Model threshold is not set. Fit or load the model first.")
        x = self.scaler.transform(df[self.feature_cols])
        scores = self.model.decision_function(x)
        return (scores < self.threshold).astype(int)

    def evaluate(self, df: pd.DataFrame) -> dict[str, Any]:
        """Evaluate predictions against the is_anomaly target and print metrics."""
        y_true = df["is_anomaly"].astype(int).to_numpy()
        y_pred = self.predict(df)
        metrics = {
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "accuracy": accuracy_score(y_true, y_pred),
            "confusion_matrix": confusion_matrix(y_true, y_pred),
        }
        predicted_rate = float(y_pred.mean() * 100)
        actual_rate = float(y_true.mean() * 100)
        print(
            f"Anomaly rate predicted: {predicted_rate:.2f}% vs actual: {actual_rate:.2f}%"
        )
        print(metrics)
        return metrics

    def evaluate_cv(self, df: pd.DataFrame, n_splits: int = 5) -> dict[str, tuple[float, float]]:
        """Evaluate Isolation Forest with stratified battery-group cross-validation."""
        ordered = df.sort_values(["battery_id", "cycle_number"]).reset_index(drop=True)
        x = ordered[get_feature_cols(ordered)]
        y = ordered["is_anomaly"].astype(int)
        groups = ordered["battery_id"]

        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
        fold_metrics: dict[str, list[float]] = {
            "precision": [],
            "recall": [],
            "f1": [],
            "accuracy": [],
        }

        for train_idx, test_idx in splitter.split(x, y, groups):
            train_df = ordered.iloc[train_idx]
            test_df = ordered.iloc[test_idx]
            detector = IsolationForestDetector(contamination=self.contamination).fit(train_df)
            y_true = test_df["is_anomaly"].astype(int).to_numpy()
            y_pred = detector.predict(test_df)
            fold_metrics["precision"].append(precision_score(y_true, y_pred, zero_division=0))
            fold_metrics["recall"].append(recall_score(y_true, y_pred, zero_division=0))
            fold_metrics["f1"].append(f1_score(y_true, y_pred, zero_division=0))
            fold_metrics["accuracy"].append(accuracy_score(y_true, y_pred))

        summary = {
            metric: (float(np.mean(values)), float(np.std(values)))
            for metric, values in fold_metrics.items()
        }
        print("Isolation Forest CV:")
        for metric in ("precision", "recall", "f1"):
            mean, std = summary[metric]
            print(f"{metric}: {mean:.2f} +/- {std:.2f}")
        return summary

    def save(self, path: str | Path = "configs/isolation_forest.pkl") -> None:
        """Save the model, scaler, and feature columns with pickle."""
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("wb") as file:
            pickle.dump(
                {
                    "model": self.model,
                    "scaler": self.scaler,
                    "feature_cols": self.feature_cols,
                    "threshold": self.threshold,
                    "contamination": self.contamination,
                },
                file,
            )

    def load(self, path: str | Path = "configs/isolation_forest.pkl") -> "IsolationForestDetector":
        """Load the model, scaler, and feature columns from pickle."""
        with Path(path).open("rb") as file:
            payload = pickle.load(file)
        self.model = payload["model"]
        self.scaler = payload["scaler"]
        self.feature_cols = payload["feature_cols"]
        self.threshold = payload["threshold"]
        self.contamination = payload.get("contamination", self.contamination)
        return self


class LSTMAutoencoder(nn.Module):
    """LSTM autoencoder for sequential battery-cycle anomaly detection."""

    def __init__(self, input_size: int, hidden_size: int = 64, num_layers: int = 2) -> None:
        """Initialize encoder, decoder, output layer, scaler, and device."""
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.encoder = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.decoder = nn.LSTM(hidden_size, hidden_size, num_layers, batch_first=True)
        self.output_layer = nn.Linear(hidden_size, input_size)
        self.threshold: float | None = None
        self.scaler = StandardScaler()
        self.feature_cols: list[str] | None = None
        self.sequence_length: int | None = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruct an input sequence with the LSTM autoencoder."""
        _, (hidden, cell) = self.encoder(x)
        repeated_hidden = hidden[-1].unsqueeze(1).repeat(1, x.size(1), 1)
        decoded, _ = self.decoder(repeated_hidden, (hidden, cell))
        return self.output_layer(decoded)

    def _make_sequences(self, df: pd.DataFrame, fit_scaler: bool = False) -> list[np.ndarray]:
        """Create one scaled feature sequence per battery."""
        if self.feature_cols is None:
            self.feature_cols = get_feature_cols(df)

        ordered = df.sort_values(["battery_id", "cycle_number"]).copy()
        if fit_scaler:
            self.scaler.fit(ordered[self.feature_cols])
            lengths = ordered.groupby("battery_id").size().to_numpy()
            self.sequence_length = max(2, int(np.median(lengths)))

        sequences: list[np.ndarray] = []
        for _, battery_df in ordered.groupby("battery_id", sort=False):
            scaled = self.scaler.transform(battery_df[self.feature_cols])
            sequences.append(scaled.astype(np.float32))
        return sequences

    def _chunk_sequences(self, sequences: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
        """Split sequences into median-length chunks and return padded chunks plus masks."""
        if self.sequence_length is None:
            lengths = np.array([len(sequence) for sequence in sequences])
            self.sequence_length = max(2, int(np.median(lengths)))

        tensors: list[torch.Tensor] = []
        masks: list[torch.Tensor] = []
        for sequence in sequences:
            for start in range(0, len(sequence), self.sequence_length):
                chunk = sequence[start : start + self.sequence_length]
                tensors.append(torch.tensor(chunk, dtype=torch.float32))
                masks.append(torch.ones(len(chunk), dtype=torch.float32))

        padded = nn.utils.rnn.pad_sequence(tensors, batch_first=True)
        mask = nn.utils.rnn.pad_sequence(masks, batch_first=True)
        return padded, mask

    def fit(
        self,
        df: pd.DataFrame,
        epochs: int = 60,
        batch_size: int = 32,
        lr: float = 0.001,
    ) -> "LSTMAutoencoder":
        """Train the autoencoder and set the anomaly threshold from reconstruction errors."""
        sequences = self._make_sequences(df, fit_scaler=True)
        padded_sequences, masks = self._chunk_sequences(sequences)
        dataset = TensorDataset(padded_sequences, masks)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=5, factor=0.5
        )
        self.train()

        for epoch in range(1, epochs + 1):
            epoch_losses: list[float] = []
            for batch, mask in loader:
                batch = batch.to(self.device)
                mask = mask.to(self.device).unsqueeze(-1)
                optimizer.zero_grad()
                reconstructed = self(batch)
                squared_error = (reconstructed - batch) ** 2
                loss = (squared_error * mask).sum() / (mask.sum() * self.input_size)
                loss.backward()
                optimizer.step()
                epoch_losses.append(float(loss.item()))

            mean_loss = float(np.mean(epoch_losses))
            scheduler.step(mean_loss)
            if epoch % 5 == 0 or epoch == 1:
                print(f"LSTM epoch {epoch}/{epochs} loss: {mean_loss:.6f}")

        errors = self._reconstruction_errors(df)
        mean_error = float(errors.mean())
        std_error = float(errors.std())
        self.threshold = mean_error + 1.5 * std_error
        print(
            f"Mean error: {mean_error:.4f} | Std: {std_error:.4f} | "
            f"Threshold: {self.threshold:.4f}"
        )
        output_path = Path("configs") / "lstm_autoencoder.pt"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": self.state_dict(),
                "threshold": self.threshold,
                "feature_cols": self.feature_cols,
                "scaler": self.scaler,
                "input_size": self.input_size,
                "hidden_size": self.hidden_size,
                "num_layers": self.num_layers,
                "sequence_length": self.sequence_length,
            },
            output_path,
        )
        return self

    def _reconstruction_errors(self, df: pd.DataFrame) -> np.ndarray:
        """Return per-sample reconstruction mean squared error."""
        sequences = self._make_sequences(df, fit_scaler=False)
        errors: list[np.ndarray] = []
        self.eval()
        with torch.no_grad():
            for sequence in sequences:
                tensor = torch.tensor(sequence, dtype=torch.float32).unsqueeze(0).to(self.device)
                reconstructed = self(tensor).squeeze(0).cpu().numpy()
                sequence_errors = np.mean((reconstructed - sequence) ** 2, axis=1)
                errors.append(sequence_errors)
        return np.concatenate(errors)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict per-cycle anomalies as 1 when reconstruction error exceeds threshold."""
        if self.threshold is None:
            raise ValueError("Model threshold is not set. Fit or load the model first.")
        errors = self._reconstruction_errors(df)
        return (errors > self.threshold).astype(int)

    def evaluate(self, df: pd.DataFrame) -> dict[str, Any]:
        """Evaluate predictions against the is_anomaly target and print metrics."""
        ordered = df.sort_values(["battery_id", "cycle_number"])
        y_true = ordered["is_anomaly"].astype(int).to_numpy()
        y_pred = self.predict(ordered)
        metrics = {
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "accuracy": accuracy_score(y_true, y_pred),
            "confusion_matrix": confusion_matrix(y_true, y_pred),
        }
        predicted_rate = float(y_pred.mean() * 100)
        actual_rate = float(y_true.mean() * 100)
        print(
            f"Anomaly rate predicted: {predicted_rate:.2f}% vs actual: {actual_rate:.2f}%"
        )
        print(metrics)
        return metrics


class SupervisedAnomalyDetector:
    """Supervised random forest detector for capacity-derived anomaly labels."""

    def __init__(self) -> None:
        """Initialize the scaler and balanced Random Forest classifier."""
        self.model = RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            class_weight="balanced",
            random_state=42,
        )
        self.scaler = StandardScaler()
        self.feature_cols: list[str] | None = None
        self.train_batteries: list[str] = []
        self.test_batteries: list[str] = []
        self.test_metrics: dict[str, Any] | None = None

    def fit(self, df: pd.DataFrame, test_size: float = 0.2) -> "SupervisedAnomalyDetector":
        """Train on a group-safe battery split and evaluate on the held-out batteries."""
        ordered = df.sort_values(["battery_id", "cycle_number"]).reset_index(drop=True)
        self.feature_cols = get_feature_cols(ordered)
        y = ordered["is_anomaly"].astype(int)
        groups = ordered["battery_id"]

        splitter = GroupShuffleSplit(n_splits=25, test_size=test_size, random_state=42)
        target_rate = float(y.mean())
        best_split: tuple[np.ndarray, np.ndarray] | None = None
        best_delta = float("inf")
        for train_idx, test_idx in splitter.split(ordered, y, groups):
            test_rate = float(y.iloc[test_idx].mean())
            delta = abs(test_rate - target_rate)
            if delta < best_delta:
                best_delta = delta
                best_split = (train_idx, test_idx)

        if best_split is None:
            raise ValueError("Unable to create a group-safe train/test split.")

        train_idx, test_idx = best_split
        train_df = ordered.iloc[train_idx]
        test_df = ordered.iloc[test_idx]

        self.train_batteries = sorted(train_df["battery_id"].unique().tolist())
        self.test_batteries = sorted(test_df["battery_id"].unique().tolist())
        print(f"RF train batteries: {self.train_batteries}")
        print(f"RF test batteries: {self.test_batteries}")

        x_train = self.scaler.fit_transform(train_df[self.feature_cols])
        y_train = train_df["is_anomaly"].astype(int)
        self.model.fit(x_train, y_train)
        self.test_metrics = self.evaluate(test_df)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict anomaly labels for a dataframe."""
        if self.feature_cols is None:
            self.feature_cols = get_feature_cols(df)
        x = self.scaler.transform(df[self.feature_cols])
        return self.model.predict(x)

    def evaluate(self, df: pd.DataFrame) -> dict[str, Any]:
        """Evaluate the supervised model and print metrics, report, AUC, and importances."""
        if self.feature_cols is None:
            self.feature_cols = get_feature_cols(df)
        y_true = df["is_anomaly"].astype(int).to_numpy()
        y_pred = self.predict(df)
        y_score = self.model.predict_proba(self.scaler.transform(df[self.feature_cols]))[:, 1]
        metrics = {
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "accuracy": accuracy_score(y_true, y_pred),
            "confusion_matrix": confusion_matrix(y_true, y_pred),
            "roc_auc": roc_auc_score(y_true, y_score),
        }
        print("RF classification report:")
        print(classification_report(y_true, y_pred, zero_division=0))
        print(f"RF ROC-AUC: {metrics['roc_auc']:.4f}")
        print("RF top 10 feature importances:")
        importance_df = pd.DataFrame(
            {
                "feature_name": self.feature_cols,
                "importance_score": self.model.feature_importances_,
            }
        ).sort_values("importance_score", ascending=False)
        print(importance_df.head(10).to_string(index=False))
        return metrics

    def save(self, path: str | Path = "configs/supervised_detector.pkl") -> None:
        """Save the supervised detector with pickle."""
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("wb") as file:
            pickle.dump(
                {
                    "model": self.model,
                    "scaler": self.scaler,
                    "feature_cols": self.feature_cols,
                    "train_batteries": self.train_batteries,
                    "test_batteries": self.test_batteries,
                },
                file,
            )

    def load(self, path: str | Path = "configs/supervised_detector.pkl") -> "SupervisedAnomalyDetector":
        """Load the supervised detector from pickle."""
        with Path(path).open("rb") as file:
            payload = pickle.load(file)
        self.model = payload["model"]
        self.scaler = payload["scaler"]
        self.feature_cols = payload["feature_cols"]
        self.train_batteries = payload.get("train_batteries", [])
        self.test_batteries = payload.get("test_batteries", [])
        return self


class DomainRuleDetector:
    """Explicit rule-based detector using domain thresholds.

    Serves as interpretable baseline and sanity check.
    """

    def __init__(self) -> None:
        """Initialize rule thresholds."""
        self.rules = {
            "capacity_threshold": 0.80,
            "voltage_drop_rate_threshold": -0.02,
            "rolling_std_capacity_threshold": 0.05,
            "thermal_stress_threshold": 10.0,
        }

    def _rule_masks(self, df: pd.DataFrame) -> dict[str, pd.Series]:
        """Return boolean masks for each domain rule."""
        masks: dict[str, pd.Series] = {}
        false_mask = pd.Series(False, index=df.index)
        masks["capacity_threshold"] = (
            df["health_pct"] < self.rules["capacity_threshold"] * 100
            if "health_pct" in df.columns
            else false_mask
        )
        masks["voltage_drop_rate"] = (
            df["voltage_drop_rate"] < self.rules["voltage_drop_rate_threshold"]
            if "voltage_drop_rate" in df.columns
            else false_mask
        )
        masks["rolling_std_capacity"] = (
            df["rolling_std_capacity"] > self.rules["rolling_std_capacity_threshold"]
            if "rolling_std_capacity" in df.columns
            else false_mask
        )
        masks["thermal_stress"] = (
            df["thermal_stress"] > self.rules["thermal_stress_threshold"]
            if "thermal_stress" in df.columns
            else false_mask
        )
        return masks

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict anomalies from explicit domain rules."""
        anomaly = pd.Series(False, index=df.index)
        for mask in self._rule_masks(df).values():
            anomaly |= mask
        return anomaly.astype(int).values

    def evaluate(self, df: pd.DataFrame) -> dict[str, Any]:
        """Evaluate rule predictions and print rule contribution counts."""
        y_true = df["is_anomaly"].astype(int).to_numpy()
        y_pred = self.predict(df)
        metrics = {
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "accuracy": accuracy_score(y_true, y_pred),
            "confusion_matrix": confusion_matrix(y_true, y_pred),
        }
        print("Rule contributions:")
        for rule_name, mask in self._rule_masks(df).items():
            count = int(mask.sum())
            pct = float(count / len(df) * 100) if len(df) else 0.0
            print(f"  {rule_name}: {count} cycles ({pct:.2f}%)")
        return metrics


def compare_models(
    df: pd.DataFrame,
) -> tuple[IsolationForestDetector, LSTMAutoencoder, SupervisedAnomalyDetector]:
    """Fit all detectors and print a side-by-side metric comparison table."""
    isolation_forest = IsolationForestDetector().fit(df)
    isolation_metrics = isolation_forest.evaluate(df)
    isolation_forest.evaluate_cv(df)

    input_size = len(get_feature_cols(df))
    lstm = LSTMAutoencoder(input_size=input_size).fit(df)
    lstm_metrics = lstm.evaluate(df)

    supervised = SupervisedAnomalyDetector().fit(df)
    supervised_metrics = supervised.test_metrics
    if supervised_metrics is None:
        supervised_metrics = supervised.evaluate(df)

    rules = DomainRuleDetector()
    rule_metrics = rules.evaluate(df)

    rows = [
        (
            "Precision",
            isolation_metrics["precision"],
            lstm_metrics["precision"],
            supervised_metrics["precision"],
            rule_metrics["precision"],
        ),
        (
            "Recall",
            isolation_metrics["recall"],
            lstm_metrics["recall"],
            supervised_metrics["recall"],
            rule_metrics["recall"],
        ),
        (
            "F1 Score",
            isolation_metrics["f1"],
            lstm_metrics["f1"],
            supervised_metrics["f1"],
            rule_metrics["f1"],
        ),
        (
            "Accuracy",
            isolation_metrics["accuracy"],
            lstm_metrics["accuracy"],
            supervised_metrics["accuracy"],
            rule_metrics["accuracy"],
        ),
    ]

    print("+------------------------------------------------------------------+")
    print("|                    MODEL COMPARISON                              |")
    print("+---------------+-----------+-------------+------------+-----------+")
    print("| Metric        | IF (unsup)| LSTM (unsup)| RF (super) | Rules     |")
    print("+---------------+-----------+-------------+------------+-----------+")
    for metric, if_value, lstm_value, rf_value, rule_value in rows:
        print(
            f"| {metric:<13} | {if_value:<9.2f} | {lstm_value:<11.2f} | "
            f"{rf_value:<10.2f} | {rule_value:<9.2f} |"
        )
    print("+---------------+-----------+-------------+------------+-----------+")
    print("IF/LSTM detect sensor-space outliers (unsupervised -- no label needed)")
    print("RF learns capacity-derived label patterns (supervised -- needs labels)")
    print("Rules apply explicit domain thresholds (interpretable baseline)")
    print("For production: use RF for known failure modes + IF for novel anomalies")
    print(
        "Note: LSTM trained as unsupervised autoencoder -- "
        "threshold tuned on training reconstruction error"
    )

    return isolation_forest, lstm, supervised


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    features_path = project_root / "data" / "processed" / "features.parquet"
    features_df = pd.read_parquet(features_path)
    isolation_model, lstm_model, supervised_model = compare_models(features_df)
    isolation_model.save(project_root / "configs" / "isolation_forest.pkl")
    supervised_model.save(project_root / "configs" / "supervised_detector.pkl")
    torch.save(
        {
            "model_state_dict": lstm_model.state_dict(),
            "threshold": lstm_model.threshold,
            "feature_cols": lstm_model.feature_cols,
            "scaler": lstm_model.scaler,
            "input_size": lstm_model.input_size,
            "hidden_size": lstm_model.hidden_size,
            "num_layers": lstm_model.num_layers,
            "sequence_length": lstm_model.sequence_length,
        },
        project_root / "configs" / "lstm_autoencoder.pt",
    )
