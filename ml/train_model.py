import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DATA_DIR = Path("data")
OUTPUT_DIR = Path("model")
WINDOW_SIZE = 100
STEP_SIZE = 50
AXES = ["fx", "fy", "fz"]


@dataclass
class WindowSample:
    features: list[float]
    label: str
    source: str


def load_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    expected = {"timestamp", *AXES}
    missing = expected.difference(frame.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
    frame = frame.dropna(subset=AXES)
    return frame.sort_values("timestamp").reset_index(drop=True)


def axis_features(values: np.ndarray, prefix: str) -> dict[str, float]:
    diffs = np.diff(values) if len(values) > 1 else np.array([0.0])
    return {
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_std": float(np.std(values)),
        f"{prefix}_min": float(np.min(values)),
        f"{prefix}_max": float(np.max(values)),
        f"{prefix}_range": float(np.max(values) - np.min(values)),
        f"{prefix}_energy": float(np.mean(values**2)),
        f"{prefix}_mad": float(np.mean(np.abs(values - np.mean(values)))),
        f"{prefix}_diff_std": float(np.std(diffs)),
    }


def extract_window_features(window: pd.DataFrame) -> dict[str, float]:
    features: dict[str, float] = {}
    for axis in AXES:
        features.update(axis_features(window[axis].to_numpy(dtype=np.float64), axis))

    magnitude = np.sqrt(
        np.sum(window[AXES].to_numpy(dtype=np.float64) ** 2, axis=1)
    )
    features.update(axis_features(magnitude, "mag"))

    timestamps = window["timestamp"].to_numpy(dtype=np.float64)
    if len(timestamps) > 1:
        deltas = np.diff(timestamps)
        features["sample_dt_mean_ms"] = float(np.mean(deltas))
        features["sample_dt_std_ms"] = float(np.std(deltas))
    else:
        features["sample_dt_mean_ms"] = 0.0
        features["sample_dt_std_ms"] = 0.0
    return features


def iter_windows(frame: pd.DataFrame, label: str, source: str) -> Iterable[WindowSample]:
    if len(frame) < WINDOW_SIZE:
        return
    for start in range(0, len(frame) - WINDOW_SIZE + 1, STEP_SIZE):
        window = frame.iloc[start : start + WINDOW_SIZE]
        features = extract_window_features(window)
        yield WindowSample(
            features=[features[name] for name in sorted(features)],
            label=label,
            source=source,
        )


def load_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    rows: list[list[float]] = []
    labels: list[str] = []
    groups: list[str] = []
    feature_names: list[str] | None = None

    for path in sorted(DATA_DIR.glob("*.csv")):
        frame = load_csv(path)
        label = path.stem.split("_")[0]
        window_iter = list(iter_windows(frame, label, path.name))
        if not window_iter:
            continue
        if feature_names is None:
            feature_names = sorted(extract_window_features(frame.iloc[:WINDOW_SIZE]).keys())
        for sample in window_iter:
            rows.append(sample.features)
            labels.append(sample.label)
            groups.append(sample.source)

    if not rows or feature_names is None:
        raise RuntimeError("No training windows were created from the CSV files.")

    return (
        np.asarray(rows, dtype=np.float64),
        np.asarray(labels),
        np.asarray(groups),
        feature_names,
    )


def evaluate_model(x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> None:
    splitter = LeaveOneGroupOut()
    predictions: list[str] = []
    truth: list[str] = []

    for train_idx, test_idx in splitter.split(x, y, groups):
        pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=4000,
                        class_weight="balanced",
                    ),
                ),
            ]
        )
        pipeline.fit(x[train_idx], y[train_idx])
        fold_pred = pipeline.predict(x[test_idx])
        predictions.extend(fold_pred.tolist())
        truth.extend(y[test_idx].tolist())

    print("Leave-one-file-out evaluation")
    print(classification_report(truth, predictions, digits=4))


def train_final_model(x: np.ndarray, y: np.ndarray) -> Pipeline:
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=4000,
                    class_weight="balanced",
                ),
            ),
        ]
    )
    pipeline.fit(x, y)
    return pipeline


def export_model(pipeline: Pipeline, feature_names: list[str]) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    scaler: StandardScaler = pipeline.named_steps["scaler"]
    classifier: LogisticRegression = pipeline.named_steps["classifier"]

    model_payload = {
        "labels": classifier.classes_.tolist(),
        "feature_names": feature_names,
        "window_size": WINDOW_SIZE,
        "step_size": STEP_SIZE,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "coefficients": classifier.coef_.tolist(),
        "intercepts": classifier.intercept_.tolist(),
    }

    output_path = OUTPUT_DIR / "activity_model.json"
    output_path.write_text(json.dumps(model_payload, indent=2))
    return output_path


def main() -> None:
    x, y, groups, feature_names = load_dataset()
    print(f"Windows: {len(x)}")
    print(f"Features: {len(feature_names)}")
    print(f"Classes: {sorted(set(y.tolist()))}")

    evaluate_model(x, y, groups)
    pipeline = train_final_model(x, y)
    output_path = export_model(pipeline, feature_names)
    print(f"Saved model to {output_path}")


if __name__ == "__main__":
    main()
