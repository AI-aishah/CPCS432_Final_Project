#!/usr/bin/env python3
"""Final TEST-only evaluation for the six classical models and two CNNs.

This script loads already-trained artifacts, predicts once on the held-out TEST
split, and writes the final JSON report plus two figures.  It never fits,
tunes, or changes a model checkpoint.  ``--cnn-training-curves`` is a separate
history-only route that does not load TEST data.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

# Keep Matplotlib's cache outside the project so evaluation creates only its
# intended report files.
os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "cpcs432_matplotlib_cache"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, UnidentifiedImageError
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from train_cnn import CLASS_TO_INDEX, SmallLesionCNN, architecture_config, preprocessing_config


# Project paths and evaluation configuration
PROJECT_ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = PROJECT_ROOT / "outputs" / "preparation" / "crop_manifest_margin40.csv"
FEATURE_PATHS = {
    "lbp": PROJECT_ROOT / "outputs" / "features" / "lbp" / "lbp_features.npz",
    "orb": PROJECT_ROOT / "outputs" / "features" / "orb" / "orb_features.npz",
}
MODEL_DIR = PROJECT_ROOT / "outputs" / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "final_evaluation"
RESULTS_PATH = OUTPUT_DIR / "test_results.json"
COMPARISON_PATH = OUTPUT_DIR / "model_comparison.png"
CONFUSION_PATH = OUTPUT_DIR / "confusion_matrices.png"
CURVES_PATH = OUTPUT_DIR / "cnn_training_curves.png"

CLASS_ORDER = ("PAI 3", "PAI 4", "PAI 5")
INDEX_TO_CLASS = {index: label for label, index in CLASS_TO_INDEX.items()}
SPLIT_COUNTS = {"train": 4719, "validation": 1010, "test": 1012}
TEST_SUPPORTS = {"PAI 3": 642, "PAI 4": 263, "PAI 5": 107}
IMAGE_SIZE = 128
BATCH_SIZE = 32


# Model specifications
@dataclass(frozen=True)
class FeatureTestData:
    features: np.ndarray
    labels: np.ndarray
    sample_ids: np.ndarray


@dataclass(frozen=True)
class ClassicalModel:
    key: str
    display_name: str
    family: str
    feature_kind: str
    feature_count: int
    path: Path


CLASSICAL_MODELS = (
    ClassicalModel("lbp_svm", "LBP + SVM", "LBP", "lbp", 10, MODEL_DIR / "lbp_svm.joblib"),
    ClassicalModel("lbp_knn", "LBP + KNN", "LBP", "lbp", 10, MODEL_DIR / "lbp_knn.joblib"),
    ClassicalModel("lbp_ann", "LBP + ANN", "LBP", "lbp", 10, MODEL_DIR / "lbp_ann.joblib"),
    ClassicalModel("orb_svm", "ORB + SVM", "ORB", "orb", 32, MODEL_DIR / "orb_svm.joblib"),
    ClassicalModel("orb_knn", "ORB + KNN", "ORB", "orb", 32, MODEL_DIR / "orb_knn.joblib"),
    ClassicalModel("orb_ann", "ORB + ANN", "ORB", "orb", 32, MODEL_DIR / "orb_ann.joblib"),
)
CNN_MODELS = (
    ("cnn_no_dropout", "CNN without Dropout", MODEL_DIR / "cnn_no_dropout.pt", 0.0),
    ("cnn_dropout", "CNN with Dropout (p=0.3)", MODEL_DIR / "cnn_dropout.pt", 0.3),
)


# Shared path and output helpers
def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def ensure_new(*paths: Path) -> None:
    for path in paths:
        require(not path.exists(), f"Refusing to overwrite existing output: {relative(path)}")


def archive_key(keys: set[str], split: str, role: str) -> str:
    choices = {
        "features": (f"features_{split}", f"X_{split}", f"x_{split}"),
        "labels": (f"labels_{split}", f"y_{split}"),
        "sample_ids": (f"sample_id_{split}", f"sample_ids_{split}"),
    }[role]
    key = next((candidate for candidate in choices if candidate in keys), None)
    require(key is not None, f"Feature archive has no {role} array for {split}.")
    return key


# Load and validate TEST inputs
def load_manifest() -> tuple[pd.DataFrame, dict[str, int]]:
    """Return ordered TEST rows and the TRAIN supports for the baseline."""

    required = {
        "crop_id",
        "crop_path",
        "split",
        "class",
        "group_id",
        "raw_label",
        "margin_percent_each_side",
    }
    require(MANIFEST_PATH.is_file(), f"Manifest is missing: {MANIFEST_PATH}")
    frame = pd.read_csv(MANIFEST_PATH, usecols=sorted(required))
    require(required.issubset(frame.columns), "Manifest is missing a required column.")
    require(frame["crop_id"].notna().all() and frame["crop_id"].is_unique, "Invalid crop IDs.")
    require(frame["crop_path"].notna().all() and frame["crop_path"].is_unique, "Invalid crop paths.")
    require(frame["group_id"].notna().all(), "Manifest has an empty image-group ID.")
    require(set(frame["split"].astype(str)) == set(SPLIT_COUNTS), "Unexpected manifest splits.")
    counts = {split: int((frame["split"] == split).sum()) for split in SPLIT_COUNTS}
    require(counts == SPLIT_COUNTS, f"Unexpected split counts: {counts}")
    require(set(frame["class"].astype(str)) == set(CLASS_ORDER), "Unexpected PAI classes.")

    raw_labels = pd.to_numeric(frame["raw_label"], errors="coerce")
    require(raw_labels.notna().all(), "Manifest has a non-numeric raw_label.")
    require(
        np.equal(raw_labels.to_numpy(float), np.floor(raw_labels.to_numpy(float))).all(),
        "Manifest has a non-integer raw_label.",
    )
    label_map = {3: "PAI 3", 4: "PAI 4", 5: "PAI 5"}
    raw_labels = raw_labels.astype(int)
    require(raw_labels.isin(label_map).all(), "raw_label is outside 3/4/5.")
    require((frame["class"].astype(str) == raw_labels.map(label_map)).all(), "class/raw_label mismatch.")
    margins = pd.to_numeric(frame["margin_percent_each_side"], errors="coerce")
    require(margins.notna().all() and (margins == 40).all(), "Expected 40%-context crops.")

    groups = {
        split: set(frame.loc[frame["split"] == split, "group_id"].astype(str))
        for split in SPLIT_COUNTS
    }
    require(
        not (groups["train"] & groups["validation"])
        and not (groups["train"] & groups["test"])
        and not (groups["validation"] & groups["test"]),
        "Source-image group leakage exists between splits.",
    )
    train_supports = {
        label: int(((frame["split"] == "train") & (frame["class"] == label)).sum())
        for label in CLASS_ORDER
    }
    test = frame.loc[frame["split"] == "test"].copy()
    test_supports = {label: int((test["class"] == label).sum()) for label in CLASS_ORDER}
    require(test_supports == TEST_SUPPORTS, f"Unexpected TEST supports: {test_supports}")
    return test, train_supports


def load_test_features(kind: str, manifest: pd.DataFrame) -> FeatureTestData:
    """Load only the TEST rows required by one frozen classical model family."""

    path = FEATURE_PATHS[kind]
    dimensions = {"lbp": 10, "orb": 32}
    require(path.is_file(), f"Feature archive is missing: {path}")
    with np.load(path, allow_pickle=False) as archive:
        keys = set(archive.files)
        features = np.asarray(archive[archive_key(keys, "test", "features")]).copy()
        labels = np.asarray(archive[archive_key(keys, "test", "labels")]).astype(str).copy()
        sample_ids = np.asarray(archive[archive_key(keys, "test", "sample_ids")]).astype(str).copy()
    require(
        features.shape == (SPLIT_COUNTS["test"], dimensions[kind]),
        f"Unexpected {kind} TEST shape.",
    )
    require(np.isfinite(features).all(), f"{kind} TEST features contain non-finite values.")
    require(
        np.array_equal(labels, manifest["class"].astype(str).to_numpy()),
        f"{kind} TEST labels do not match the manifest.",
    )
    require(
        np.array_equal(sample_ids, manifest["crop_id"].astype(str).to_numpy()),
        f"{kind} TEST IDs do not match the manifest.",
    )
    return FeatureTestData(features, labels, sample_ids)


# Load frozen models
def load_classical_model(spec: ClassicalModel) -> Any:
    require(spec.path.is_file(), f"Frozen model is missing: {spec.path}")
    try:
        model = joblib.load(spec.path)
    except Exception as error:
        raise RuntimeError(f"Could not load {spec.key}: {error}") from error
    require(
        hasattr(model, "predict") and hasattr(model, "classes_") and hasattr(model, "n_features_in_"),
        f"{spec.key} is not a fitted classifier.",
    )
    require(
        list(np.asarray(model.classes_).astype(str)) == list(CLASS_ORDER),
        f"{spec.key} has an unexpected class order.",
    )
    require(int(model.n_features_in_) == spec.feature_count, f"{spec.key} expects the wrong feature count.")
    return model


def load_cnn_model(key: str, path: Path, dropout: float) -> nn.Module:
    require(path.is_file(), f"CNN checkpoint is missing: {path}")
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise RuntimeError(f"Could not load {path.name}: {error}") from error
    require(checkpoint.get("experiment") == key, f"{path.name} records the wrong experiment.")
    require(
        checkpoint.get("architecture") == architecture_config(dropout),
        f"{path.name} architecture mismatch.",
    )
    require(checkpoint.get("class_to_index") == CLASS_TO_INDEX, f"{path.name} class mapping mismatch.")
    require(checkpoint.get("preprocessing") == preprocessing_config(), f"{path.name} preprocessing mismatch.")
    state = checkpoint.get("model_state_dict")
    require(isinstance(state, dict) and state, f"{path.name} has no model state.")
    require(
        all(torch.isfinite(value).all().item() for value in state.values()),
        f"{path.name} has non-finite weights.",
    )
    model = SmallLesionCNN(dropout)
    model.load_state_dict(state, strict=True)
    model.eval()
    require(
        sum(parameter.numel() for parameter in model.parameters()) == 22403,
        "Unexpected CNN parameter count.",
    )
    return model


# Prepare CNN TEST crops
def resolve_test_paths(manifest: pd.DataFrame) -> list[Path]:
    paths: list[Path] = []
    for crop_id, value in manifest[["crop_id", "crop_path"]].itertuples(index=False, name=None):
        path = Path(str(value))
        path = path if path.is_absolute() else PROJECT_ROOT / path
        require(path.is_file(), f"Missing TEST crop for {crop_id}: {path}")
        paths.append(path)
    require(len(paths) == SPLIT_COUNTS["test"] and len(set(paths)) == len(paths), "Invalid TEST crop paths.")
    return paths


class TestCropDataset(Dataset[tuple[Tensor, Tensor]]):
    def __init__(self, paths: list[Path], labels: np.ndarray) -> None:
        self.paths = paths
        self.labels = np.asarray(labels, dtype=np.int64)
        require(len(paths) == len(labels) == SPLIT_COUNTS["test"], "CNN TEST data is misaligned.")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        path = self.paths[index]
        try:
            with Image.open(path) as image:
                require(image.mode == "L", f"TEST crop is not grayscale: {path}")
                image.load()
                pixels = np.array(
                    image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR),
                    dtype=np.float32,
                    copy=True,
                ) / 255.0
        except (OSError, UnidentifiedImageError) as error:
            raise RuntimeError(f"Unreadable TEST crop {path}: {error}") from error
        return torch.from_numpy(pixels).unsqueeze(0), torch.tensor(self.labels[index], dtype=torch.long)


# Compute TEST metrics and predictions
def metric_report(labels: np.ndarray, predictions: np.ndarray) -> dict[str, Any]:
    labels = np.asarray(labels).astype(str)
    predictions = np.asarray(predictions).astype(str)
    require(len(labels) == len(predictions) == SPLIT_COUNTS["test"], "Wrong number of TEST predictions.")
    require(set(predictions).issubset(CLASS_ORDER), "A model predicted an unknown class.")
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predictions, labels=list(CLASS_ORDER), zero_division=0
    )
    matrix = confusion_matrix(labels, predictions, labels=list(CLASS_ORDER)).astype(int)
    require(
        np.array_equal(matrix.sum(axis=1), np.array([TEST_SUPPORTS[label] for label in CLASS_ORDER])),
        "Confusion-matrix supports do not match TEST.",
    )
    require(np.isfinite(np.concatenate((precision, recall, f1))).all(), "A metric is non-finite.")
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
        "class_order": list(CLASS_ORDER),
        "test_supports": {label: int(support[index]) for index, label in enumerate(CLASS_ORDER)},
        "confusion_matrix": matrix.tolist(),
        "per_class": {
            label: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, label in enumerate(CLASS_ORDER)
        },
    }


def predict_classical(model: Any, features: np.ndarray, key: str) -> np.ndarray:
    try:
        return np.asarray(model.predict(features)).astype(str)
    except Exception as error:
        raise RuntimeError(f"{key} TEST prediction failed: {error}") from error


def predict_cnn(model: nn.Module, loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    true_indices: list[int] = []
    predicted_indices: list[int] = []
    model.eval()
    with torch.no_grad():
        for images, labels in loader:
            require(images.shape[1:] == (1, IMAGE_SIZE, IMAGE_SIZE), "Unexpected CNN TEST image shape.")
            require(images.dtype == torch.float32, "CNN TEST images are not float32.")
            logits = model(images)
            require(logits.shape == (len(labels), len(CLASS_ORDER)), "CNN returned invalid logits.")
            true_indices.extend(labels.tolist())
            predicted_indices.extend(logits.argmax(dim=1).tolist())
    require(len(true_indices) == SPLIT_COUNTS["test"], "CNN did not predict every TEST sample.")
    return (
        np.asarray([INDEX_TO_CLASS[index] for index in true_indices], dtype=str),
        np.asarray([INDEX_TO_CLASS[index] for index in predicted_indices], dtype=str),
    )


# Generate evaluation plots
def save_comparison(results: list[dict[str, Any]]) -> None:
    names = [result["display_name"] for result in results]
    positions = np.arange(len(results))
    width = 0.37
    figure, axis = plt.subplots(figsize=(13, 6.5))
    for offset, metric, color in (
        (-width / 2, "accuracy", "#4C78A8"),
        (width / 2, "macro_f1", "#F58518"),
    ):
        bars = axis.bar(
            positions + offset,
            [row["metrics"][metric] for row in results],
            width,
            label=metric.replace("_", " ").title(),
            color=color,
        )
        axis.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    axis.set(ylim=(0, 1), ylabel="Score", title="Held-out TEST performance of frozen models")
    axis.set_xticks(positions, names, rotation=24, ha="right")
    axis.grid(axis="y", linestyle=":", alpha=0.5)
    axis.legend()
    figure.tight_layout()
    figure.savefig(COMPARISON_PATH, dpi=200)
    plt.close(figure)


def save_confusions(results: list[dict[str, Any]]) -> None:
    # Give the shared colorbar its own GridSpec column.  This avoids the
    # tight_layout/colorbar conflict that can overlap the rightmost matrices.
    figure = plt.figure(figsize=(18, 9.5), layout="constrained")
    grid = figure.add_gridspec(2, 5, width_ratios=(1, 1, 1, 1, 0.06))
    axes = np.asarray(
        [[figure.add_subplot(grid[row, column]) for column in range(4)] for row in range(2)]
    )
    colorbar_axis = figure.add_subplot(grid[:, 4])
    maximum = max(int(np.max(row["metrics"]["confusion_matrix"])) for row in results)
    image = None
    for axis, result in zip(axes.flat, results):
        matrix = np.asarray(result["metrics"]["confusion_matrix"])
        image = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=maximum)
        for row, column in np.ndindex(matrix.shape):
            value = int(matrix[row, column])
            color = "white" if value > maximum / 2 else "black"
            axis.text(column, row, value, ha="center", va="center", color=color)
        axis.set_xticks(range(3), CLASS_ORDER)
        axis.set_yticks(range(3), CLASS_ORDER)
        axis.set_xlabel("Predicted")
        axis.set_ylabel("True")
        axis.set_title(f"{result['display_name']}\nMacro-F1={result['metrics']['macro_f1']:.3f}")
    require(image is not None, "No confusion matrices were produced.")
    figure.colorbar(image, cax=colorbar_axis, label="TEST samples")
    figure.suptitle("Held-out TEST confusion matrices (rows=true, columns=predicted)")
    figure.savefig(CONFUSION_PATH, dpi=200)
    plt.close(figure)


# Generate CNN training curves
def load_history(path: Path, experiment: str) -> dict[str, Any]:
    require(path.is_file(), f"CNN history is missing: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Could not read {path.name}: {error}") from error
    history = payload.get("history")
    best = payload.get("best_checkpoint", {})
    require(
        payload.get("experiment") == experiment and isinstance(history, list) and history,
        f"Invalid {path.name}.",
    )
    epochs = [row.get("epoch") for row in history]
    require(epochs == list(range(1, len(history) + 1)), f"{path.name} epochs are not contiguous.")
    for row in history:
        for split in ("train", "validation"):
            values = row.get(split, {})
            require(
                all(
                    np.isfinite(float(values.get(metric, np.nan)))
                    for metric in ("loss", "accuracy")
                ),
                f"Invalid {split} metrics in {path.name}.",
            )
    best_epoch = best.get("epoch")
    require(isinstance(best_epoch, int) and best_epoch in epochs, f"Invalid best epoch in {path.name}.")
    losses = np.asarray([float(row["validation"]["loss"]) for row in history])
    require(
        np.isclose(losses[best_epoch - 1], losses.min(), rtol=1e-10, atol=1e-12),
        f"Best epoch is inconsistent in {path.name}.",
    )
    return payload


def plot_history(axis: Any, payload: dict[str, Any], metric: str, title: str) -> None:
    history = payload["history"]
    epochs = [row["epoch"] for row in history]
    best_epoch = int(payload["best_checkpoint"]["epoch"])
    axis.plot(epochs, [row["train"][metric] for row in history], "o-", ms=3.5, label="Training")
    axis.plot(epochs, [row["validation"][metric] for row in history], "o-", ms=3.5, label="Validation")
    axis.axvline(best_epoch, color="tab:green", linestyle="--", label=f"Best loss: {best_epoch}")
    axis.set(title=title, xlabel="Epoch", ylabel="Cross-entropy loss" if metric == "loss" else "Accuracy")
    axis.set_xticks(epochs)
    axis.grid(True, linestyle=":", alpha=0.5)
    axis.legend(fontsize=8)


def save_cnn_training_curves() -> None:
    """Create the requested history-only CNN figure without using TEST data."""

    ensure_new(CURVES_PATH)
    no_dropout = load_history(MODEL_DIR / "cnn_no_dropout_history.json", "cnn_no_dropout")
    dropout = load_history(MODEL_DIR / "cnn_dropout_history.json", "cnn_dropout")
    figure, axes = plt.subplots(2, 2, figsize=(14, 9))
    plot_history(axes[0, 0], no_dropout, "loss", "CNN without Dropout — loss")
    plot_history(axes[0, 1], no_dropout, "accuracy", "CNN without Dropout — accuracy")
    plot_history(axes[1, 0], dropout, "loss", "CNN with Dropout — loss")
    plot_history(axes[1, 1], dropout, "accuracy", "CNN with Dropout — accuracy")
    figure.suptitle("CNN training histories — recorded epochs only")
    figure.tight_layout()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(CURVES_PATH, dpi=200)
    plt.close(figure)
    print(f"Saved {relative(CURVES_PATH)}")


def majority_baseline(labels: np.ndarray, train_supports: dict[str, int]) -> dict[str, Any]:
    label = max(CLASS_ORDER, key=lambda name: (train_supports[name], -CLASS_TO_INDEX[name]))
    predictions = np.full(labels.shape, label, dtype=labels.dtype)
    return {
        "majority_class": label,
        "majority_class_support": int(np.sum(labels == label)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "selection_split": "train",
        "selection_class_supports": train_supports,
        "evaluation_split": "test",
    }


# Evaluate models on TEST
def evaluate_final() -> None:
    ensure_new(RESULTS_PATH, COMPARISON_PATH, CONFUSION_PATH)
    test_manifest, train_supports = load_manifest()
    lbp = load_test_features("lbp", test_manifest)
    orb = load_test_features("orb", test_manifest)
    require(
        np.array_equal(lbp.labels, orb.labels)
        and np.array_equal(lbp.sample_ids, orb.sample_ids),
        "LBP and ORB TEST rows are not aligned.",
    )

    loaded_classical = [(spec, load_classical_model(spec)) for spec in CLASSICAL_MODELS]
    loaded_cnns = [
        (key, name, path, load_cnn_model(key, path, dropout))
        for key, name, path, dropout in CNN_MODELS
    ]
    labels = lbp.labels
    feature_data = {"lbp": lbp, "orb": orb}
    results: list[dict[str, Any]] = []

    for spec, model in loaded_classical:
        predictions = predict_classical(model, feature_data[spec.feature_kind].features, spec.key)
        results.append({
            "key": spec.key,
            "display_name": spec.display_name,
            "family": spec.family,
            "input_source": relative(FEATURE_PATHS[spec.feature_kind]),
            "frozen_model": relative(spec.path),
            "metrics": metric_report(labels, predictions),
        })

    encoded_labels = np.asarray([CLASS_TO_INDEX[label] for label in labels], dtype=np.int64)
    dataset = TestCropDataset(resolve_test_paths(test_manifest), encoded_labels)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    for key, name, path, model in loaded_cnns:
        cnn_labels, predictions = predict_cnn(model, loader)
        require(np.array_equal(cnn_labels, labels), f"{name} labels do not match feature labels.")
        results.append({
            "key": key,
            "display_name": name,
            "family": "CNN",
            "input_source": relative(MANIFEST_PATH),
            "frozen_model": relative(path),
            "metrics": metric_report(labels, predictions),
        })

    require(len(results) == 8, "Expected six classical models and two CNNs.")
    order = {row["key"]: index for index, row in enumerate(results)}
    ranked = sorted(results, key=lambda row: (-row["metrics"]["macro_f1"], order[row["key"]]))
    baseline = majority_baseline(labels, train_supports)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    save_comparison(ranked)
    save_confusions(ranked)
    payload = {
        "task": "CPCS432 Assignment 1 final held-out TEST evaluation",
        "policy": {
            "test_use": "Final reporting only; no fitting, tuning, or checkpoint changes.",
            "class_order": list(CLASS_ORDER),
            "class_to_index": CLASS_TO_INDEX,
            "confusion_matrix_orientation": "rows=true labels; columns=predicted labels",
        },
        "integrity_checks": {
            "test_samples": SPLIT_COUNTS["test"],
            "test_supports": TEST_SUPPORTS,
            "feature_rows_match_manifest": True,
            "models_loaded": [row["key"] for row in results],
            "cnn_test_preprocessing": preprocessing_config(),
        },
        "test_majority_class_baseline": baseline,
        "models": results,
        "presentation_ranking_by_test_macro_f1": [row["key"] for row in ranked],
        "cnn_dropout_comparison": {
            key: next(row for row in results if row["key"] == key)["metrics"]
            for key in ("cnn_no_dropout", "cnn_dropout")
        },
        "artifacts_written": {
            "test_results_json": relative(RESULTS_PATH),
            "model_comparison_png": relative(COMPARISON_PATH),
            "confusion_matrices_png": relative(CONFUSION_PATH),
        },
    }
    RESULTS_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("Final TEST results (ranked by macro-F1):")
    for row in ranked:
        metrics = row["metrics"]
        print(
            f"  {row['display_name']}: accuracy={metrics['accuracy']:.4f}, "
            f"macro-P={metrics['macro_precision']:.4f}, "
            f"macro-R={metrics['macro_recall']:.4f}, "
            f"macro-F1={metrics['macro_f1']:.4f}"
        )
    print(f"Saved {relative(RESULTS_PATH)}, {relative(COMPARISON_PATH)}, and {relative(CONFUSION_PATH)}")


# Choose the evaluation workflow
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the eight frozen models on held-out TEST data."
    )
    parser.add_argument("--cnn-training-curves", action="store_true", help="Plot saved CNN histories only.")
    return parser.parse_args()


def main() -> None:
    if parse_args().cnn_training_curves:
        save_cnn_training_curves()
    else:
        evaluate_final()


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"ERROR: {error}")
        raise SystemExit(1) from error
