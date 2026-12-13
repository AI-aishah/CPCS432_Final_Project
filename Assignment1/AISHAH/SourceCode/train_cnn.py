#!/usr/bin/env python3
"""Train the two controlled CNN baselines using TRAIN and VALIDATION crops only.

The experiments share one architecture and training loop.  They differ only in
the classifier-head dropout probability: 0.0 or 0.3.  TEST crop paths are
never resolved or opened here.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from torch import Tensor, nn
from torch.optim import Adam
from torch.utils.data import DataLoader, Dataset


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = PROJECT_ROOT / "outputs" / "preparation" / "crop_manifest_margin40.csv"
MODEL_DIR = PROJECT_ROOT / "outputs" / "models"
CLASS_ORDER = ("PAI 3", "PAI 4", "PAI 5")
CLASS_TO_INDEX = {label: index for index, label in enumerate(CLASS_ORDER)}
RAW_TO_CLASS = {3: "PAI 3", 4: "PAI 4", 5: "PAI 5"}
EXPECTED_COUNTS = {"train": 4719, "validation": 1010}
SEED = 42
IMAGE_SIZE = 128
BATCH_SIZE = 32
LEARNING_RATE = 0.001
MAX_EPOCHS = 20
EARLY_STOPPING_PATIENCE = 5


# Experiment data structures
@dataclass(frozen=True)
class CropSample:
    crop_path: Path
    label_index: int
    crop_id: str
    group_id: str


@dataclass(frozen=True)
class CNNExperiment:
    key: str
    title: str
    dropout_probability: float
    checkpoint_path: Path
    history_path: Path


EXPERIMENTS = {
    "no_dropout": CNNExperiment(
        "cnn_no_dropout",
        "CNN without Dropout",
        0.0,
        MODEL_DIR / "cnn_no_dropout.pt",
        MODEL_DIR / "cnn_no_dropout_history.json",
    ),
    "dropout": CNNExperiment(
        "cnn_dropout",
        "CNN with Dropout",
        0.3,
        MODEL_DIR / "cnn_dropout.pt",
        MODEL_DIR / "cnn_dropout_history.json",
    ),
}


# Command-line and path helpers
def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train one CNN baseline on TRAIN crops and select by VALIDATION loss."
    )
    parser.add_argument("--experiment", choices=tuple(EXPERIMENTS), required=True)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def project_relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


# Load TRAIN and VALIDATION crops
def read_train_validation_manifest(
    manifest_path: Path,
) -> tuple[dict[str, list[CropSample]], dict[str, int]]:
    """Read and validate TRAIN/VALIDATION metadata without opening TEST crops."""

    required_columns = {
        "crop_id",
        "crop_path",
        "split",
        "class",
        "group_id",
        "raw_label",
        "margin_percent_each_side",
    }
    require(manifest_path.is_file(), f"Crop manifest is missing: {manifest_path}")
    # Read only the fields needed for TRAIN/VALIDATION loading. TEST crop
    # files are never resolved or opened by this training script.
    frame = pd.read_csv(manifest_path, usecols=sorted(required_columns))
    require(
        required_columns.issubset(frame.columns),
        f"Manifest is missing: {sorted(required_columns - set(frame.columns))}",
    )
    require(frame["split"].notna().all(), "Manifest contains an empty split value.")
    selected = frame.loc[frame["split"].isin(EXPECTED_COUNTS)].copy()
    counts = {split: int((selected["split"] == split).sum()) for split in EXPECTED_COUNTS}
    require(counts == EXPECTED_COUNTS, f"Unexpected split counts: {counts}")
    require(
        selected["crop_id"].notna().all()
        and selected["crop_path"].notna().all()
        and selected["group_id"].notna().all(),
        "TRAIN/VALIDATION manifest fields are incomplete.",
    )
    require(
        selected["crop_id"].nunique() == len(selected)
        and selected["crop_path"].nunique() == len(selected),
        "TRAIN/VALIDATION crop IDs or paths are duplicated.",
    )
    require(set(selected["class"].astype(str)) == set(CLASS_ORDER), "Unexpected PAI classes.")
    raw_labels = pd.to_numeric(selected["raw_label"], errors="coerce")
    require(raw_labels.notna().all(), "Manifest has a non-numeric raw_label.")
    require(
        np.equal(raw_labels.to_numpy(dtype=float), np.floor(raw_labels.to_numpy(dtype=float))).all(),
        "Manifest has a non-integer raw_label.",
    )
    raw_labels = raw_labels.astype(int)
    require(raw_labels.isin(RAW_TO_CLASS).all(), "raw_label is outside 3/4/5.")
    require(
        (selected["class"].astype(str) == raw_labels.map(RAW_TO_CLASS)).all(),
        "class and raw_label disagree.",
    )
    margins = pd.to_numeric(selected["margin_percent_each_side"], errors="coerce")
    require(margins.notna().all() and (margins == 40).all(), "Crops are not 40%-context crops.")

    samples_by_split: dict[str, list[CropSample]] = {}
    group_counts: dict[str, int] = {}
    for split in EXPECTED_COUNTS:
        samples: list[CropSample] = []
        rows = selected.loc[selected["split"] == split]
        for crop_id, crop_path_value, label, group_id in rows[
            ["crop_id", "crop_path", "class", "group_id"]
        ].itertuples(index=False, name=None):
            crop_path = Path(str(crop_path_value))
            crop_path = crop_path if crop_path.is_absolute() else PROJECT_ROOT / crop_path
            label = str(label)
            require(
                crop_path.parent.name == label.lower().replace(" ", "_"),
                f"{crop_id}: crop folder does not match class {label}.",
            )
            samples.append(
                CropSample(crop_path, CLASS_TO_INDEX[label], str(crop_id), str(group_id))
            )
        samples_by_split[split] = samples
        group_counts[split] = len({sample.group_id for sample in samples})

    train_groups = {sample.group_id for sample in samples_by_split["train"]}
    validation_groups = {sample.group_id for sample in samples_by_split["validation"]}
    require(not (train_groups & validation_groups), "TRAIN/VALIDATION group leakage detected.")
    return samples_by_split, group_counts


# Preprocess grayscale CNN crops
def load_crop(crop_path: Path) -> Tensor:
    """Decode one grayscale crop and resize it in memory to 128 by 128."""

    require(crop_path.is_file(), f"Crop is missing: {crop_path}")
    try:
        with Image.open(crop_path) as image:
            require(image.mode == "L", f"Crop is not grayscale: {crop_path}")
            image.load()
            resized = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
            pixels = np.array(resized, dtype=np.float32, copy=True) / 255.0
    except (OSError, UnidentifiedImageError) as error:
        raise RuntimeError(f"Unreadable crop {crop_path}: {error}") from error
    return torch.from_numpy(pixels).unsqueeze(0)


class LesionCropDataset(Dataset[tuple[Tensor, Tensor]]):
    def __init__(self, samples: list[CropSample]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        sample = self.samples[index]
        return load_crop(sample.crop_path), torch.tensor(sample.label_index, dtype=torch.long)


# CNN architecture
class SmallLesionCNN(nn.Module):
    """Three convolution blocks followed by a 32-unit classifier head."""

    def __init__(self, dropout_probability: float = 0.0) -> None:
        super().__init__()
        require(0.0 <= dropout_probability < 1.0, "Dropout probability must be in [0, 1).")
        self.dropout_probability = float(dropout_probability)
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(p=self.dropout_probability),
            nn.Linear(32, 3),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        return self.classifier(self.features(inputs))


# Configure deterministic training
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def class_weights(train_samples: list[CropSample]) -> tuple[Tensor, dict[str, Any]]:
    counts = {
        label: sum(sample.label_index == index for sample in train_samples)
        for label, index in CLASS_TO_INDEX.items()
    }
    require(len(train_samples) == EXPECTED_COUNTS["train"], "Unexpected TRAIN sample count.")
    require(all(counts.values()), "A TRAIN class has no samples.")
    weights = {
        label: len(train_samples) / (len(CLASS_ORDER) * counts[label])
        for label in CLASS_ORDER
    }
    tensor = torch.tensor([weights[label] for label in CLASS_ORDER], dtype=torch.float32)
    return tensor, {
        "source_split": "train only",
        "formula": "w_c = N / (K * n_c), with K=3",
        "train_class_counts": counts,
        "weights_by_class": weights,
        "weight_tensor_order": list(CLASS_ORDER),
        "weight_tensor": [float(value) for value in tensor.tolist()],
    }


def architecture_config(dropout_probability: float) -> dict[str, Any]:
    """Return the checkpoint contract consumed by evaluate_final.py."""

    return {
        "input_shape_per_sample": [1, IMAGE_SIZE, IMAGE_SIZE],
        "feature_blocks": [
            "Conv2d(1, 8, kernel_size=3, padding=1) -> ReLU -> MaxPool2d(2)",
            "Conv2d(8, 16, kernel_size=3, padding=1) -> ReLU -> MaxPool2d(2)",
            "Conv2d(16, 32, kernel_size=3, padding=1) -> ReLU -> MaxPool2d(2)",
            "AdaptiveAvgPool2d((4, 4))",
        ],
        "classifier": [
            "Flatten",
            "Linear(512, 32)",
            "ReLU",
            f"Dropout(p={dropout_probability})",
            "Linear(32, 3 logits)",
        ],
        "dropout_probability": dropout_probability,
        "batch_norm": False,
        "other_regularization": "none (Adam weight_decay=0.0)",
    }


def preprocessing_config() -> dict[str, Any]:
    return {
        "image_size": IMAGE_SIZE,
        "channels": 1,
        "color_mode": "L",
        "resize": "PIL bilinear at load/cache time only",
        "normalization": "float32 pixels / 255.0 to [0, 1]",
        "augmentation": "none",
    }


def make_loaders(
    train_samples: list[CropSample], validation_samples: list[CropSample]
) -> tuple[DataLoader, DataLoader]:
    train_loader = DataLoader(
        LesionCropDataset(train_samples),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
        num_workers=0,
        pin_memory=False,
        drop_last=False,
    )
    validation_loader = DataLoader(
        LesionCropDataset(validation_samples),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        drop_last=False,
    )
    return train_loader, validation_loader


# Compute CNN metrics
def check_batch(images: Tensor, labels: Tensor) -> None:
    require(
        images.shape[1:] == (1, IMAGE_SIZE, IMAGE_SIZE) and images.dtype == torch.float32,
        f"Unexpected image batch: {tuple(images.shape)}, {images.dtype}.",
    )
    require(
        labels.ndim == 1 and labels.dtype == torch.long and torch.all((0 <= labels) & (labels < 3)),
        "Unexpected labels in batch.",
    )


def classification_metrics(labels: list[int], predictions: list[int]) -> dict[str, Any]:
    class_ids = list(range(len(CLASS_ORDER)))
    precision, recall, f1_values, support = precision_recall_fscore_support(
        labels, predictions, labels=class_ids, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_precision": float(
            precision_score(labels, predictions, labels=class_ids, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(labels, predictions, labels=class_ids, average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(labels, predictions, labels=class_ids, average="macro", zero_division=0)
        ),
        "class_order": list(CLASS_ORDER),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=class_ids).astype(int).tolist(),
        "per_class": {
            label: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1_values[index]),
                "support": int(support[index]),
            }
            for index, label in enumerate(CLASS_ORDER)
        },
    }


# CNN training and validation
def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: Adam | None = None,
) -> dict[str, Any]:
    """Run one TRAIN epoch when optimizer is provided, otherwise VALIDATION."""

    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_samples = 0
    labels_all: list[int] = []
    predictions_all: list[int] = []
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch_index, (images, labels) in enumerate(loader):
            if batch_index == 0:
                check_batch(images, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            require(logits.shape == (len(labels), 3), f"Unexpected logits shape: {tuple(logits.shape)}")
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += float(loss.item()) * len(labels)
            total_samples += len(labels)
            labels_all.extend(labels.tolist())
            predictions_all.extend(logits.argmax(dim=1).tolist())
    require(total_samples == len(loader.dataset), "An epoch did not process every sample.")
    metrics = classification_metrics(labels_all, predictions_all)
    metrics["loss"] = total_loss / total_samples
    return metrics


def compact_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    return {name: float(metrics[name]) for name in ("loss", "accuracy", "macro_f1")}


def clone_state_dict(model: nn.Module) -> dict[str, Tensor]:
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


# Verify checkpoint compatibility
def require_matching_metrics(
    expected: dict[str, Any], observed: dict[str, Any], context: str
) -> None:
    """Verify that a saved best checkpoint reproduces its validation metrics."""

    for name in ("loss", "accuracy", "macro_precision", "macro_recall", "macro_f1"):
        require(
            np.isclose(expected[name], observed[name], rtol=0.0, atol=1e-8),
            f"{context}: {name} differs after reload.",
        )
    require(expected["class_order"] == observed["class_order"], f"{context}: class order differs.")
    require(
        expected["confusion_matrix"] == observed["confusion_matrix"],
        f"{context}: confusion matrix differs after reload.",
    )
    for label in CLASS_ORDER:
        require(
            expected["per_class"][label]["support"] == observed["per_class"][label]["support"],
            f"{context}: {label} support differs after reload.",
        )
        for name in ("precision", "recall", "f1"):
            require(
                np.isclose(
                    expected["per_class"][label][name],
                    observed["per_class"][label][name],
                    rtol=0.0,
                    atol=1e-8,
                ),
                f"{context}: {label} {name} differs after reload.",
                )


# Control the dropout comparison
def build_controlled_model(experiment: CNNExperiment) -> tuple[SmallLesionCNN, dict[str, Any]]:
    """Construct a reproducible model and prove dropout changes no trainable tensor.

    The p=0.3 experiment must begin from the same seeded trainable state as
    p=0.0. Dropout itself has no parameters, so a seed reset immediately before
    each construction makes this a small, explicit control check without
    reading or modifying a previous experiment's artifacts.
    """

    require(
        experiment.dropout_probability in {0.0, 0.3},
        f"Unsupported dropout probability: {experiment.dropout_probability}",
    )
    if experiment.dropout_probability == 0.0:
        set_seed(SEED)
        model = SmallLesionCNN(0.0)
        return model, {
            "seed_reset_immediately_before_model_construction": True,
            "dropout_probability": 0.0,
            "dropout_comparison": "not applicable to the no-dropout reference model",
        }

    set_seed(SEED)
    no_dropout_model = SmallLesionCNN(0.0)
    reference_state = clone_state_dict(no_dropout_model)
    reference_shapes = {
        name: list(parameter.shape)
        for name, parameter in no_dropout_model.named_parameters()
    }
    reference_count = sum(parameter.numel() for parameter in no_dropout_model.parameters())

    set_seed(SEED)
    model = SmallLesionCNN(0.3)
    model_shapes = {name: list(parameter.shape) for name, parameter in model.named_parameters()}
    model_count = sum(parameter.numel() for parameter in model.parameters())
    require(reference_shapes == model_shapes, "Dropout changed trainable parameter shapes.")
    require(reference_count == model_count, "Dropout changed the trainable parameter count.")
    require(
        all(torch.equal(reference_state[name], model.state_dict()[name]) for name in reference_state),
        "Seed-reset no-dropout/dropout models do not have identical initial tensors.",
    )
    require(
        isinstance(no_dropout_model.classifier[3], nn.Dropout)
        and isinstance(model.classifier[3], nn.Dropout)
        and no_dropout_model.classifier[3].p == 0.0
        and model.classifier[3].p == 0.3,
        "The controlled models do not differ only in classifier-head dropout.",
    )
    return model, {
        "seed_reset_immediately_before_each_model_construction": True,
        "reference_dropout_probability": 0.0,
        "dropout_probability": 0.3,
        "trainable_parameter_names_and_shapes_identical": True,
        "trainable_parameter_count": model_count,
        "initial_trainable_tensors_identical_after_seed_reset": True,
        "only_nonparameter_difference": "classifier[3] Dropout probability: 0.0 versus 0.3",
    }


# Save training history
def write_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


# Train, save, and validate each CNN experiment
def train_experiment(experiment: CNNExperiment, manifest_path: Path) -> None:
    """Train one dropout setting and save its best-validation checkpoint."""

    require(
        not experiment.checkpoint_path.exists() and not experiment.history_path.exists(),
        "Refusing to overwrite an existing checkpoint or history.",
    )
    set_seed(SEED)
    samples, group_counts = read_train_validation_manifest(manifest_path)
    train_samples = samples["train"]
    validation_samples = samples["validation"]
    weight_tensor, weight_info = class_weights(train_samples)
    train_loader, validation_loader = make_loaders(train_samples, validation_samples)

    device = torch.device("cpu")
    require(device.type == "cpu", "This controlled experiment must run on CPU.")
    model, control_checks = build_controlled_model(experiment)
    model = model.to(device)
    require(
        sum(parameter.numel() for parameter in model.parameters()) == 22403,
        "Unexpected CNN parameter count.",
    )
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=0.0)

    history: list[dict[str, Any]] = []
    best_loss = float("inf")
    best_epoch = 0
    best_metrics: dict[str, Any] | None = None
    best_state: dict[str, Tensor] | None = None
    no_improvement_epochs = 0
    stopped_early = False

    print(
        f"Training {experiment.title}: TRAIN={len(train_samples)}, "
        f"VALIDATION={len(validation_samples)}, dropout={experiment.dropout_probability}"
    )
    for epoch in range(1, MAX_EPOCHS + 1):
        train_metrics = run_epoch(model, train_loader, criterion, optimizer)
        validation_metrics = run_epoch(model, validation_loader, criterion)
        improved = validation_metrics["loss"] < best_loss
        if improved:
            best_loss = float(validation_metrics["loss"])
            best_epoch = epoch
            best_metrics = validation_metrics
            best_state = clone_state_dict(model)
            no_improvement_epochs = 0
        else:
            no_improvement_epochs += 1
        history.append(
            {
                "epoch": epoch,
                "train": compact_metrics(train_metrics),
                "validation": compact_metrics(validation_metrics),
                "new_best_validation_loss": improved,
                "consecutive_non_improving_epochs": no_improvement_epochs,
            }
        )
        print(
            f"  epoch {epoch:02d}: train loss={train_metrics['loss']:.4f}, "
            f"val loss={validation_metrics['loss']:.4f}, "
            f"val macro-F1={validation_metrics['macro_f1']:.4f}"
        )
        if no_improvement_epochs >= EARLY_STOPPING_PATIENCE:
            stopped_early = True
            break

    require(best_state is not None and best_metrics is not None, "No best checkpoint was recorded.")
    model.load_state_dict(best_state)
    architecture = architecture_config(experiment.dropout_probability)
    preprocessing = preprocessing_config()
    hyperparameters = {
        "seed": SEED,
        "device": "cpu",
        "batch_size": BATCH_SIZE,
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "weight_decay": 0.0,
        "loss": "CrossEntropyLoss with TRAIN-only class weights",
        "max_epochs": MAX_EPOCHS,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
    }
    checkpoint = {
        "format_version": 1,
        "experiment": experiment.key,
        "model_state_dict": best_state,
        "architecture": architecture,
        "class_to_index": CLASS_TO_INDEX,
        "preprocessing": preprocessing,
        "training_hyperparameters": hyperparameters,
        "class_weights": weight_info,
        "best_epoch": best_epoch,
        "best_validation_loss": best_loss,
    }
    experiment.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, experiment.checkpoint_path)

    # This mirrors the evaluator's strict checkpoint contract without loading
    # TEST data or performing another optimization step.
    reloaded_checkpoint = torch.load(
        experiment.checkpoint_path, map_location=device, weights_only=True
    )
    require(
        reloaded_checkpoint["experiment"] == experiment.key,
        "Saved checkpoint records the wrong experiment.",
    )
    require(
        reloaded_checkpoint["architecture"] == architecture,
        "Saved checkpoint architecture does not match the trained model.",
    )
    require(
        reloaded_checkpoint["class_to_index"] == CLASS_TO_INDEX,
        "Saved checkpoint class encoding is incorrect.",
    )
    require(
        reloaded_checkpoint["preprocessing"] == preprocessing,
        "Saved checkpoint preprocessing contract is incorrect.",
    )
    reloaded_model = SmallLesionCNN(experiment.dropout_probability).to(device)
    reloaded_model.load_state_dict(reloaded_checkpoint["model_state_dict"], strict=True)
    reloaded_metrics = run_epoch(reloaded_model, validation_loader, criterion)
    require_matching_metrics(
        best_metrics,
        reloaded_metrics,
        "Saved CNN checkpoint",
    )

    history_payload = {
        "experiment": experiment.key,
        "checkpoint": project_relative(experiment.checkpoint_path),
        "evaluation_protocol": {
            "fit_split": "train only",
            "validation": "model.eval() with torch.no_grad(); selected by lowest loss",
            "test_evaluation": "not performed; TEST crop paths were not resolved or opened",
        },
        "architecture": architecture,
        "preprocessing": preprocessing,
        "splits": {
            "train_samples": len(train_samples),
            "validation_samples": len(validation_samples),
            "train_group_count": group_counts["train"],
            "validation_group_count": group_counts["validation"],
            "shared_train_validation_groups": 0,
        },
        "hyperparameters": hyperparameters,
        "class_weights": weight_info,
        "control_checks": control_checks,
        "history": history,
        "best_checkpoint": {"epoch": best_epoch, "validation_metrics": best_metrics},
        "final_epoch": {"epoch": history[-1]["epoch"], "metrics": history[-1]},
        "stopping": {
            "stopped_early": stopped_early,
            "best_epoch": best_epoch,
            "final_epoch": history[-1]["epoch"],
            "consecutive_non_improving_epochs_at_stop": no_improvement_epochs,
        },
        "checkpoint_reload_verification": {
            "passed": True,
            "validation_metrics": reloaded_metrics,
            "tolerance": 1e-8,
        },
    }
    write_json(history_payload, experiment.history_path)
    print(
        f"  saved best epoch {best_epoch}: validation loss={best_loss:.4f}, "
        f"macro-F1={best_metrics['macro_f1']:.4f}"
    )
    print(f"  saved: {project_relative(experiment.checkpoint_path)}")
    print(f"  saved: {project_relative(experiment.history_path)}")


# Run the requested CNN experiment
def main() -> None:
    args = parse_args()
    train_experiment(EXPERIMENTS[args.experiment], resolve_path(args.manifest))


if __name__ == "__main__":
    main()
