#!/usr/bin/env python3
"""Train six validation-only classical baselines on frozen LBP and ORB features.

Only TRAIN and VALIDATION arrays are loaded.  Each estimator is a Pipeline so
StandardScaler is fitted only on the TRAIN rows used for that fit.  TEST data
are reserved for evaluate_final.py.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "cpcs432_matplotlib_cache"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import numpy as np
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


PROJECT_ROOT = Path(__file__).resolve().parent
FEATURE_PATHS = {
    "lbp": PROJECT_ROOT / "outputs" / "features" / "lbp" / "lbp_features.npz",
    "orb": PROJECT_ROOT / "outputs" / "features" / "orb" / "orb_features.npz",
}
MODEL_DIR = PROJECT_ROOT / "outputs" / "models"
LEARNING_CURVE_PATH = (
    PROJECT_ROOT / "outputs" / "final_evaluation" / "classical_learning_curves.png"
)

CLASS_ORDER = ("PAI 3", "PAI 4", "PAI 5")
EXPECTED_SHAPES = {
    "lbp": {"train": (4719, 10), "validation": (1010, 10)},
    "orb": {"train": (4719, 32), "validation": (1010, 32)},
}
SEED = 42
LEARNING_CURVE_FRACTIONS = (0.25, 0.50, 0.75, 1.00)

# Hyperparameter grids for the classical classifiers
SVM_GRID = {
    "C": (0.1, 1.0, 10.0),
    "gamma": ("scale", 0.1),
    "class_weight": (None, "balanced"),
}
KNN_GRID = {
    "n_neighbors": (3, 5, 7, 9, 11, 15, 21),
    "weights": ("uniform", "distance"),
    "p": (1, 2),
}
ANN_GRID = {
    "hidden_layer_sizes": ((32,), (64,), (32, 16)),
    "alpha": (0.001, 0.01),
}


# Shared experiment data structures
@dataclass(frozen=True)
class SplitData:
    """Features, labels, and image groups for one verified split."""

    features: np.ndarray
    labels: np.ndarray
    sample_ids: np.ndarray
    group_ids: np.ndarray


@dataclass(frozen=True)
class Experiment:
    """Configuration shared by training, saving, and learning curves."""

    key: str
    title: str
    feature_kind: str
    estimator: str
    model_path: Path
    summary_path: Path
    accuracy_tie_breaker: bool


EXPERIMENTS = {
    "svm": Experiment(
        "svm",
        "LBP + SVM",
        "lbp",
        "svm",
        MODEL_DIR / "lbp_svm.joblib",
        MODEL_DIR / "lbp_svm_validation.json",
        False,
    ),
    "knn": Experiment(
        "knn",
        "LBP + KNN",
        "lbp",
        "knn",
        MODEL_DIR / "lbp_knn.joblib",
        MODEL_DIR / "lbp_knn_validation.json",
        True,
    ),
    "ann": Experiment(
        "ann",
        "LBP + ANN",
        "lbp",
        "ann",
        MODEL_DIR / "lbp_ann.joblib",
        MODEL_DIR / "lbp_ann_validation.json",
        True,
    ),
    "orb_svm": Experiment(
        "orb_svm",
        "ORB + SVM",
        "orb",
        "svm",
        MODEL_DIR / "orb_svm.joblib",
        MODEL_DIR / "orb_svm_validation.json",
        True,
    ),
    "orb_knn": Experiment(
        "orb_knn",
        "ORB + KNN",
        "orb",
        "knn",
        MODEL_DIR / "orb_knn.joblib",
        MODEL_DIR / "orb_knn_validation.json",
        True,
    ),
    "orb_ann": Experiment(
        "orb_ann",
        "ORB + ANN",
        "orb",
        "ann",
        MODEL_DIR / "orb_ann.joblib",
        MODEL_DIR / "orb_ann_validation.json",
        True,
    ),
}
LEARNING_CURVE_ORDER = ("svm", "knn", "ann", "orb_svm", "orb_knn", "orb_ann")


# Command-line and output helpers
def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train one validation-only LBP or ORB classical baseline."
    )
    parser.add_argument("--experiment", choices=tuple(EXPERIMENTS), default="svm")
    parser.add_argument("--features", type=Path, help="Optional replacement feature archive.")
    parser.add_argument("--model-output", type=Path, help="New model path; never overwrite.")
    parser.add_argument("--summary-output", type=Path, help="New JSON summary path; never overwrite.")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--learning-curves",
        action="store_true",
        help="Clone the six frozen selected pipelines for group-aware learning curves.",
    )
    parser.add_argument(
        "--learning-curves-output",
        type=Path,
        help="New PNG path for --learning-curves.",
    )
    args = parser.parse_args()
    if args.learning_curves_output is not None and not args.learning_curves:
        parser.error("--learning-curves-output requires --learning-curves.")
    return args


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def project_relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def fresh_output_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    require(
        args.model_output is not None and args.summary_output is not None,
        "Provide new --model-output and --summary-output paths.",
    )
    model_path = resolve_path(args.model_output)
    summary_path = resolve_path(args.summary_output)
    reserved = {
        path.resolve()
        for item in EXPERIMENTS.values()
        for path in (item.model_path, item.summary_path)
    }
    require(model_path.resolve() != summary_path.resolve(), "Model and summary paths must differ.")
    require(
        model_path.resolve() not in reserved and summary_path.resolve() not in reserved,
        "Frozen model and summary paths cannot be overwritten.",
    )
    require(
        not model_path.exists() and not summary_path.exists(),
        "Output paths must not already exist.",
    )
    return model_path, summary_path


def archive_key(keys: set[str], split: str, role: str) -> str:
    candidates = {
        "features": (f"features_{split}", f"X_{split}", f"x_{split}"),
        "labels": (f"labels_{split}", f"y_{split}"),
        "sample_ids": (f"sample_id_{split}", f"sample_ids_{split}"),
        "group_ids": (f"group_id_{split}", f"source_image_id_{split}"),
        "split_names": (f"split_{split}",),
    }[role]
    key = next((candidate for candidate in candidates if candidate in keys), None)
    require(key is not None, f"Archive has no {role} key for {split}.")
    return key


# Load TRAIN and VALIDATION feature data
def read_split(archive: Any, keys: set[str], split: str) -> SplitData:
    schema = {role: archive_key(keys, split, role) for role in (
        "features", "labels", "sample_ids", "group_ids", "split_names"
    )}
    features = np.asarray(archive[schema["features"]]).copy()
    labels = np.asarray(archive[schema["labels"]]).astype(str).copy()
    sample_ids = np.asarray(archive[schema["sample_ids"]]).astype(str).copy()
    group_ids = np.asarray(archive[schema["group_ids"]]).astype(str).copy()
    split_names = np.asarray(archive[schema["split_names"]]).astype(str)
    require(features.ndim == 2, f"{split} features must be a matrix.")
    require(
        all(array.ndim == 1 for array in (labels, sample_ids, group_ids, split_names)),
        f"{split} labels and identifiers must be vectors.",
    )
    require(
        len(features) == len(labels) == len(sample_ids) == len(group_ids) == len(split_names),
        f"{split} feature rows and identifiers are misaligned.",
    )
    require(np.isfinite(features).all(), f"{split} features contain non-finite values.")
    require(set(labels) == set(CLASS_ORDER), f"{split} labels are not PAI 3/4/5.")
    require(len(np.unique(sample_ids)) == len(sample_ids), f"{split} sample IDs are not unique.")
    require(set(split_names) == {split}, f"Archive rows are not all labelled {split}.")
    return SplitData(features, labels, sample_ids, group_ids)


def load_train_validation(feature_path: Path, feature_kind: str) -> tuple[SplitData, SplitData]:
    """Load only TRAIN and VALIDATION arrays and enforce group separation."""

    require(feature_path.is_file(), f"Feature archive is missing: {feature_path}")
    with np.load(feature_path, allow_pickle=False) as archive:
        require("metadata_json" in archive.files, "Feature archive lacks metadata_json.")
        metadata = json.loads(str(archive["metadata_json"]))
        require(
            {"train", "validation"}.issubset(metadata.get("split_order", [])),
            "Feature metadata does not define TRAIN and VALIDATION.",
        )
        keys = set(archive.files)
        train = read_split(archive, keys, "train")
        validation = read_split(archive, keys, "validation")
    expected = EXPECTED_SHAPES[feature_kind]
    require(train.features.shape == expected["train"], f"Unexpected TRAIN shape: {train.features.shape}.")
    require(
        validation.features.shape == expected["validation"],
        f"Unexpected VALIDATION shape: {validation.features.shape}.",
    )
    require(
        not (set(train.group_ids) & set(validation.group_ids)),
        "Leakage check failed: a source-image group appears in TRAIN and VALIDATION.",
    )
    return train, validation


# Measure validation performance
def validation_metrics(labels: np.ndarray, predictions: np.ndarray) -> dict[str, Any]:
    precision, recall, f1_values, support = precision_recall_fscore_support(
        labels, predictions, labels=list(CLASS_ORDER), zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_precision": float(
            precision_score(labels, predictions, labels=list(CLASS_ORDER), average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(labels, predictions, labels=list(CLASS_ORDER), average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(labels, predictions, labels=list(CLASS_ORDER), average="macro", zero_division=0)
        ),
        "class_order": list(CLASS_ORDER),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=list(CLASS_ORDER)).astype(int).tolist(),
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


# Configure SVM, KNN, and ANN pipelines
def grid_candidates(estimator: str) -> list[dict[str, Any]]:
    if estimator == "svm":
        return [
            {"C": C, "gamma": gamma, "class_weight": class_weight}
            for C, gamma, class_weight in itertools.product(
                SVM_GRID["C"], SVM_GRID["gamma"], SVM_GRID["class_weight"]
            )
        ]
    if estimator == "knn":
        return [
            {"n_neighbors": n_neighbors, "weights": weights, "p": p}
            for n_neighbors, weights, p in itertools.product(
                KNN_GRID["n_neighbors"], KNN_GRID["weights"], KNN_GRID["p"]
            )
        ]
    return [
        {"hidden_layer_sizes": layers, "alpha": alpha}
        for layers, alpha in itertools.product(
            ANN_GRID["hidden_layer_sizes"], ANN_GRID["alpha"]
        )
    ]


def make_pipeline(
    experiment: Experiment,
    parameters: dict[str, Any],
    seed: int,
    max_iter: int = 500,
) -> Pipeline:
    """Create one unchanged sklearn pipeline for the requested experiment."""

    scaler = StandardScaler(with_mean=True, with_std=True)
    if experiment.estimator == "svm":
        # Configure the SVM classifier.
        estimator = SVC(
            kernel="rbf",
            C=float(parameters["C"]),
            gamma=parameters["gamma"],
            class_weight=parameters["class_weight"],
            random_state=seed,
        )
    elif experiment.estimator == "knn":
        # Configure the KNN classifier.
        estimator = KNeighborsClassifier(
            n_neighbors=int(parameters["n_neighbors"]),
            weights=str(parameters["weights"]),
            metric="minkowski",
            p=int(parameters["p"]),
            algorithm="brute" if experiment.feature_kind == "orb" else "auto",
            n_jobs=1 if experiment.feature_kind == "orb" else None,
        )
    else:
        # Configure the ANN classifier.
        estimator = MLPClassifier(
            hidden_layer_sizes=tuple(parameters["hidden_layer_sizes"]),
            activation="relu",
            solver="adam",
            alpha=float(parameters["alpha"]),
            max_iter=max_iter,
            early_stopping=False,
            random_state=seed,
        )
    step_name = {"svm": "svc", "knn": "knn", "ann": "mlp"}[experiment.estimator]
    return Pipeline([("scaler", scaler), (step_name, estimator)])


def ann_training_details(model: Pipeline, caught: list[warnings.WarningMessage]) -> dict[str, Any]:
    mlp = model.named_steps["mlp"]
    messages = [
        str(item.message)
        for item in caught
        if issubclass(item.category, ConvergenceWarning)
    ]
    return {
        "n_iter": int(mlp.n_iter_),
        "max_iter": int(mlp.max_iter),
        "converged": not messages,
        "convergence_warning_count": len(messages),
    }


# Train and select models by validation
def fit_candidate(
    train: SplitData,
    validation: SplitData,
    experiment: Experiment,
    parameters: dict[str, Any],
    seed: int,
    grid_index: int,
    max_iter: int = 500,
) -> tuple[Pipeline, dict[str, Any]]:
    model = make_pipeline(experiment, parameters, seed, max_iter=max_iter)
    details: dict[str, Any] = {
        "grid_index": grid_index,
        "parameters": dict(parameters),
    }
    if experiment.estimator == "ann":
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(train.features, train.labels)
        details["training"] = ann_training_details(model, caught)
    else:
        model.fit(train.features, train.labels)
    details["validation"] = validation_metrics(
        validation.labels, model.predict(validation.features)
    )
    return model, details


def select_by_validation(
    train: SplitData,
    validation: SplitData,
    experiment: Experiment,
    seed: int,
) -> tuple[Pipeline, dict[str, Any], list[dict[str, Any]]]:
    """Select maximum validation macro-F1, then the documented tie breaker."""

    tested: list[dict[str, Any]] = []
    best_model: Pipeline | None = None
    best_result: dict[str, Any] | None = None
    for index, parameters in enumerate(grid_candidates(experiment.estimator), start=1):
        model, result = fit_candidate(
            train, validation, experiment, parameters, seed, index
        )
        tested.append(result)
        if best_result is None:
            best_model, best_result = model, result
            continue
        candidate_metrics = result["validation"]
        current_metrics = best_result["validation"]
        better_f1 = candidate_metrics["macro_f1"] > current_metrics["macro_f1"]
        better_accuracy = (
            experiment.accuracy_tie_breaker
            and candidate_metrics["macro_f1"] == current_metrics["macro_f1"]
            and candidate_metrics["accuracy"] > current_metrics["accuracy"]
        )
        if better_f1 or better_accuracy:
            best_model, best_result = model, result
    require(best_model is not None and best_result is not None, "No grid candidate was fitted.")
    return best_model, best_result, tested


def grid_definition(estimator: str) -> dict[str, Any]:
    if estimator == "svm":
        return {name: list(values) for name, values in SVM_GRID.items()}
    if estimator == "knn":
        return {name: list(values) for name, values in KNN_GRID.items()}
    return {
        "hidden_layer_sizes": [list(values) for values in ANN_GRID["hidden_layer_sizes"]],
        "alpha": list(ANN_GRID["alpha"]),
        "activation": "relu",
        "solver": "adam",
        "max_iter": 500,
        "early_stopping": False,
    }


def pipeline_description(experiment: Experiment, max_iter: int = 500) -> list[str]:
    if experiment.estimator == "svm":
        estimator = "SVC(kernel='rbf')"
    elif experiment.estimator == "knn":
        estimator = (
            "KNeighborsClassifier(metric='minkowski', algorithm='brute', n_jobs=1)"
            if experiment.feature_kind == "orb"
            else "KNeighborsClassifier(metric='minkowski', algorithm='auto')"
        )
    else:
        estimator = (
            "MLPClassifier(activation='relu', solver='adam', "
            f"max_iter={max_iter}, early_stopping=False)"
        )
    return ["StandardScaler(with_mean=True, with_std=True)", estimator]


# Save validation summaries
def write_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def build_summary(
    experiment: Experiment,
    feature_path: Path,
    train: SplitData,
    validation: SplitData,
    seed: int,
    selected: dict[str, Any],
    tested: list[dict[str, Any]],
    saved_refit: dict[str, Any] | None,
) -> dict[str, Any]:
    """Keep concise provenance for a fresh reproduction."""

    final_result = saved_refit or selected
    selected_configuration: dict[str, Any] = selected
    if saved_refit is not None:
        selected_configuration = {
            "selected_from_500_iteration_grid": selected,
            "saved_1000_iteration_refit": saved_refit,
        }
    summary: dict[str, Any] = {
        "experiment": experiment.key,
        "feature_kind": experiment.feature_kind,
        "random_seed": seed,
        "feature_archive": project_relative(feature_path),
        "splits_used": {
            "train_samples": len(train.labels),
            "validation_samples": len(validation.labels),
            "feature_dimension": int(train.features.shape[1]),
            "train_group_count": len(np.unique(train.group_ids)),
            "validation_group_count": len(np.unique(validation.group_ids)),
            "shared_train_validation_groups": 0,
        },
        "evaluation_protocol": {
            "fit_split": "train only",
            "selection_split": "validation only",
            "test_evaluation": "not performed; TEST arrays were not loaded",
            "selection_metric": "validation macro_f1",
            "tie_handling": (
                "validation accuracy, then fixed grid order"
                if experiment.accuracy_tie_breaker
                else "fixed grid order for exact macro-F1 ties"
            ),
        },
        "pipeline": {
            "steps": pipeline_description(
                experiment, 1000 if saved_refit is not None else 500
            ),
            "scaler_fit_data": "TRAIN only via Pipeline.fit",
        },
        "grid": {
            "parameters": grid_definition(experiment.estimator),
            "tested_configurations": tested,
        },
        "selected_configuration": selected_configuration,
        "validation_metrics": final_result["validation"],
    }
    if saved_refit is not None:
        summary["post_selection_convergence_adjustment"] = {
            "part_of_grid_search": False,
            "reason": "The selected ORB ANN configuration is refit once at max_iter=1000.",
            "only_changed_setting": {"max_iter": {"before": 500, "after": 1000}},
            "fit_data": "original TRAIN split only",
            "validation_metrics_after_refit": saved_refit["validation"],
        }
    return summary


def report_result(
    experiment: Experiment,
    selected: dict[str, Any],
    saved_refit: dict[str, Any] | None,
    model_path: Path,
    summary_path: Path,
) -> None:
    result = saved_refit or selected
    metrics = result["validation"]
    print(
        f"{experiment.title}: grid #{selected['grid_index']} selected; "
        f"validation macro-F1={metrics['macro_f1']:.4f}, accuracy={metrics['accuracy']:.4f}"
    )
    if saved_refit is not None:
        training = saved_refit["training"]
        print(
            "  ORB ANN saved as the selected configuration refit at "
            f"max_iter=1000 (converged={training['converged']})."
        )
    print(f"  saved: {project_relative(model_path)}")
    print(f"  saved: {project_relative(summary_path)}")


def load_frozen_pipeline(experiment: Experiment, train: SplitData) -> Pipeline:
    require(experiment.model_path.is_file(), f"Missing frozen model: {experiment.model_path}")
    model = joblib.load(experiment.model_path)
    require(isinstance(model, Pipeline), f"{experiment.title} is not a Pipeline.")
    require(
        "scaler" in model.named_steps and isinstance(model.named_steps["scaler"], StandardScaler),
        f"{experiment.title} does not contain StandardScaler.",
    )
    require(
        int(model.n_features_in_) == train.features.shape[1],
        f"{experiment.title} feature dimension does not match its archive.",
    )
    require(
        np.array_equal(np.asarray(model.classes_).astype(str), np.asarray(CLASS_ORDER)),
        f"{experiment.title} class order is not PAI 3/4/5.",
    )
    return model


# Generate group-aware learning curves
def group_complete_subsets(train: SplitData, seed: int) -> list[dict[str, Any]]:
    """Create nested 25/50/75/100% TRAIN subsets of complete image groups."""

    splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
    fold_of_row = np.full(len(train.labels), -1, dtype=int)
    for fold, (_, held_out) in enumerate(
        splitter.split(np.zeros((len(train.labels), 1)), train.labels, train.group_ids)
    ):
        fold_of_row[held_out] = fold
    require(np.all(fold_of_row >= 0), "A TRAIN row was not assigned to a learning-curve fold.")
    for group_id in np.unique(train.group_ids):
        require(
            len(np.unique(fold_of_row[train.group_ids == group_id])) == 1,
            f"Group {group_id} was split across learning-curve folds.",
        )

    totals = np.asarray([np.sum(train.labels == label) for label in CLASS_ORDER], dtype=float)

    def prefix_error(order: tuple[int, ...]) -> float:
        error = 0.0
        for count, fraction in enumerate(LEARNING_CURVE_FRACTIONS[:-1], start=1):
            mask = np.isin(fold_of_row, order[:count])
            observed = np.asarray([np.sum(mask & (train.labels == label)) for label in CLASS_ORDER])
            error += float(np.sum(((observed - fraction * totals) / (fraction * totals)) ** 2))
            error += float(((mask.mean() - fraction) / fraction) ** 2)
        return error

    order = min(itertools.permutations(range(4)), key=prefix_error)
    subsets: list[dict[str, Any]] = []
    for count, fraction in enumerate(LEARNING_CURVE_FRACTIONS, start=1):
        mask = np.isin(fold_of_row, order[:count])
        class_counts = {label: int(np.sum(mask & (train.labels == label))) for label in CLASS_ORDER}
        require(all(class_counts.values()), f"{fraction:.0%} subset lacks a PAI class.")
        subsets.append(
            {
                "mask": mask,
                "fraction": fraction,
                "sample_count": int(mask.sum()),
                "group_count": int(len(np.unique(train.group_ids[mask]))),
            }
        )
    require(np.all(subsets[-1]["mask"]), "The 100% subset does not contain all TRAIN rows.")
    return subsets


def learning_curve(
    experiment: Experiment,
    model: Pipeline,
    train: SplitData,
    validation: SplitData,
    subsets: list[dict[str, Any]],
) -> dict[str, Any]:
    points: list[dict[str, Any]] = []
    for subset in subsets:
        mask = subset["mask"]
        temporary = clone(model)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            temporary.fit(train.features[mask], train.labels[mask])
        train_score = validation_metrics(
            train.labels[mask], temporary.predict(train.features[mask])
        )["macro_f1"]
        validation_score = validation_metrics(
            validation.labels, temporary.predict(validation.features)
        )["macro_f1"]
        points.append(
            {
                "fraction": subset["fraction"],
                "sample_count": subset["sample_count"],
                "group_count": subset["group_count"],
                "train_macro_f1": train_score,
                "validation_macro_f1": validation_score,
            }
        )
    return {"title": experiment.title, "points": points}


def save_learning_curve_figure(curves: list[dict[str, Any]], output_path: Path) -> None:
    require(not output_path.exists(), f"Refusing to overwrite {output_path}.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, 3, figsize=(18, 10), sharey=True)
    for axis, curve in zip(axes.ravel(), curves):
        points = curve["points"]
        counts = [point["sample_count"] for point in points]
        fractions = [point["fraction"] for point in points]
        axis.plot(counts, [point["train_macro_f1"] for point in points], "o-", label="TRAIN")
        axis.plot(
            counts,
            [point["validation_macro_f1"] for point in points],
            "o-",
            label="VALIDATION",
        )
        axis.set_title(curve["title"])
        axis.set_xlabel("TRAIN samples (complete groups)")
        axis.set_ylabel("Macro-F1")
        axis.set_ylim(0.0, 1.03)
        axis.set_xticks(counts)
        axis.set_xticklabels([f"{count}\n({fraction:.0%})" for count, fraction in zip(counts, fractions)])
        axis.grid(True, linestyle=":", alpha=0.5)
        axis.legend()
    figure.suptitle("Classical learning curves: selected pipelines, TRAIN/VALIDATION only")
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def run_learning_curves(seed: int, output_path: Path) -> None:
    require(seed == SEED, f"Learning curves require seed {SEED}.")
    lbp_train, lbp_validation = load_train_validation(FEATURE_PATHS["lbp"], "lbp")
    orb_train, orb_validation = load_train_validation(FEATURE_PATHS["orb"], "orb")
    for left, right, name in (
        (lbp_train, orb_train, "TRAIN"),
        (lbp_validation, orb_validation, "VALIDATION"),
    ):
        require(
            np.array_equal(left.sample_ids, right.sample_ids)
            and np.array_equal(left.labels, right.labels)
            and np.array_equal(left.group_ids, right.group_ids),
            f"LBP and ORB {name} rows are not aligned.",
        )
    subsets = group_complete_subsets(lbp_train, seed)
    data = {"lbp": (lbp_train, lbp_validation), "orb": (orb_train, orb_validation)}
    curves = []
    for key in LEARNING_CURVE_ORDER:
        experiment = EXPERIMENTS[key]
        train, validation = data[experiment.feature_kind]
        model = load_frozen_pipeline(experiment, train)
        curves.append(learning_curve(experiment, model, train, validation, subsets))
    save_learning_curve_figure(curves, output_path)
    print(f"Learning curves saved: {project_relative(output_path)}")


# Run training or learning-curve workflows
def main() -> None:
    args = parse_args()
    if args.learning_curves:
        require(
            args.features is None and args.model_output is None and args.summary_output is None,
            "Learning curves use the verified frozen feature archives and models.",
        )
        output_path = (
            resolve_path(args.learning_curves_output)
            if args.learning_curves_output is not None
            else LEARNING_CURVE_PATH
        )
        run_learning_curves(args.seed, output_path)
        return

    experiment = EXPERIMENTS[args.experiment]
    random.seed(args.seed)
    np.random.seed(args.seed)
    feature_path = (
        resolve_path(args.features)
        if args.features is not None
        else FEATURE_PATHS[experiment.feature_kind]
    )
    model_path, summary_path = fresh_output_paths(args)
    train, validation = load_train_validation(feature_path, experiment.feature_kind)
    model, selected, tested = select_by_validation(train, validation, experiment, args.seed)

    saved_refit: dict[str, Any] | None = None
    if experiment.key == "orb_ann":
        model, saved_refit = fit_candidate(
            train,
            validation,
            experiment,
            selected["parameters"],
            args.seed,
            selected["grid_index"],
            max_iter=1000,
        )
        require(
            saved_refit["training"]["converged"],
            "The selected ORB ANN did not converge at max_iter=1000; no artifacts were written.",
        )

    summary = build_summary(
        experiment,
        feature_path,
        train,
        validation,
        args.seed,
        selected,
        tested,
        saved_refit,
    )
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    write_json(summary, summary_path)
    report_result(experiment, selected, saved_refit, model_path, summary_path)


if __name__ == "__main__":
    main()
