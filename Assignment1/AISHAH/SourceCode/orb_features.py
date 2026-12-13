#!/usr/bin/env python3
"""Extract 32-bin ORB Bag-of-Visual-Words features from frozen crops.

The vocabulary is fitted from a reservoir sample of TRAIN descriptors only.
VALIDATION and TEST use that unchanged binary vocabulary, so no held-out data
influences the feature setup.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2

os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "cpcs432_matplotlib_cache"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = PROJECT_ROOT / "outputs" / "preparation" / "crop_manifest_margin40.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "features" / "orb"

SEED = 42
SPLITS = ("train", "validation", "test")
CLASSES = ("PAI 3", "PAI 4", "PAI 5")
VOCABULARY_SIZE = 32
MAX_TRAIN_DESCRIPTORS = 20_000
VOCABULARY_ITERATIONS = 10
DESCRIPTOR_BYTES = 32
ORB_SETTINGS = {
    "nfeatures": 500,
    "scaleFactor": 1.2,
    "nlevels": 8,
    "edgeThreshold": 31,
    "firstLevel": 0,
    "WTA_K": 2,
    "patchSize": 31,
    "fastThreshold": 20,
}
SPLIT_SHAPES = {"train": (4719, 32), "validation": (1010, 32), "test": (1012, 32)}
SPLIT_CLASS_COUNTS = {
    "train": {"PAI 3": 2994, "PAI 4": 1229, "PAI 5": 496},
    "validation": {"PAI 3": 641, "PAI 4": 263, "PAI 5": 106},
    "test": {"PAI 3": 642, "PAI 4": 263, "PAI 5": 107},
}
SPLIT_GROUP_COUNTS = {"train": 2747, "validation": 589, "test": 588}
REQUIRED_COLUMNS = {
    "crop_id",
    "crop_path",
    "split",
    "class",
    "source_image_id",
    "group_id",
    "crop_width",
    "crop_height",
    "margin_fraction_each_side",
    "crop_mode",
    "is_resized",
}


@dataclass(frozen=True)
class VisualSample:
    image: np.ndarray
    keypoints: list[Any]
    histogram: np.ndarray


# Shared path and argument helpers
def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def project_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract Hamming BoVW features from frozen ORB crops.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--max-train-descriptors", type=int, default=MAX_TRAIN_DESCRIPTORS)
    return parser.parse_args()


# Load and validate the crop manifest
def load_manifest(path: Path) -> pd.DataFrame:
    """Check the frozen split and group assignment without changing row order."""

    require(path.is_file(), f"Manifest is missing: {path}")
    frame = pd.read_csv(path, usecols=sorted(REQUIRED_COLUMNS))
    require(REQUIRED_COLUMNS.issubset(frame.columns), "Manifest is missing required columns.")
    require(len(frame) == sum(shape[0] for shape in SPLIT_SHAPES.values()), "Unexpected manifest size.")
    for column in ("crop_id", "crop_path", "source_image_id", "group_id"):
        require(
            frame[column].notna().all() and frame[column].astype(str).str.strip().ne("").all(),
            f"Manifest has an empty {column}.",
        )
    require(frame["crop_id"].is_unique, "Invalid crop IDs.")
    require(frame["crop_path"].is_unique, "Invalid crop paths.")
    require(set(frame["split"].astype(str)) == set(SPLITS), "Unexpected split names.")
    require(set(frame["class"].astype(str)) == set(CLASSES), "Unexpected PAI classes.")

    for split in SPLITS:
        subset = frame.loc[frame["split"] == split]
        counts = subset["class"].value_counts().reindex(CLASSES, fill_value=0).astype(int).to_dict()
        require(len(subset) == SPLIT_SHAPES[split][0], f"Unexpected {split} size.")
        require(counts == SPLIT_CLASS_COUNTS[split], f"Unexpected {split} class counts.")
        require(subset["group_id"].nunique() == SPLIT_GROUP_COUNTS[split], f"Unexpected {split} group count.")

    group_splits = frame.groupby("group_id", observed=True)["split"].nunique()
    source_splits = frame.groupby("source_image_id", observed=True)["split"].nunique()
    source_groups = frame.groupby("source_image_id", observed=True)["group_id"].nunique()
    require((group_splits == 1).all() and (source_splits == 1).all(), "Source-image leakage across splits.")
    require((source_groups == 1).all(), "A source image has multiple group IDs.")
    require(
        np.allclose(
            pd.to_numeric(frame["margin_fraction_each_side"]).to_numpy(float),
            0.40,
            atol=1e-12,
            rtol=0.0,
        ),
        "Expected fixed 40%-context crops.",
    )
    require(frame["crop_mode"].astype(str).str.strip().eq("L").all(), "Expected grayscale crops.")
    widths = pd.to_numeric(frame["crop_width"])
    heights = pd.to_numeric(frame["crop_height"])
    require((widths > 0).all() and (heights > 0).all(), "Invalid crop dimensions.")
    resized = frame["is_resized"].astype(str).str.strip().str.casefold()
    require(resized.isin({"false", "0", "no", "n"}).all(), "Crops must remain unresized.")
    return frame


# Read crops and compute ORB descriptors
def crop_path(value: str) -> Path:
    path = Path(value)
    require(not path.is_absolute() and ".." not in path.parts, f"Unsafe crop path: {value}")
    require(path.parts[:3] == ("outputs", "preparation", "crops_margin40"), "Unexpected crop directory.")
    return PROJECT_ROOT / path


def read_crop(row: pd.Series) -> np.ndarray:
    path = crop_path(str(row["crop_path"]))
    require(path.is_file(), f"Crop is missing: {path}")
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    require(image is not None and image.dtype == np.uint8 and image.ndim == 2, f"Unreadable grayscale crop: {path}")
    require(image.shape == (int(row["crop_height"]), int(row["crop_width"])), "Crop size mismatch.")
    return image


def make_orb() -> cv2.ORB:
    orb = cv2.ORB_create(
        **ORB_SETTINGS,
        scoreType=cv2.ORB_HARRIS_SCORE,
    )
    require(orb.descriptorSize() == DESCRIPTOR_BYTES, "Unexpected ORB descriptor size.")
    return orb


def describe(image: np.ndarray, orb: cv2.ORB) -> tuple[list[Any], np.ndarray]:
    keypoints, descriptors = orb.detectAndCompute(image, None)
    keypoints = list(keypoints) if keypoints is not None else []
    descriptors = np.empty((0, DESCRIPTOR_BYTES), dtype=np.uint8) if descriptors is None else descriptors
    require(
        descriptors.dtype == np.uint8 and descriptors.ndim == 2 and descriptors.shape[1] == DESCRIPTOR_BYTES,
        "Unexpected ORB descriptor array.",
    )
    require(len(keypoints) == len(descriptors), "ORB keypoint/descriptor mismatch.")
    return keypoints, descriptors


# Build a TRAIN-only ORB vocabulary
def update_reservoir(reservoir: np.ndarray, seen: int, descriptors: np.ndarray, rng: random.Random) -> int:
    """Uniform reservoir sampling over the complete stream of TRAIN descriptors."""

    for descriptor in descriptors:
        if seen < len(reservoir):
            reservoir[seen] = descriptor
        else:
            replacement = rng.randrange(seen + 1)
            if replacement < len(reservoir):
                reservoir[replacement] = descriptor
        seen += 1
    return seen


def scan_train(
    train: pd.DataFrame, orb: cv2.ORB, maximum: int, seed: int
) -> tuple[np.ndarray, int, dict[str, list[str]]]:
    require(maximum >= VOCABULARY_SIZE, "Descriptor reservoir is too small.")
    reservoir = np.empty((maximum, DESCRIPTOR_BYTES), dtype=np.uint8)
    seen = 0
    rng = random.Random(seed)
    nonzero = {label: [] for label in CLASSES}
    for _, row in train.iterrows():
        _, descriptors = describe(read_crop(row), orb)
        if len(descriptors):
            nonzero[str(row["class"])].append(str(row["crop_id"]))
            seen = update_reservoir(reservoir, seen, descriptors, rng)
    sampled = min(seen, maximum)
    require(sampled >= VOCABULARY_SIZE, "TRAIN has too few ORB descriptors.")
    return reservoir[:sampled].copy(), seen, nonzero


def assign_words(descriptors: np.ndarray, vocabulary: np.ndarray) -> np.ndarray:
    require(len(descriptors) > 0, "Cannot assign an empty descriptor set.")
    require(vocabulary.shape == (VOCABULARY_SIZE, DESCRIPTOR_BYTES), "Invalid vocabulary shape.")
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False).match(descriptors, vocabulary)
    require(len(matches) == len(descriptors), "Hamming assignment did not cover every descriptor.")
    assignments = np.empty(len(descriptors), dtype=np.int32)
    for match in matches:
        assignments[match.queryIdx] = match.trainIdx
    require(((assignments >= 0) & (assignments < VOCABULARY_SIZE)).all(), "Invalid visual-word assignment.")
    return assignments


def fit_vocabulary(sample: np.ndarray, seed: int) -> tuple[np.ndarray, dict[str, int]]:
    """Binary k-means-style updates: Hamming assignment and per-bit majority prototypes."""

    require(sample.ndim == 2 and sample.shape[1] == DESCRIPTOR_BYTES and sample.dtype == np.uint8, "Invalid vocabulary sample.")
    require(len(sample) >= VOCABULARY_SIZE, "Too few sampled descriptors.")
    rng = random.Random(seed)
    vocabulary = sample[rng.sample(range(len(sample)), VOCABULARY_SIZE)].copy()
    empty_clusters = 0
    iterations = 0
    for iteration in range(1, VOCABULARY_ITERATIONS + 1):
        assignments = assign_words(sample, vocabulary)
        updated = vocabulary.copy()
        for word in range(VOCABULARY_SIZE):
            cluster = sample[assignments == word]
            if len(cluster) == 0:
                updated[word] = sample[rng.randrange(len(sample))]
                empty_clusters += 1
            else:
                majority = (np.unpackbits(cluster, axis=1).sum(axis=0) * 2 >= len(cluster)).astype(np.uint8)
                updated[word] = np.packbits(majority)
        iterations = iteration
        if np.array_equal(updated, vocabulary):
            break
        vocabulary = updated
    return vocabulary, {"iterations_run": iterations, "empty_cluster_reinitializations": empty_clusters}


def select_visual_ids(train: pd.DataFrame, nonzero: dict[str, list[str]], seed: int) -> dict[str, str]:
    rng = random.Random(seed)
    selected: dict[str, str] = {}
    for label in CLASSES:
        choices = nonzero[label] or train.loc[train["class"] == label, "crop_id"].astype(str).tolist()
        require(choices, f"No TRAIN crop for {label}.")
        selected[label] = choices[rng.randrange(len(choices))]
    return selected


# Extract ORB features
def extract_features(
    frames: dict[str, pd.DataFrame], vocabulary: np.ndarray, orb: cv2.ORB, selected_ids: dict[str, str]
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, np.ndarray]], dict[str, VisualSample]]:
    selected = {sample_id: label for label, sample_id in selected_ids.items()}
    feature_sets: dict[str, np.ndarray] = {}
    audit: dict[str, dict[str, np.ndarray]] = {}
    visuals: dict[str, VisualSample] = {}
    for split in SPLITS:
        frame = frames[split]
        features = np.zeros(SPLIT_SHAPES[split], dtype=np.float32)
        keypoints = np.zeros(len(frame), dtype=np.int32)
        descriptors = np.zeros(len(frame), dtype=np.int32)
        zero = np.zeros(len(frame), dtype=bool)
        for index, (_, row) in enumerate(frame.iterrows()):
            image = read_crop(row)
            points, rows = describe(image, orb)
            keypoints[index], descriptors[index] = len(points), len(rows)
            if len(rows):
                histogram = np.bincount(assign_words(rows, vocabulary), minlength=VOCABULARY_SIZE).astype(np.float32)
                histogram /= float(len(rows))
                features[index] = histogram
            else:
                zero[index] = True
                histogram = features[index]
            label = selected.get(str(row["crop_id"]))
            if label is not None:
                require(split == "train" and str(row["class"]) == label, "Visualization must stay in TRAIN.")
                visuals[label] = VisualSample(image.copy(), points, histogram.copy())
        feature_sets[split] = features
        audit[split] = {"keypoint_count": keypoints, "descriptor_count": descriptors, "zero_descriptor": zero}
        print(f"  {split}: {len(features)} crops")
    require(set(visuals) == set(CLASSES), "Missing TRAIN visualization sample.")
    return feature_sets, audit, visuals


def validate_features(feature_sets: dict[str, np.ndarray], audit: dict[str, dict[str, np.ndarray]]) -> None:
    for split, features in feature_sets.items():
        zero = audit[split]["zero_descriptor"]
        require(features.shape == SPLIT_SHAPES[split], f"Unexpected {split} feature shape.")
        require(np.isfinite(features).all() and (features >= 0).all(), f"Invalid {split} features.")
        require(np.array_equal(zero, audit[split]["descriptor_count"] == 0), "Incorrect zero-descriptor mask.")
        require(np.array_equal(audit[split]["keypoint_count"], audit[split]["descriptor_count"]), "Keypoint/descriptor mismatch.")
        sums = features.sum(axis=1, dtype=np.float64)
        require(np.allclose(sums[~zero], 1.0, atol=1e-6, rtol=0.0), "Nonempty histograms are not L1-normalized.")
        require(np.allclose(sums[zero], 0.0, atol=1e-7, rtol=0.0), "Zero-descriptor rows are not zero.")


def as_text(values: pd.Series) -> np.ndarray:
    return np.asarray(values.astype(str).tolist(), dtype=np.str_)


def archive_payload(
    features: dict[str, np.ndarray],
    frames: dict[str, pd.DataFrame],
    audit: dict[str, dict[str, np.ndarray]],
    vocabulary: np.ndarray,
    metadata: dict[str, Any],
) -> dict[str, np.ndarray]:
    payload: dict[str, np.ndarray] = {
        "vocabulary": vocabulary,
        "feature_names": np.asarray(
            [f"bovw_hamming_word_{word:02d}" for word in range(VOCABULARY_SIZE)], dtype=np.str_
        ),
        "metadata_json": np.asarray(json.dumps(metadata, sort_keys=True), dtype=np.str_),
    }
    for split in SPLITS:
        frame = frames[split]
        payload.update({
            f"features_{split}": features[split],
            f"labels_{split}": as_text(frame["class"]),
            f"sample_id_{split}": as_text(frame["crop_id"]),
            f"source_image_id_{split}": as_text(frame["source_image_id"]),
            f"group_id_{split}": as_text(frame["group_id"]),
            f"crop_path_{split}": as_text(frame["crop_path"]),
            f"manifest_row_index_{split}": frame.index.to_numpy(dtype=np.int64),
            f"split_{split}": np.asarray([split] * len(frame), dtype=np.str_),
            f"orb_keypoint_count_{split}": audit[split]["keypoint_count"],
            f"orb_descriptor_count_{split}": audit[split]["descriptor_count"],
            f"zero_descriptor_{split}": audit[split]["zero_descriptor"],
        })
    return payload


def verify_archive(path: Path) -> None:
    fields = (
        "labels", "sample_id", "source_image_id", "group_id", "crop_path", "manifest_row_index",
        "split", "orb_keypoint_count", "orb_descriptor_count", "zero_descriptor",
    )
    with np.load(path, allow_pickle=False) as archive:
        require(archive["vocabulary"].shape == (VOCABULARY_SIZE, DESCRIPTOR_BYTES), "Saved vocabulary changed.")
        require(json.loads(str(archive["metadata_json"]))["split_order"] == list(SPLITS), "Saved split order changed.")
        for split in SPLITS:
            rows = archive[f"features_{split}"]
            require(rows.shape == SPLIT_SHAPES[split], f"Saved {split} shape changed.")
            for field in fields:
                require(len(archive[f"{field}_{split}"]) == len(rows), f"Saved {field}_{split} is misaligned.")


# Generate TRAIN-only feature visualization
def save_visualization(samples: dict[str, VisualSample], path: Path, seed: int) -> None:
    """A compact TRAIN-only keypoint and BoVW histogram figure."""

    figure, axes = plt.subplots(len(CLASSES), 2, figsize=(12, 9))
    for row, label in enumerate(CLASSES):
        sample = samples[label]
        overlay = cv2.drawKeypoints(sample.image, sample.keypoints, None, color=(0, 255, 0), flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        axes[row, 0].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
        axes[row, 0].set_title(f"{label}: ORB keypoints")
        axes[row, 1].bar(range(VOCABULARY_SIZE), sample.histogram, color="#4C78A8")
        axes[row, 1].set(title="32-bin BoVW histogram", xlabel="Visual word", ylim=(0, max(0.1, float(sample.histogram.max()) * 1.1)))
        axes[row, 0].axis("off")
    figure.suptitle(f"ORB + binary BoVW quality check — TRAIN-only samples (seed {seed})")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


# Run the ORB feature workflow
def main() -> None:
    args = parse_args()
    require(args.max_train_descriptors >= VOCABULARY_SIZE, "Descriptor reservoir is too small.")
    manifest_path = project_path(args.manifest)
    output_dir = project_path(args.output_dir)
    npz_path = output_dir / "orb_features.npz"
    figure_path = output_dir / "orb_visualization.png"
    require(not npz_path.exists() and not figure_path.exists(), "Refusing to overwrite feature outputs.")

    cv2.setNumThreads(1)
    cv2.setRNGSeed(args.seed)
    manifest = load_manifest(manifest_path)
    frames = {split: manifest.loc[manifest["split"] == split].copy() for split in SPLITS}
    orb = make_orb()
    print("Scanning TRAIN descriptors and fitting the binary vocabulary...")
    sampled, total_train_descriptors, nonzero = scan_train(frames["train"], orb, args.max_train_descriptors, args.seed)
    vocabulary, fit_info = fit_vocabulary(sampled, args.seed)
    selected_ids = select_visual_ids(frames["train"], nonzero, args.seed)
    print("Applying the frozen TRAIN vocabulary to all splits...")
    features, audit, visuals = extract_features(frames, vocabulary, orb, selected_ids)
    validate_features(features, audit)
    require(int(audit["train"]["descriptor_count"].sum()) == total_train_descriptors, "TRAIN descriptor count changed.")
    metadata = {
        "input_manifest": relative(manifest_path),
        "input_manifest_sha256": sha256(manifest_path),
        "sample_id_column": "crop_id",
        "source_image_group_column": "group_id",
        "split_order": list(SPLITS),
        "orb": {**ORB_SETTINGS, "scoreType": "HARRIS_SCORE", "descriptor_bytes": DESCRIPTOR_BYTES, "input": "grayscale uint8; no resizing"},
        "vocabulary": {
            "size": VOCABULARY_SIZE,
            "training_split_only": "train",
            "total_train_descriptors_seen": total_train_descriptors,
            "sampled_train_descriptors": len(sampled),
            "sampling": "uniform reservoir sample over TRAIN descriptors",
            "assignment_distance": "OpenCV BFMatcher NORM_HAMMING",
            "update": "per-bit majority binary prototype",
            **fit_info,
        },
        "histogram": {"bins": VOCABULARY_SIZE, "normalization": "L1 when nonempty; zeros when no descriptors"},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_path, **archive_payload(features, frames, audit, vocabulary, metadata))
    verify_archive(npz_path)
    save_visualization(visuals, figure_path, args.seed)
    print(f"Saved {relative(npz_path)} and {relative(figure_path)}")


if __name__ == "__main__":
    main()
