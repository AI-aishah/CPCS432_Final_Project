#!/usr/bin/env python3
"""Extract 10-bin uniform-LBP features from the frozen margin-40 crops.

The script reads existing grayscale crops only.  It preserves manifest order in
TRAIN, VALIDATION, and TEST, and writes one compatible NPZ archive plus a
TRAIN-only quality-check figure.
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

os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "cpcs432_matplotlib_cache"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from skimage.feature import local_binary_pattern


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = PROJECT_ROOT / "outputs" / "preparation" / "crop_manifest_margin40.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "features" / "lbp"

P, R, METHOD = 8, 1, "uniform"
N_BINS = P + 2
SEED = 42
SPLITS = ("train", "validation", "test")
CLASSES = ("PAI 3", "PAI 4", "PAI 5")
SPLIT_SHAPES = {"train": (4719, 10), "validation": (1010, 10), "test": (1012, 10)}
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
    label: str
    pixels: np.ndarray
    pattern: np.ndarray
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
    parser = argparse.ArgumentParser(description="Extract uniform LBP features from frozen crops.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=SEED, help="TRAIN-only visualization seed.")
    return parser.parse_args()


# Load and validate the crop manifest
def load_manifest(path: Path) -> pd.DataFrame:
    """Check the fixed split, crop, and group contracts without reordering rows."""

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


# Read grayscale crop images
def crop_path(value: str) -> Path:
    path = Path(value)
    require(not path.is_absolute() and ".." not in path.parts, f"Unsafe crop path: {value}")
    require(path.parts[:3] == ("outputs", "preparation", "crops_margin40"), "Unexpected crop directory.")
    return PROJECT_ROOT / path


def read_crop(row: pd.Series) -> np.ndarray:
    path = crop_path(str(row["crop_path"]))
    require(path.is_file(), f"Crop is missing: {path}")
    try:
        with Image.open(path) as image:
            image.load()
            require(image.mode == "L", f"Crop is not grayscale: {path}")
            require(image.size == (int(row["crop_width"]), int(row["crop_height"])), "Crop size mismatch.")
            pixels = np.asarray(image)
    except OSError as error:
        raise RuntimeError(f"Could not read crop: {path}") from error
    require(pixels.dtype == np.uint8 and pixels.ndim == 2 and pixels.size > 0, "Invalid crop pixels.")
    return pixels


# Extract LBP features
def lbp_histogram(pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Uniform P=8, R=1 LBP and its exact 10-bin L1 histogram."""

    pattern = local_binary_pattern(pixels, P=P, R=R, method=METHOD)
    counts, _ = np.histogram(pattern.ravel(), bins=np.arange(N_BINS + 1))
    require(int(counts.sum()) == pixels.size, "LBP histogram lost pixels.")
    return pattern, counts.astype(np.float32) / float(pixels.size)


def select_visual_rows(train: pd.DataFrame, seed: int) -> dict[str, str]:
    rng = random.Random(seed)
    selected: dict[str, str] = {}
    for label in CLASSES:
        choices = train.loc[train["class"] == label, "crop_id"].astype(str).tolist()
        require(choices, f"No TRAIN crop for {label}.")
        selected[label] = choices[rng.randrange(len(choices))]
    return selected


def extract(
    frames: dict[str, pd.DataFrame], selected_ids: dict[str, str]
) -> tuple[dict[str, np.ndarray], dict[str, VisualSample]]:
    selected = {sample_id: label for label, sample_id in selected_ids.items()}
    features: dict[str, np.ndarray] = {}
    visuals: dict[str, VisualSample] = {}
    for split in SPLITS:
        frame = frames[split]
        vectors = np.empty(SPLIT_SHAPES[split], dtype=np.float32)
        for index, (_, row) in enumerate(frame.iterrows()):
            pixels = read_crop(row)
            pattern, histogram = lbp_histogram(pixels)
            vectors[index] = histogram
            label = selected.get(str(row["crop_id"]))
            if label is not None:
                require(split == "train" and str(row["class"]) == label, "Visualization must stay in TRAIN.")
                visuals[label] = VisualSample(label, pixels.copy(), pattern.copy(), histogram.copy())
        features[split] = vectors
        print(f"  {split}: {len(vectors)} crops")
    require(set(visuals) == set(CLASSES), "Missing TRAIN visualization sample.")
    return features, visuals


# Validate and package feature data
def validate_features(features: dict[str, np.ndarray]) -> None:
    for split, vectors in features.items():
        require(vectors.shape == SPLIT_SHAPES[split], f"Unexpected {split} feature shape.")
        require(np.isfinite(vectors).all() and (vectors >= 0).all(), f"Invalid {split} features.")
        require(
            np.allclose(vectors.sum(axis=1, dtype=np.float64), 1.0, atol=1e-6, rtol=0.0),
            f"{split} histograms are not L1-normalized.",
        )


def as_text(values: pd.Series) -> np.ndarray:
    return np.asarray(values.astype(str).tolist(), dtype=np.str_)


def archive_payload(
    features: dict[str, np.ndarray], frames: dict[str, pd.DataFrame], metadata: dict[str, Any]
) -> dict[str, np.ndarray]:
    payload: dict[str, np.ndarray] = {
        "feature_names": np.asarray([f"lbp_uniform_bin_{index}" for index in range(N_BINS)], dtype=np.str_),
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
        })
    return payload


def verify_archive(path: Path) -> None:
    with np.load(path, allow_pickle=False) as archive:
        require(json.loads(str(archive["metadata_json"]))["split_order"] == list(SPLITS), "Saved split order changed.")
        for split in SPLITS:
            rows = archive[f"features_{split}"]
            require(rows.shape == SPLIT_SHAPES[split], f"Saved {split} shape changed.")
            for field in ("labels", "sample_id", "source_image_id", "group_id", "crop_path", "manifest_row_index", "split"):
                require(len(archive[f"{field}_{split}"]) == len(rows), f"Saved {field}_{split} is misaligned.")


# Generate TRAIN-only feature visualization
def save_visualization(samples: dict[str, VisualSample], path: Path, seed: int) -> None:
    """A compact TRAIN-only view of crop, LBP codes, and histogram per class."""

    figure, axes = plt.subplots(len(CLASSES), 3, figsize=(12, 9))
    for row, label in enumerate(CLASSES):
        sample = samples[label]
        axes[row, 0].imshow(sample.pixels, cmap="gray")
        axes[row, 0].set_title(f"{label}: crop")
        axes[row, 1].imshow(sample.pattern, cmap="viridis", vmin=0, vmax=N_BINS - 1)
        axes[row, 1].set_title("Uniform LBP codes")
        axes[row, 2].bar(range(N_BINS), sample.histogram, color="#4C78A8")
        axes[row, 2].set(title="10-bin L1 histogram", xlabel="Bin", ylim=(0, 1))
        for axis in axes[row, :2]:
            axis.axis("off")
    figure.suptitle(f"LBP quality check — TRAIN-only samples (seed {seed})")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


# Run the LBP feature workflow
def main() -> None:
    args = parse_args()
    manifest_path = project_path(args.manifest)
    output_dir = project_path(args.output_dir)
    npz_path = output_dir / "lbp_features.npz"
    figure_path = output_dir / "lbp_visualization.png"
    require(not npz_path.exists() and not figure_path.exists(), "Refusing to overwrite feature outputs.")

    manifest = load_manifest(manifest_path)
    frames = {split: manifest.loc[manifest["split"] == split].copy() for split in SPLITS}
    selected_ids = select_visual_rows(frames["train"], args.seed)
    print("Extracting uniform LBP features...")
    features, visuals = extract(frames, selected_ids)
    validate_features(features)
    metadata = {
        "input_manifest": relative(manifest_path),
        "input_manifest_sha256": sha256(manifest_path),
        "sample_id_column": "crop_id",
        "source_image_group_column": "group_id",
        "split_order": list(SPLITS),
        "lbp": {
            "P": P,
            "R": R,
            "method": METHOD,
            "input": "grayscale uint8; no resizing",
            "histogram_bins": N_BINS,
            "normalization": "L1",
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_path, **archive_payload(features, frames, metadata))
    verify_archive(npz_path)
    save_visualization(visuals, figure_path, args.seed)
    print(f"Saved {relative(npz_path)} and {relative(figure_path)}")


if __name__ == "__main__":
    main()
