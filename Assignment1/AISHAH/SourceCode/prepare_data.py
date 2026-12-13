#!/usr/bin/env python3

from __future__ import annotations

import argparse
import math
import random
import re
import struct
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image


# Keep crop paths compatible with the reproduction scripts and source paths
# compatible with the original manifests. Outputs require an explicit new or
# empty directory inside this reproduction project.
REPRODUCTION_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = REPRODUCTION_ROOT.parent
DEFAULT_IMAGES_DIR = WORKSPACE_ROOT / "HANOI dataset" / "Original JPG Images"
DEFAULT_XML_DIR = WORKSPACE_ROOT / "HANOI dataset" / "Image Annots"

SEED = 42
MARGIN = 0.40
JPEG_QUALITY = 95
SPLITS = ("train", "validation", "test")
SPLIT_RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}
CLASSES = ("PAI 3", "PAI 4", "PAI 5")
CLASS_SLUGS = {"PAI 3": "pai_3", "PAI 4": "pai_4", "PAI 5": "pai_5"}
EXPECTED_CLASS_COUNTS = {"PAI 3": 4277, "PAI 4": 1755, "PAI 5": 709}
EXPECTED_TOTAL = sum(EXPECTED_CLASS_COUNTS.values())
EXPECTED_SPLIT_LESIONS = {"train": 4719, "validation": 1010, "test": 1012}
EXPECTED_SPLIT_IMAGES = {"train": 2747, "validation": 589, "test": 588}
DOCUMENTED_MISSING_SOURCE_IDS = {"16091", "16131"}
ORIGINAL_STEM = re.compile(r"^\d{4}1$")

# The original JPEG-header reader accepts these valid Start Of Frame markers.
JPEG_SOF_MARKERS = {
    0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
    0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF,
}
JPEG_STANDALONE_MARKERS = {0x01, 0xD8, 0xD9, *range(0xD0, 0xD8)}

LESION_COLUMNS = [
    "image_path", "image_stem", "xml_path", "object_index", "raw_label",
    "canonical_label", "is_target_pai", "xmin_raw", "ymin_raw", "xmax_raw",
    "ymax_raw", "xmin", "ymin", "xmax", "ymax", "bbox_parse_valid",
    "bbox_geometry_valid", "bbox_in_xml_declared_bounds",
    "bbox_in_actual_jpg_bounds", "bbox_invalid_for_actual_jpg",
    "xml_actual_size_status", "annotation_issues", "has_annotation_warning",
    "is_verified_pai_lesion", "duplicate_group_id", "duplicate_type",
    "duplicate_scope", "duplicate_count",
]

SPLIT_IMAGE_COLUMNS = [
    "group_id", "source_image_id", "source_image_filename", "source_image_path",
    "source_xml_filename", "source_xml_path", "is_official_original_name",
    "verified_lesion_count", "pai_3_lesions", "has_pai_3", "pai_4_lesions",
    "has_pai_4", "pai_5_lesions", "has_pai_5", "verified_class_count",
    "has_multiple_verified_lesions", "has_multiple_verified_classes", "split",
]

SPLIT_LESION_COLUMNS = [
    *LESION_COLUMNS, "audit_row", "source_image_id", "source_image_filename",
    "source_image_path", "source_xml_filename", "source_xml_path", "source_xml_id",
    "selection_reason", "group_id", "class", "split",
]

CROP_COLUMNS = [
    "crop_id", "crop_path", "split", "class", "source_image_id",
    "source_image_filename", "source_image_path", "source_xml_filename",
    "source_xml_path", "group_id", "audit_row", "object_index", "raw_label",
    "original_bbox_xmin", "original_bbox_ymin", "original_bbox_xmax",
    "original_bbox_ymax", "context_bbox_xmin", "context_bbox_ymin",
    "context_bbox_xmax", "context_bbox_ymax", "source_width", "source_height",
    "crop_width", "crop_height", "crop_area", "bbox_area",
    "crop_area_to_bbox_area", "margin_fraction_each_side",
    "margin_percent_each_side", "crop_mode", "is_resized",
    "context_margin_clipped", "warning_reason",
]


# Command-line and path helpers
def require(condition: bool, message: str) -> None:
    """Stop rather than silently changing the frozen dataset definition."""

    if not condition:
        raise RuntimeError(message)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the frozen HANOI PAI split and 40%-margin crop set."
    )
    parser.add_argument("--images-dir", type=Path, default=DEFAULT_IMAGES_DIR)
    parser.add_argument("--annotations-dir", type=Path, default=DEFAULT_XML_DIR)
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help=(
            "Required: a new or empty directory inside CPCS432_Reproduction; "
            "existing artifacts are never overwritten."
        ),
    )
    parser.add_argument("--seed", type=int, default=SEED, help="Fixed split seed (42).")
    return parser.parse_args()


def sorted_files(root: Path, suffix: str) -> list[Path]:
    """Return recursively found files in the original deterministic order."""

    return sorted(
        (path for path in root.rglob("*") if path.is_file() and path.suffix.casefold() == suffix),
        key=lambda path: path.as_posix().casefold(),
    )


def relative_to(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def project_relative(path: Path) -> str:
    for root in (REPRODUCTION_ROOT, WORKSPACE_ROOT):
        try:
            return path.relative_to(root).as_posix()
        except ValueError:
            pass
    return path.as_posix()


def clean_text(value: str | None) -> str | None:
    if value is None:
        return None
    value = value.strip()
    return value or None


def positive_int(value: str | None) -> int | None:
    value = clean_text(value)
    if value is None:
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    if not math.isfinite(number) or not number.is_integer() or number <= 0:
        return None
    return int(number)


def coordinate(value: str | None) -> float | None:
    value = clean_text(value)
    if value is None:
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def canonical_pai_label(raw_label: str | None) -> str | None:
    if raw_label is None:
        return None
    match = re.fullmatch(r"(?:pai[\s_-]*)?(\d+)", raw_label.strip().casefold())
    return f"PAI {int(match.group(1))}" if match else None


def coordinate_key(value: float | None) -> str:
    return "" if value is None else format(value, ".12g")


def original_name(filename: str) -> bool:
    path = Path(filename)
    return path.suffix.casefold() == ".jpg" and bool(ORIGINAL_STEM.fullmatch(path.stem))


# Dataset inspection and validation
def read_jpeg_dimensions(path: Path) -> tuple[int | None, int | None, str | None]:
    """Read dimensions from the JPEG header, matching the original inspection."""

    try:
        with path.open("rb") as handle:
            if handle.read(2) != b"\xff\xd8":
                return None, None, "missing JPEG SOI marker"
            while True:
                byte = handle.read(1)
                while byte and byte != b"\xff":
                    byte = handle.read(1)
                if not byte:
                    return None, None, "JPEG marker stream ended before SOF marker"
                marker_byte = handle.read(1)
                while marker_byte == b"\xff":
                    marker_byte = handle.read(1)
                if not marker_byte:
                    return None, None, "truncated JPEG marker"
                marker = marker_byte[0]
                if marker == 0x00 or marker in JPEG_STANDALONE_MARKERS:
                    continue
                length = handle.read(2)
                if len(length) != 2:
                    return None, None, "truncated JPEG segment length"
                length_value = struct.unpack(">H", length)[0]
                if length_value < 2:
                    return None, None, "invalid JPEG segment length"
                segment = handle.read(length_value - 2)
                if len(segment) != length_value - 2:
                    return None, None, "truncated JPEG segment"
                if marker in JPEG_SOF_MARKERS:
                    if len(segment) < 5:
                        return None, None, "truncated JPEG SOF segment"
                    height, width = struct.unpack(">HH", segment[1:5])
                    if width <= 0 or height <= 0:
                        return None, None, "non-positive JPEG dimensions"
                    return width, height, None
                if marker == 0xDA:
                    return None, None, "JPEG SOF marker not found before scan data"
    except OSError as error:
        return None, None, f"{type(error).__name__}: {error}"


def bounds_status(
    xmin: float | None,
    ymin: float | None,
    xmax: float | None,
    ymax: float | None,
    width: int | None,
    height: int | None,
) -> str:
    if None in (xmin, ymin, xmax, ymax) or xmax <= xmin or ymax <= ymin:
        return "invalid_bbox"
    if width is None or height is None:
        return "not_checked"
    if xmin >= 0 and ymin >= 0 and xmax <= width and ymax <= height:
        return "in_bounds"
    return "out_of_bounds"


def parse_xml(
    xml_path: Path, xml_relative: str, image: dict[str, Any]
) -> list[dict[str, Any]]:
    """Create the original lesion audit rows for one exact-stem JPG/XML pair."""

    try:
        root = ET.parse(xml_path).getroot()
    except (ET.ParseError, OSError, UnicodeDecodeError):
        return []

    document_valid = root.tag.rsplit("}", 1)[-1] == "annotation"
    size = root.find("size")
    xml_width = positive_int(size.findtext("width") if size is not None else None)
    xml_height = positive_int(size.findtext("height") if size is not None else None)
    if xml_width is None or xml_height is None:
        document_valid = False

    actual_width = image["width"]
    actual_height = image["height"]
    if image["jpeg_status"] != "valid":
        size_status = "actual_jpg_unreadable"
    elif xml_width is None or xml_height is None:
        size_status = "invalid_xml_size"
    elif (xml_width, xml_height) == (actual_width, actual_height):
        size_status = "matches_actual_jpg"
    else:
        size_status = "differs_from_actual_jpg"

    objects = root.findall(".//object")
    if not objects:
        document_valid = False

    records: list[dict[str, Any]] = []
    for object_index, object_node in enumerate(objects, start=1):
        raw_label = clean_text(object_node.findtext("name"))
        canonical = canonical_pai_label(raw_label)
        box = object_node.find("bndbox")
        raw = {
            name: clean_text(box.findtext(name)) if box is not None else None
            for name in ("xmin", "ymin", "xmax", "ymax")
        }
        values = {name: coordinate(value) for name, value in raw.items()}

        issues: list[str] = []
        if raw_label is None:
            issues.append("missing_object_name")
        if box is None:
            issues.append("missing_bndbox")
        missing = [name for name, value in values.items() if value is None]
        if missing:
            issues.append("missing_or_invalid_coordinates:" + ",".join(missing))

        parse_valid = not missing
        geometry_valid = (
            parse_valid
            and values["xmax"] > values["xmin"]
            and values["ymax"] > values["ymin"]
        )
        if parse_valid and not geometry_valid:
            issues.append("non_positive_bbox_geometry")

        xml_bounds = bounds_status(
            values["xmin"], values["ymin"], values["xmax"], values["ymax"],
            xml_width, xml_height,
        )
        actual_bounds = bounds_status(
            values["xmin"], values["ymin"], values["xmax"], values["ymax"],
            actual_width if image["jpeg_status"] == "valid" else None,
            actual_height if image["jpeg_status"] == "valid" else None,
        )
        if xml_bounds == "out_of_bounds":
            issues.append("bbox_outside_xml_declared_dimensions")
        if actual_bounds == "out_of_bounds":
            issues.append("bbox_outside_actual_jpg_dimensions")
        if actual_bounds == "not_checked":
            issues.append("actual_jpg_dimensions_unavailable")

        verified = (
            canonical in CLASSES
            and document_valid
            and geometry_valid
            and actual_bounds == "in_bounds"
        )
        records.append(
            {
                "image_path": image["relative_path"],
                "image_stem": image["stem"],
                "xml_path": xml_relative,
                "object_index": object_index,
                "raw_label": raw_label or "",
                "canonical_label": canonical or "",
                "is_target_pai": canonical in CLASSES,
                "xmin_raw": raw["xmin"] or "",
                "ymin_raw": raw["ymin"] or "",
                "xmax_raw": raw["xmax"] or "",
                "ymax_raw": raw["ymax"] or "",
                "xmin": values["xmin"],
                "ymin": values["ymin"],
                "xmax": values["xmax"],
                "ymax": values["ymax"],
                "bbox_parse_valid": parse_valid,
                "bbox_geometry_valid": geometry_valid,
                "bbox_in_xml_declared_bounds": xml_bounds,
                "bbox_in_actual_jpg_bounds": actual_bounds,
                "bbox_invalid_for_actual_jpg": actual_bounds != "in_bounds",
                "xml_actual_size_status": size_status,
                "annotation_issues": " | ".join(issues),
                "has_annotation_warning": bool(issues),
                "is_verified_pai_lesion": verified,
                "duplicate_group_id": "",
                "duplicate_type": "",
                "duplicate_scope": "",
                "duplicate_count": 0,
            }
        )
    return records


def mark_exact_duplicates(lesions: list[dict[str, Any]]) -> None:
    """Keep every duplicate, but preserve the original duplicate annotations."""

    groups: dict[tuple[str, str, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for lesion in lesions:
        if not lesion["raw_label"] or not lesion["bbox_parse_valid"]:
            continue
        label = lesion["canonical_label"] or lesion["raw_label"].casefold()
        key = (
            lesion["image_stem"], label,
            coordinate_key(lesion["xmin"]), coordinate_key(lesion["ymin"]),
            coordinate_key(lesion["xmax"]), coordinate_key(lesion["ymax"]),
        )
        groups[key].append(lesion)

    number = 0
    for entries in groups.values():
        if len(entries) < 2:
            continue
        number += 1
        duplicate_id = f"exact_duplicate_original_annotation_{number:04d}"
        first = entries[0]
        scope = f"image_stem={first['image_stem']}; xml_path={first['xml_path']}"
        for entry in entries:
            entry["duplicate_group_id"] = duplicate_id
            entry["duplicate_type"] = "exact_same_label_and_bbox_within_matched_original_xml"
            entry["duplicate_scope"] = scope
            entry["duplicate_count"] = len(entries)


def inspect_originals(images_dir: Path, xml_dir: Path) -> pd.DataFrame:
    """Inspect original files and return the in-memory audit used by splitting."""

    image_paths = sorted_files(images_dir, ".jpg")
    xml_paths = sorted_files(xml_dir, ".xml")
    original_images: list[dict[str, Any]] = []
    for path in image_paths:
        if not ORIGINAL_STEM.fullmatch(path.stem):
            continue
        width, height, error = read_jpeg_dimensions(path)
        original_images.append(
            {
                "path": path,
                "relative_path": relative_to(path, images_dir),
                "stem": path.stem,
                "width": width,
                "height": height,
                "jpeg_status": "valid" if error is None else "invalid",
            }
        )

    xml_by_stem: dict[str, list[Path]] = defaultdict(list)
    for path in xml_paths:
        xml_by_stem[path.stem].append(path)

    original_stems = {image["stem"] for image in original_images}
    missing_stems = {
        path.stem for path in xml_paths
        if ORIGINAL_STEM.fullmatch(path.stem) and path.stem not in original_stems
    }
    require(
        missing_stems == DOCUMENTED_MISSING_SOURCE_IDS,
        "The documented missing original XML stems changed: "
        f"expected {sorted(DOCUMENTED_MISSING_SOURCE_IDS)}, got {sorted(missing_stems)}.",
    )

    # This mirrors the original exact-stem matching behavior, including its
    # deterministic insertion order for audit rows.
    matched: dict[str, dict[str, Any]] = {}
    xml_lookup = {relative_to(path, xml_dir): path for path in xml_paths}
    for image in original_images:
        candidates = xml_by_stem.get(image["stem"], [])
        if len(candidates) == 1:
            xml_relative = relative_to(candidates[0], xml_dir)
            matched[xml_relative] = image

    lesions: list[dict[str, Any]] = []
    for xml_relative, image in matched.items():
        lesions.extend(parse_xml(xml_lookup[xml_relative], xml_relative, image))
    mark_exact_duplicates(lesions)
    print(
        f"Inspected {len(original_images)} original JPGs and {len(matched)} exact JPG/XML pairs.",
        flush=True,
    )
    return pd.DataFrame(lesions, columns=LESION_COLUMNS)


def is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


# Select verified PAI lesions
def select_verified_lesions(
    audit: pd.DataFrame, images_dir: Path, xml_dir: Path
) -> pd.DataFrame:
    """Apply the unchanged selection rules to the in-memory inspection audit."""

    audit = audit.copy()
    audit["audit_row"] = range(1, len(audit) + 1)
    # The original preparation stage reads this CSV with pandas inference, so
    # image_stem becomes numeric in its final split manifest. Preserve that
    # historical representation while retaining zero-padded source_image_id.
    audit["image_stem"] = pd.to_numeric(audit["image_stem"], errors="raise").astype(int)

    helpers: list[dict[str, Any]] = []
    reasons_per_row: list[str] = []
    source_checks: dict[tuple[str, str], tuple[list[str], dict[str, str]]] = {}
    for _, row in audit.iterrows():
        image_relative = str(row["image_path"])
        xml_relative = str(row["xml_path"])
        key = (image_relative, xml_relative)
        if key not in source_checks:
            image_rel = Path(image_relative)
            xml_rel = Path(xml_relative)
            image_path = images_dir / image_rel
            xml_path = xml_dir / xml_rel
            image_id = image_rel.stem
            source_reasons: list[str] = []
            if image_rel.is_absolute() or ".." in image_rel.parts:
                source_reasons.append("unsafe_image_path_in_audit")
            if xml_rel.is_absolute() or ".." in xml_rel.parts:
                source_reasons.append("unsafe_xml_path_in_audit")
            if image_rel.suffix.casefold() != ".jpg":
                source_reasons.append("image_path_is_not_jpg")
            if xml_rel.suffix.casefold() != ".xml":
                source_reasons.append("xml_path_is_not_xml")
            if not original_name(image_rel.name):
                source_reasons.append("not_official_original_five_digit_jpg_name")
            if image_id in DOCUMENTED_MISSING_SOURCE_IDS:
                source_reasons.append("documented_missing_source_image_id")
            if image_id != xml_rel.stem:
                source_reasons.append("jpg_xml_stems_do_not_match_exactly")
            if not is_within(image_path, images_dir):
                source_reasons.append("image_path_escapes_images_dir")
            if not is_within(xml_path, xml_dir):
                source_reasons.append("xml_path_escapes_xml_dir")
            if not image_path.is_file():
                source_reasons.append("source_jpg_missing")
            if not xml_path.is_file():
                source_reasons.append("source_xml_missing")
            source_checks[key] = (
                source_reasons,
                {
                    "source_image_id": image_id,
                    "source_image_filename": image_rel.name,
                    "source_image_path": project_relative(image_path),
                    "source_xml_filename": xml_rel.name,
                    "source_xml_path": project_relative(xml_path),
                    "source_xml_id": xml_rel.stem,
                },
            )

        source_reasons, helper = source_checks[key]
        reasons = list(source_reasons)
        if not bool(row["is_verified_pai_lesion"]):
            reasons.append("not_verified_pai_lesion_in_audit")
        if str(row["canonical_label"]) not in CLASSES:
            reasons.append("not_target_pai_3_4_or_5")
        if not bool(row["bbox_parse_valid"]):
            reasons.append("bbox_not_parse_valid")
        if not bool(row["bbox_geometry_valid"]):
            reasons.append("bbox_not_geometry_valid")
        if str(row["bbox_in_actual_jpg_bounds"]) != "in_bounds":
            reasons.append("bbox_not_in_actual_jpg_bounds")
        if bool(row["bbox_invalid_for_actual_jpg"]):
            reasons.append("bbox_marked_invalid_for_actual_jpg")
        if str(row["xml_actual_size_status"]) != "matches_actual_jpg":
            reasons.append("xml_size_not_verified_against_actual_jpg")

        values = []
        for column in ("xmin", "ymin", "xmax", "ymax"):
            try:
                values.append(float(row[column]))
            except (TypeError, ValueError):
                values.append(math.nan)
        if not all(math.isfinite(value) for value in values):
            reasons.append("non_numeric_bbox_coordinate")
        elif not all(value.is_integer() for value in values):
            reasons.append("non_integer_bbox_coordinate")
        else:
            xmin, ymin, xmax, ymax = (int(value) for value in values)
            if xmin < 0 or ymin < 0 or xmax <= xmin or ymax <= ymin:
                reasons.append("bbox_not_positive_half_open_geometry")

        helpers.append(dict(helper))
        reasons_per_row.append(";".join(reasons))

    audit = pd.concat([audit.reset_index(drop=True), pd.DataFrame(helpers)], axis=1)
    audit["selection_reason"] = reasons_per_row
    selected = audit.loc[audit["selection_reason"] == ""].copy()
    require(
        len(selected) == len(audit),
        "The original audit contains excluded rows; stopping before any output is written.",
    )
    for column in ("xmin", "ymin", "xmax", "ymax", "object_index"):
        selected[column] = pd.to_numeric(selected[column], errors="raise").astype(int)
    selected["group_id"] = "original_jpg:" + selected["source_image_id"]
    selected["class"] = selected["canonical_label"]

    counts = selected["class"].value_counts().reindex(CLASSES, fill_value=0).to_dict()
    require(len(selected) == EXPECTED_TOTAL, f"Expected {EXPECTED_TOTAL} lesions, got {len(selected)}.")
    require(counts == EXPECTED_CLASS_COUNTS, f"Unexpected class totals: {counts}.")
    return selected.sort_values(
        ["source_image_id", "object_index", "audit_row"], kind="stable"
    ).reset_index(drop=True)


def class_column(label: str) -> str:
    return f"{CLASS_SLUGS[label]}_lesions"


def presence_column(label: str) -> str:
    return f"has_{CLASS_SLUGS[label]}"


# Build image-level split records
def build_image_manifest(lesions: pd.DataFrame) -> pd.DataFrame:
    """Collapse the verified lesion rows to one record per source image."""

    records: list[dict[str, Any]] = []
    for image_id, group in lesions.groupby("source_image_id", sort=True):
        require(
            all(group[column].nunique() == 1 for column in (
                "group_id", "source_image_filename", "source_image_path",
                "source_xml_filename", "source_xml_path",
            )),
            f"Conflicting metadata for source image {image_id}.",
        )
        counts = group["class"].value_counts()
        record: dict[str, Any] = {
            "group_id": group["group_id"].iat[0],
            "source_image_id": image_id,
            "source_image_filename": group["source_image_filename"].iat[0],
            "source_image_path": group["source_image_path"].iat[0],
            "source_xml_filename": group["source_xml_filename"].iat[0],
            "source_xml_path": group["source_xml_path"].iat[0],
            "is_official_original_name": original_name(group["source_image_filename"].iat[0]),
            "verified_lesion_count": int(len(group)),
        }
        for label in CLASSES:
            count = int(counts.get(label, 0))
            record[class_column(label)] = count
            record[presence_column(label)] = count > 0
        record["verified_class_count"] = sum(int(record[presence_column(label)]) for label in CLASSES)
        record["has_multiple_verified_lesions"] = record["verified_lesion_count"] > 1
        record["has_multiple_verified_classes"] = record["verified_class_count"] > 1
        records.append(record)
    manifest = pd.DataFrame(records, columns=SPLIT_IMAGE_COLUMNS[:-1])
    manifest = manifest.sort_values("source_image_id", kind="stable").reset_index(drop=True)
    require(manifest["source_image_id"].is_unique, "Duplicate source image in image manifest.")
    require(manifest["is_official_original_name"].all(), "A non-original source image was selected.")
    require(int(manifest["verified_lesion_count"].sum()) == EXPECTED_TOTAL, "Lost lesions in image manifest.")
    return manifest


# Train/validation/test splitting
def split_capacities(total: int) -> dict[str, int]:
    raw = {split: total * SPLIT_RATIOS[split] for split in SPLITS}
    result = {split: math.floor(raw[split]) for split in SPLITS}
    for split in sorted(SPLITS, key=lambda name: (-(raw[name] - result[name]), SPLITS.index(name)))[: total - sum(result.values())]:
        result[split] += 1
    return result


def split_objective(
    lesion_counts: dict[str, list[int]],
    presence_counts: dict[str, list[int]],
    target_lesions: dict[str, list[float]],
    target_presence: dict[str, list[float]],
    total_lesions: list[int],
    total_presence: list[int],
) -> float:
    lesion_loss = 0.0
    presence_loss = 0.0
    for split in SPLITS:
        for index in range(len(CLASSES)):
            lesion_loss += ((lesion_counts[split][index] - target_lesions[split][index]) / max(float(total_lesions[index]), 1.0)) ** 2
            presence_loss += ((presence_counts[split][index] - target_presence[split][index]) / max(float(total_presence[index]), 1.0)) ** 2
    return 4.0 * lesion_loss + presence_loss


def group_aware_split(images: pd.DataFrame, seed: int) -> dict[str, str]:
    """Use the original greedy multilabel assignment and seeded swap refinement."""

    records: list[dict[str, Any]] = []
    for _, row in images.iterrows():
        counts = tuple(int(row[class_column(label)]) for label in CLASSES)
        presence = tuple(int(row[presence_column(label)]) for label in CLASSES)
        records.append(
            {
                "group_id": str(row["group_id"]),
                "source_image_id": str(row["source_image_id"]),
                "counts": counts,
                "presence": presence,
                "total_lesions": int(row["verified_lesion_count"]),
            }
        )
    require(records, "Cannot split an empty image manifest.")
    capacities = split_capacities(len(records))
    totals = [sum(record["counts"][index] for record in records) for index in range(len(CLASSES))]
    presence_totals = [sum(record["presence"][index] for record in records) for index in range(len(CLASSES))]
    target_lesions = {split: [total * SPLIT_RATIOS[split] for total in totals] for split in SPLITS}
    target_presence = {split: [total * SPLIT_RATIOS[split] for total in presence_totals] for split in SPLITS}

    rng = random.Random(seed)
    for record in records:
        record["tie_break"] = rng.random()
        record["rarity_priority"] = sum(
            record["presence"][index] / max(presence_totals[index], 1)
            for index in range(len(CLASSES))
        )
    records.sort(
        key=lambda record: (
            -record["rarity_priority"], -sum(record["presence"]),
            -record["total_lesions"], record["tie_break"], record["source_image_id"],
        )
    )

    lesion_counts = {split: [0, 0, 0] for split in SPLITS}
    presence_counts = {split: [0, 0, 0] for split in SPLITS}
    image_counts = {split: 0 for split in SPLITS}
    assigned = {split: [] for split in SPLITS}
    assignments: dict[str, str] = {}

    for record in records:
        candidates = [split for split in SPLITS if image_counts[split] < capacities[split]]
        best_score: float | None = None
        best_splits: list[str] = []
        for split in candidates:
            lesion_counts[split] = [lesion_counts[split][i] + record["counts"][i] for i in range(len(CLASSES))]
            presence_counts[split] = [presence_counts[split][i] + record["presence"][i] for i in range(len(CLASSES))]
            score = split_objective(lesion_counts, presence_counts, target_lesions, target_presence, totals, presence_totals)
            lesion_counts[split] = [lesion_counts[split][i] - record["counts"][i] for i in range(len(CLASSES))]
            presence_counts[split] = [presence_counts[split][i] - record["presence"][i] for i in range(len(CLASSES))]
            if best_score is None or score < best_score - 1e-15:
                best_score, best_splits = score, [split]
            elif abs(score - best_score) <= 1e-15:
                best_splits.append(split)
        chosen = rng.choice(best_splits)
        assignments[record["group_id"]] = chosen
        assigned[chosen].append(record)
        image_counts[chosen] += 1
        lesion_counts[chosen] = [lesion_counts[chosen][i] + record["counts"][i] for i in range(len(CLASSES))]
        presence_counts[chosen] = [presence_counts[chosen][i] + record["presence"][i] for i in range(len(CLASSES))]

    current = split_objective(lesion_counts, presence_counts, target_lesions, target_presence, totals, presence_totals)
    for _ in range(max(20_000, len(records) * 12)):
        first, second = rng.sample(SPLITS, 2)
        first_record = rng.choice(assigned[first])
        second_record = rng.choice(assigned[second])
        trial_lesions = {split: values.copy() for split, values in lesion_counts.items()}
        trial_presence = {split: values.copy() for split, values in presence_counts.items()}
        for index in range(len(CLASSES)):
            trial_lesions[first][index] += second_record["counts"][index] - first_record["counts"][index]
            trial_lesions[second][index] += first_record["counts"][index] - second_record["counts"][index]
            trial_presence[first][index] += second_record["presence"][index] - first_record["presence"][index]
            trial_presence[second][index] += first_record["presence"][index] - second_record["presence"][index]
        score = split_objective(trial_lesions, trial_presence, target_lesions, target_presence, totals, presence_totals)
        if score < current - 1e-15:
            first_index = assigned[first].index(first_record)
            second_index = assigned[second].index(second_record)
            assigned[first][first_index] = second_record
            assigned[second][second_index] = first_record
            assignments[first_record["group_id"]] = second
            assignments[second_record["group_id"]] = first
            lesion_counts, presence_counts, current = trial_lesions, trial_presence, score

    require(len(assignments) == len(records), "A source image did not receive a split.")
    require(all(len(assigned[split]) == capacities[split] for split in SPLITS), "Split capacities changed.")
    return assignments


def check_split(images: pd.DataFrame, lesions: pd.DataFrame) -> None:
    """Keep the essential leakage and frozen-count assertions."""

    require((lesions.groupby("source_image_id")["split"].nunique() == 1).all(), "An image appears in multiple splits.")
    lesion_counts = lesions["split"].value_counts().reindex(SPLITS, fill_value=0).to_dict()
    image_counts = images["split"].value_counts().reindex(SPLITS, fill_value=0).to_dict()
    require(lesion_counts == EXPECTED_SPLIT_LESIONS, f"Unexpected split lesion counts: {lesion_counts}.")
    require(image_counts == EXPECTED_SPLIT_IMAGES, f"Unexpected split image counts: {image_counts}.")
    require(lesions["group_id"].nunique() == len(images), "Group count does not match image manifest.")


# Generate 40% lesion crops
def expanded_bounds(
    bbox: tuple[int, int, int, int], width: int, height: int
) -> tuple[int, int, int, int, bool]:
    """Apply the frozen 40%-per-side context rule and clip to the source image."""

    xmin, ymin, xmax, ymax = bbox
    box_width, box_height = xmax - xmin, ymax - ymin
    left = math.floor(xmin - MARGIN * box_width)
    top = math.floor(ymin - MARGIN * box_height)
    right = math.ceil(xmax + MARGIN * box_width)
    bottom = math.ceil(ymax + MARGIN * box_height)
    clipped = left < 0 or top < 0 or right > width or bottom > height
    return max(0, left), max(0, top), min(width, right), min(height, bottom), clipped


def crop_warnings(width: int, height: int, clipped: bool) -> list[str]:
    reasons: list[str] = []
    if width < 32 or height < 32:
        reasons.append("tiny_dimension_below_32px")
    if width * height < 1024:
        reasons.append("tiny_area_below_1024px2")
    if max(width, height) / min(width, height) > 4.0:
        reasons.append("unusual_aspect_ratio_above_4_to_1")
    if clipped:
        reasons.append("context_margin_clipped_at_image_boundary")
    return reasons


def generate_crops(lesions: pd.DataFrame, images_dir: Path, output_dir: Path) -> pd.DataFrame:
    """Write the unchanged grayscale JPEG filenames and crop manifest records."""

    crop_root = output_dir / "crops_margin40"
    records: list[dict[str, Any]] = []
    used_paths: set[str] = set()
    groups = list(lesions.groupby("source_image_id", sort=True))
    for image_id, group in groups:
        require(
            group["split"].nunique() == 1 and group["source_image_filename"].nunique() == 1,
            f"Conflicting metadata for source image {image_id}.",
        )
        filename = str(group["source_image_filename"].iat[0])
        require(original_name(filename) and Path(filename).stem == image_id, f"Invalid source name: {filename}.")
        source_path = images_dir / filename
        require(source_path.is_file(), f"Missing source JPG: {source_path}.")
        with Image.open(source_path) as source:
            source.load()
            grayscale = source.convert("L")
        source_width, source_height = grayscale.size

        for _, lesion in group.sort_values(["object_index", "audit_row"], kind="stable").iterrows():
            xmin, ymin, xmax, ymax = (int(lesion[column]) for column in ("xmin", "ymin", "xmax", "ymax"))
            require(0 <= xmin < xmax <= source_width and 0 <= ymin < ymax <= source_height, f"Invalid bbox for {image_id}, audit row {lesion['audit_row']}.")
            context_xmin, context_ymin, context_xmax, context_ymax, clipped = expanded_bounds(
                (xmin, ymin, xmax, ymax), source_width, source_height
            )
            require(context_xmax > context_xmin and context_ymax > context_ymin, "Empty context crop.")
            label = str(lesion["class"])
            require(label in CLASS_SLUGS, f"Unexpected class: {label}.")
            slug = CLASS_SLUGS[label]
            crop_id = (
                f"{image_id}__ann-{int(lesion['audit_row']):05d}"
                f"__obj-{int(lesion['object_index']):03d}__{slug}__m40"
                f"__bbox-{xmin}-{ymin}-{xmax}-{ymax}"
            )
            crop_path = crop_root / str(lesion["split"]) / slug / f"{crop_id}.jpg"
            require(crop_path.as_posix() not in used_paths, f"Duplicate crop path: {crop_path}.")
            used_paths.add(crop_path.as_posix())
            crop_path.parent.mkdir(parents=True, exist_ok=True)
            crop = grayscale.crop((context_xmin, context_ymin, context_xmax, context_ymax))
            crop_width, crop_height = crop.size
            require(crop_width > 0 and crop_height > 0, f"Empty crop: {crop_id}.")
            crop.save(crop_path, format="JPEG", quality=JPEG_QUALITY)

            bbox_area = (xmax - xmin) * (ymax - ymin)
            crop_area = crop_width * crop_height
            records.append(
                {
                    "crop_id": crop_id,
                    "crop_path": project_relative(crop_path),
                    "split": str(lesion["split"]),
                    "class": label,
                    "source_image_id": str(image_id),
                    "source_image_filename": filename,
                    "source_image_path": str(lesion["source_image_path"]),
                    "source_xml_filename": str(lesion["source_xml_filename"]),
                    "source_xml_path": str(lesion["source_xml_path"]),
                    "group_id": str(lesion["group_id"]),
                    "audit_row": int(lesion["audit_row"]),
                    "object_index": int(lesion["object_index"]),
                    "raw_label": lesion["raw_label"],
                    "original_bbox_xmin": xmin,
                    "original_bbox_ymin": ymin,
                    "original_bbox_xmax": xmax,
                    "original_bbox_ymax": ymax,
                    "context_bbox_xmin": context_xmin,
                    "context_bbox_ymin": context_ymin,
                    "context_bbox_xmax": context_xmax,
                    "context_bbox_ymax": context_ymax,
                    "source_width": source_width,
                    "source_height": source_height,
                    "crop_width": crop_width,
                    "crop_height": crop_height,
                    "crop_area": crop_area,
                    "bbox_area": bbox_area,
                    "crop_area_to_bbox_area": crop_area / bbox_area,
                    "margin_fraction_each_side": MARGIN,
                    "margin_percent_each_side": int(MARGIN * 100),
                    "crop_mode": "L",
                    "is_resized": False,
                    "context_margin_clipped": clipped,
                    "warning_reason": ";".join(crop_warnings(crop_width, crop_height, clipped)),
                }
            )

    manifest = pd.DataFrame(records, columns=CROP_COLUMNS).sort_values(
        ["split", "class", "source_image_id", "object_index", "audit_row"], kind="stable"
    ).reset_index(drop=True)
    require(len(manifest) == EXPECTED_TOTAL, f"Expected {EXPECTED_TOTAL} crops, got {len(manifest)}.")
    require(manifest["crop_id"].is_unique and manifest["crop_path"].is_unique, "Crop identifiers are not unique.")
    return manifest


# Output safety and workflow orchestration
def write_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False)


def prepare_empty_output(path: Path) -> None:
    if path.exists():
        require(path.is_dir(), f"Output path is not a directory: {path}")
        require(not any(path.iterdir()), f"Refusing to overwrite existing output: {path}")
    path.mkdir(parents=True, exist_ok=True)


def main() -> int:
    args = parse_args()
    require(args.seed == SEED, f"This frozen split requires seed {SEED}.")
    images_dir = args.images_dir.resolve()
    xml_dir = args.annotations_dir.resolve()
    output_dir = args.output_dir.resolve()
    require(images_dir.is_dir(), f"Original JPG directory not found: {images_dir}")
    require(xml_dir.is_dir(), f"XML directory not found: {xml_dir}")
    require(
        is_within(output_dir, REPRODUCTION_ROOT),
        "Output directory must be inside CPCS432_Reproduction.",
    )

    audit = inspect_originals(images_dir, xml_dir)
    lesions = select_verified_lesions(audit, images_dir, xml_dir)
    images = build_image_manifest(lesions)
    assignments = group_aware_split(images, args.seed)
    images["split"] = images["group_id"].map(assignments)
    lesions["split"] = lesions["group_id"].map(assignments)
    require(images["split"].notna().all() and lesions["split"].notna().all(), "Incomplete split assignment.")
    check_split(images, lesions)

    split_images = images.sort_values(["split", "source_image_id"], kind="stable").reset_index(drop=True)
    split_lesions = lesions.sort_values(
        ["split", "class", "source_image_id", "object_index", "audit_row"], kind="stable"
    ).reset_index(drop=True)

    # All input validation and split decisions succeed before writing anything.
    prepare_empty_output(output_dir)
    write_csv(split_images.reindex(columns=SPLIT_IMAGE_COLUMNS), output_dir / "split_image_manifest.csv")
    write_csv(split_lesions.reindex(columns=SPLIT_LESION_COLUMNS), output_dir / "split_lesion_manifest.csv")
    crops = generate_crops(split_lesions, images_dir, output_dir)
    write_csv(crops, output_dir / "crop_manifest_margin40.csv")
    print(
        f"Prepared {len(crops)} grayscale 40%-margin crops in {output_dir} "
        f"({len(split_images)} source-image groups)."
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"\nPREPARATION FAILED: {error}", file=sys.stderr)
        raise
