"""Per-image detection quality against optional external development annotations."""
import hashlib
import json
import os
from pathlib import Path


def image_fingerprint(image):
    rgb = image.convert("RGB")
    digest = hashlib.sha256()
    digest.update(f"RGB:{rgb.width}:{rgb.height}:".encode("ascii"))
    digest.update(rgb.tobytes())
    return digest.hexdigest()


def box_iou(first, second):
    intersection = (max(0, min(first[2], second[2]) - max(first[0], second[0]))
                    * max(0, min(first[3], second[3]) - max(first[1], second[1])))
    union = ((first[2] - first[0]) * (first[3] - first[1])
             + (second[2] - second[0]) * (second[3] - second[1]) - intersection)
    return intersection / union if union > 0 else 0.0


def detection_metrics(predictions, annotations):
    """Greedy descending-score, same-class, one-to-one matches at IoU >= 0.5."""
    remaining = set(range(len(annotations)))
    overlaps = []
    for prediction in sorted(predictions, key=lambda item: -item["confidence"]):
        candidates = [(box_iou(prediction["box_xyxy"], annotations[index]["box_xyxy"]), index)
                      for index in sorted(remaining)
                      if annotations[index]["class"] == prediction["class"]]
        if candidates:
            overlap, index = max(candidates, key=lambda item: item[0])
            if overlap >= 0.5:
                remaining.remove(index)
                overlaps.append(overlap)
    true_positive = len(overlaps)
    false_positive = len(predictions) - true_positive
    false_negative = len(remaining)
    precision = true_positive / len(predictions) if predictions else None
    recall = true_positive / len(annotations) if annotations else None
    denominator = 2 * true_positive + false_positive + false_negative
    return {"precision": precision, "recall": recall,
            "f1": 2 * true_positive / denominator if denominator else None,
            "mean_matched_iou": sum(overlaps) / len(overlaps) if overlaps else None,
            "matched": true_positive, "false_positives": false_positive,
            "missed": false_negative, "ground_truth_count": len(annotations),
            "matching_iou_threshold": 0.5}


def get_detection_quality(image, predictions, reference_root=None):
    """Find an exact image match in private HANOI demo references, or return None."""
    root = Path(reference_root or os.environ.get(
        "DENTAL_XRAY_REFERENCE_ROOT",
        str(Path(__file__).resolve().parents[1] / "samples" / "demo_sample_records")))
    fingerprint = image_fingerprint(image)
    for path in sorted((root / "HANOI" / "Detection").glob("*.json")):
        reference = json.loads(path.read_text())
        if reference.get("demo_pixel_sha256") != fingerprint:
            continue
        if reference["image_size"] != list(image.size):
            raise ValueError("Reference dimensions do not match the uploaded image")
        if reference["split"] not in ("train", "validation", "valid"):
            raise ValueError("Detection quality reference must use a development split")
        metrics = detection_metrics(predictions, reference["annotations"])
        metrics.update(source_image=reference["source_image"], split=reference["split"])
        return metrics
    return None


def segmentation_metrics(predicted_mask, ground_truth):
    """Calculate lesion-only Dice and IoU on aligned binary masks."""
    import numpy as np

    prediction = np.asarray(predicted_mask)
    target = np.asarray(ground_truth)
    if prediction.ndim != 2 or prediction.shape != target.shape:
        raise ValueError("Predicted and reference mask dimensions must match")
    if not set(np.unique(prediction)) <= {0, 1, 255} or not set(np.unique(target)) <= {0, 1, 255}:
        raise ValueError("Quality metrics require binary lesion masks")
    prediction = prediction > 0
    target = target > 0
    intersection = int((prediction & target).sum())
    predicted_pixels = int(prediction.sum())
    target_pixels = int(target.sum())
    union = predicted_pixels + target_pixels - intersection
    total = predicted_pixels + target_pixels
    return {"dice": 2 * intersection / total if total else 1.0,
            "iou": intersection / union if union else 1.0,
            "true_positive_pixels": intersection,
            "false_positive_pixels": predicted_pixels - intersection,
            "false_negative_pixels": target_pixels - intersection}


def get_segmentation_quality(image, predicted_mask, reference_root=None):
    """Score an exact development-image match using its saved lesion mask."""
    from PIL import Image

    root = Path(reference_root or os.environ.get(
        "DENTAL_XRAY_REFERENCE_ROOT",
        str(Path(__file__).resolve().parents[1] / "samples" / "demo_sample_records")))
    directory = root / "LESIONS" / "Segmentation" / "ground_truth"
    fingerprint = image_fingerprint(image)
    for path in sorted(directory.glob("*.json")):
        reference = json.loads(path.read_text())
        if reference.get("demo_pixel_sha256") != fingerprint:
            continue
        if reference["split"] not in ("train", "validation", "valid"):
            raise ValueError("Segmentation reference must use a development split")
        if reference["image_size"] != list(image.size):
            raise ValueError("Reference dimensions do not match the uploaded image")
        mask_path = directory / reference["mask_file"]
        if mask_path.resolve().parent != directory.resolve():
            raise ValueError("Invalid reference mask path")
        if hashlib.sha256(mask_path.read_bytes()).hexdigest() != reference["mask_sha256"]:
            raise ValueError("Ground-truth mask hash mismatch")
        with Image.open(mask_path) as target:
            if target.size != image.size:
                raise ValueError("Ground-truth mask dimensions do not match the image")
            metrics = segmentation_metrics(predicted_mask, target)
        metrics.update(source_image=reference["source_image"], split=reference["split"])
        return metrics
    return None


def classification_metrics(predicted_labels, ground_truth_labels):
    """Compare the actual decoded label set with the annotated label set."""
    prediction = set(predicted_labels)
    target = set(ground_truth_labels)
    matched = prediction & target
    denominator = len(prediction) + len(target)
    return {"exact_match": prediction == target,
            "precision": len(matched) / len(prediction) if prediction else None,
            "recall": len(matched) / len(target) if target else None,
            "f1": 2 * len(matched) / denominator if denominator else 1.0,
            "missed_labels": sorted(target - prediction),
            "extra_labels": sorted(prediction - target)}


def get_classification_quality(image, result, model, reference_root=None):
    """Score a compatible exact-image reference against current decoded outputs."""
    root = Path(reference_root or os.environ.get(
        "DENTAL_XRAY_REFERENCE_ROOT",
        str(Path(__file__).resolve().parents[1] / "samples" / "demo_sample_records")))
    fingerprint = image_fingerprint(image)
    for path in sorted((root / "classification").glob("*.json")):
        reference = json.loads(path.read_text())
        if (reference.get("demo_pixel_sha256") != fingerprint
                or reference["dataset"] != model["dataset"]
                or reference["input_kind"] != model["input_kind"]
                or reference["classes"] != model["classes"]):
            continue
        if reference["split"] not in ("train", "val", "valid", "validation"):
            raise ValueError("Classification reference must use a development split")
        if reference["image_size"] != list(image.size):
            raise ValueError("Classification reference dimensions do not match the image")
        predicted = result["labels"] if "labels" in result else [result["label"]]
        if not set(predicted + reference["labels"]) <= set(model["classes"]):
            raise ValueError("Classification labels differ from the model label space")
        metrics = classification_metrics(predicted, reference["labels"])
        metrics.update(ground_truth_labels=reference["labels"],
                       source_image=reference["source_image"], split=reference["split"],
                       multilabel="labels" in result)
        return metrics
    return None
