"""Reproduce original development masks and compare original-model inference.

This is a read-only audit utility. It does not train models, change checkpoints,
or read the held-out split. See docs/STREAMLIT_PHASE2_SEGMENTATION.md.
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

LESION_CATEGORY_ID = 2
EXPECTED_DATASET_SHA256 = "0e49d17501d9829a8236e203c1d75b7cfb59885edbffcf2bcb106b82ee8fced4"
EXPECTED_MASK_ARCHIVE_SHA256 = "c054cb46cb2445399655354aa4e6b91e2b2f240ddce562ab6544750ba1837a2c"
REFERENCE = {
    "LESIONS_Segmentation_001.png": {
        "file_name": "284_jpg.rf.3edefe4b360fc714417019081d4045fa.jpg",
        "source_name": "284.jpg",
        "image_id": 0,
        "image_sha256": "3ff7c50ee6067750a1c938629a925fdc43a4a16bb27177a02cb56c7ce02f03da",
        "annotation_ids": [1, 2],
        "category_counts": {1: 1, 2: 1},
        "crown_pixels": 10534,
        "lesion_pixels": 245,
        "binary_mask_png_sha256": "0c33ccc2fb05685e66b462d1588475692c91778f9c84256d205a3a47e9c88550",
    },
    "LESIONS_Segmentation_002.png": {
        "file_name": "896_jpg.rf.d537f955bb04cc963efb97cc8146d2cf.jpg",
        "source_name": "896.jpg",
        "image_id": 1,
        "image_sha256": "dfa88187e2037aa7cc9074dcef499912effab56ee1a303857f9e0d89254a74de",
        "annotation_ids": [3, 4, 5, 6],
        "category_counts": {1: 3, 2: 1},
        "crown_pixels": 6881,
        "lesion_pixels": 762,
        "binary_mask_png_sha256": "ba001c053cff5cc0ee8ebb7dff6e688a722900b7773bbbc90e13c8a487632b26",
    },
}

CHECKPOINTS = {
    "a2_u_net_resnet18": (
        "results/AISHAH/Part5_UNet_ResNet18/Segmentation_Cleaned_V2/Training/"
        "UNet_ResNet18_Binary_V2/best.pt",
        "883eff4cbdabcc8e47641906bb83300911e2026d1bc40d91354bcfdc5f11f45d",
    ),
    "a2_fcn_resnet50": (
        "results/JANA/Segmentation_Cleaned_V2/Part_5/checkpoint.pt",
        "bb3b0594e9944008105fc6d2e6d46ba5214ffdf260d07eda7b89f453e28ed1ee",
    ),
    "a2_deeplabv3_mobilenetv3_large": (
        "results/Luluah/Part5_DeepLabV3_MobileNetV3/Segmentation_Cleaned_V2/Training/best.pt",
        "8bd5cca4e71a310c877043961497e7a2f529dfdecbcd089de64fca199a2a87e6",
    ),
}


def rasterize_polygon_annotations(annotations, width: int, height: int,
                                 category_id: int) -> np.ndarray:
    """Use the source notebooks' cv2.fillPoly + np.rint mask construction."""
    mask = np.zeros((height, width), dtype=np.uint8)
    for annotation in annotations:
        if annotation["category_id"] != category_id:
            continue
        polygons = annotation["segmentation"]
        if not isinstance(polygons, list) or not polygons or annotation.get("iscrowd", 0):
            raise ValueError(f"Expected polygon annotations for COCO annotation {annotation['id']}.")
        for polygon in polygons:
            points = np.asarray(polygon, dtype=np.float64)
            if points.ndim != 1 or len(points) < 6 or len(points) % 2:
                raise ValueError(f"Invalid polygon for COCO annotation {annotation['id']}.")
            xy = points.reshape(-1, 2)
            if (not np.isfinite(xy).all() or (xy < 0).any()
                    or (xy > [width, height]).any()):
                raise ValueError(f"Out-of-bounds polygon for COCO annotation {annotation['id']}.")
            cv2.fillPoly(mask, [np.rint(xy).astype(np.int32)], color=1)
    return mask


def _original_unet_class():
    """Build the custom U-Net exactly as defined in Aishah's Part 5 notebook."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as functional
    from torchvision.models import resnet18

    class ConvBlock(nn.Module):
        def __init__(self, in_channels, out_channels):
            super().__init__()
            self.block = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            )

        def forward(self, x):
            return self.block(x)

    class DecoderBlock(nn.Module):
        def __init__(self, in_channels, skip_channels, out_channels):
            super().__init__()
            self.conv = ConvBlock(in_channels + skip_channels, out_channels)

        def forward(self, x, skip):
            x = functional.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            return self.conv(torch.cat([x, skip], dim=1))

    class OriginalUNetResNet18(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = resnet18(weights=None)
            self.encoder.fc = nn.Identity()
            self.encoder.avgpool = nn.Identity()
            self.decoder1 = DecoderBlock(512, 256, 256)
            self.decoder2 = DecoderBlock(256, 128, 128)
            self.decoder3 = DecoderBlock(128, 64, 64)
            self.decoder4 = DecoderBlock(64, 64, 32)
            self.segmentation_head = nn.Sequential(
                nn.Conv2d(32, 16, 3, padding=1, bias=False),
                nn.BatchNorm2d(16), nn.ReLU(inplace=True), nn.Conv2d(16, 1, 1),
            )

        def forward(self, x):
            input_size = x.shape[-2:]
            e0 = self.encoder.relu(self.encoder.bn1(self.encoder.conv1(x)))
            e1 = self.encoder.layer1(self.encoder.maxpool(e0))
            e2 = self.encoder.layer2(e1)
            e3 = self.encoder.layer3(e2)
            e4 = self.encoder.layer4(e3)
            d1 = self.decoder1(e4, e3)
            d2 = self.decoder2(d1, e2)
            d3 = self.decoder3(d2, e1)
            d4 = self.decoder4(d3, e0)
            d5 = functional.interpolate(d4, size=input_size, mode="bilinear", align_corners=False)
            return self.segmentation_head(d5)

    return OriginalUNetResNet18


def _build_original_model(model_id: str, checkpoint: Path):
    """Instantiate checkpoint architecture from the corresponding original notebook."""
    import torch
    import torch.nn as nn
    from torchvision.models import resnet50
    from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large
    from torchvision.models.segmentation.fcn import _fcn_resnet
    from torchvision.ops.misc import FrozenBatchNorm2d

    path, expected_hash = CHECKPOINTS[model_id]
    if sha256(checkpoint) != expected_hash:
        raise ValueError(f"Checkpoint hash differs from the verified original: {path}")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if model_id == "a2_u_net_resnet18":
        model = _original_unet_class()()
        weights = state["model_state_dict"]
    elif model_id == "a2_fcn_resnet50":
        # Equivalent to notebook make_fcn() after replacing the pretrained final
        # classifier with one logit and disabling its auxiliary classifier.
        backbone = resnet50(weights=None, norm_layer=FrozenBatchNorm2d)
        model = _fcn_resnet(backbone, num_classes=1, aux=False)
        weights = state["best_model"]
    else:
        # Exact no-download architecture path from Luluah's make_model(False).
        model = deeplabv3_mobilenet_v3_large(
            weights=None, weights_backbone=None, num_classes=1, aux_loss=False
        )
        weights = state["model"]
    model.load_state_dict(weights, strict=True)
    del state
    return model.eval().requires_grad_(False)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_coco_records(archive_path: Path):
    if sha256(archive_path) != EXPECTED_DATASET_SHA256:
        raise ValueError("The supplied cleaned dataset archive is not the audited V2 archive.")
    with zipfile.ZipFile(archive_path) as archive:
        coco = json.loads(archive.read("valid/_annotations.coco.json"))
        categories = {item["id"]: item["name"] for item in coco["categories"]}
        if categories != {1: "crown", 2: "periaphical_lesion"}:
            raise ValueError(f"Unexpected source annotation categories: {categories}")
        by_id = defaultdict(list)
        for annotation in coco["annotations"]:
            by_id[annotation["image_id"]].append(annotation)
        return archive, {item["file_name"]: item for item in coco["images"]}, by_id


def _draw_diagnostic(path: Path, rgb: np.ndarray, gt: np.ndarray, pred: np.ndarray,
                     title: str) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    overlay = rgb.astype(np.float32).copy()
    true_positive = gt & pred
    false_positive = ~gt & pred
    false_negative = gt & ~pred
    for region, color in ((true_positive, (35, 180, 90)),
                          (false_positive, (50, 115, 230)),
                          (false_negative, (235, 75, 75))):
        overlay[region] = 0.48 * overlay[region] + 0.52 * np.asarray(color)
    fig, axes = plt.subplots(1, 4, figsize=(18, 5), constrained_layout=True)
    axes[0].imshow(rgb)
    axes[0].set_title("Original radiograph")
    axes[1].imshow(gt, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axes[1].set_title("Verified lesion mask")
    axes[2].imshow(pred, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axes[2].set_title("Predicted lesion mask")
    axes[3].imshow(np.clip(overlay, 0, 255).astype(np.uint8))
    axes[3].set_title("TP green · FP blue · FN red")
    for axis in axes:
        axis.axis("off")
    axes[3].legend(handles=[Patch(facecolor=(35/255, 180/255, 90/255), label="TP"),
                            Patch(facecolor=(50/255, 115/255, 230/255), label="FP"),
                            Patch(facecolor=(235/255, 75/255, 75/255), label="FN")],
                   loc="lower right", framealpha=0.9)
    fig.suptitle(title)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_audit(archive_path: Path, mask_archive_path: Path, samples_dir: Path,
              artifact_root: Path, output_dir: Path):
    import torch
    from torchvision.transforms import functional as tf
    from dental_xray import InferenceService

    _, images, annotations_by_id = _load_coco_records(archive_path)
    if sha256(mask_archive_path) != EXPECTED_MASK_ARCHIVE_SHA256:
        raise ValueError("The supplied original development mask archive is not the audited archive.")
    with zipfile.ZipFile(mask_archive_path) as mask_archive:
        mask_manifest = list(csv.DictReader(io.StringIO(
            mask_archive.read("semantic_mask_manifest.csv").decode("utf-8")
        )))
        mask_manifest_by_name = {row["file_name"]: row for row in mask_manifest}
        original_mask_bytes = {
            sample["file_name"]: mask_archive.read(
                "binary/valid/" + sample["file_name"].removesuffix(".jpg") + ".png"
            )
            for sample in REFERENCE.values()
        }
    output_dir.mkdir(parents=True, exist_ok=True)
    service = InferenceService(artifact_root=artifact_root, device="cpu")
    manifest_path = samples_dir / "sample_manifest.csv"
    if not manifest_path.is_file():
        manifest_path = ROOT / "samples" / "demo_sample_records" / "sample_manifest.csv"
    with manifest_path.open(newline="", encoding="utf-8") as stream:
        demo_manifest = {row["original_sample_id"]: row for row in csv.DictReader(stream)}
    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    results = {"dataset_archive_sha256": sha256(archive_path), "device": "CPU",
               "samples": [], "original_model_parity": []}

    for demo_name, expected in REFERENCE.items():
        manifest_row = demo_manifest.get(expected["file_name"])
        if manifest_row is not None:
            demo_name = manifest_row["filename"]
        demo_path = samples_dir / "LESIONS" / "Segmentation" / demo_name
        if not demo_path.is_file():
            raise FileNotFoundError(demo_path)
        if (manifest_row is None or manifest_row["dataset"] != "LESIONS"
                or manifest_row["task"] != "segmentation"
                or manifest_row["input_kind"] != "radiograph"
                or manifest_row["source_split"] != "valid"
                or manifest_row["original_sample_id"] != expected["file_name"]):
            raise ValueError(f"Demo manifest provenance/task mismatch for {demo_name}")
        info = images.get(expected["file_name"])
        if info is None or info["id"] != expected["image_id"]:
            raise ValueError(f"COCO image ID/name mismatch for {demo_name}")
        if info.get("extra", {}).get("name") != expected["source_name"]:
            raise ValueError(f"Source image mapping mismatch for {demo_name}")
        if (info["width"], info["height"]) != (1024, 512):
            raise ValueError(f"Unexpected source dimensions for {demo_name}")
        member = f"valid/{expected['file_name']}"
        with zipfile.ZipFile(archive_path) as dataset_archive:
            original_bytes = dataset_archive.read(member)
        image_hash = hashlib.sha256(original_bytes).hexdigest()
        if image_hash != expected["image_sha256"]:
            raise ValueError(f"Original source image hash mismatch for {demo_name}")
        with Image.open(io.BytesIO(original_bytes)) as source:
            if source.getexif():
                raise ValueError(f"Unexpected orientation metadata for {demo_name}")
            rgb_image = source.convert("RGB")
            rgb = np.asarray(rgb_image)
        with Image.open(demo_path) as sample:
            demo_rgb = np.asarray(sample.convert("RGB"))
        if rgb.shape != (512, 1024, 3) or not np.array_equal(rgb, demo_rgb):
            raise ValueError(f"Demo sample pixels/spatial geometry differ from source: {demo_name}")

        anns = annotations_by_id[info["id"]]
        ids = sorted(annotation["id"] for annotation in anns)
        category_counts = {category: sum(a["category_id"] == category for a in anns)
                           for category in (1, 2)}
        if ids != expected["annotation_ids"] or category_counts != expected["category_counts"]:
            raise ValueError(f"COCO annotation linkage mismatch for {demo_name}")
        crown = rasterize_polygon_annotations(anns, 1024, 512, category_id=1).astype(bool)
        gt = rasterize_polygon_annotations(anns, 1024, 512,
                                           category_id=LESION_CATEGORY_ID).astype(bool)
        if int(crown.sum()) != expected["crown_pixels"] or int(gt.sum()) != expected["lesion_pixels"]:
            raise ValueError(f"Rasterized source counts mismatch for {demo_name}")
        if (crown & gt).any():
            raise ValueError(f"The original masks are not class-exclusive for {demo_name}")
        saved_mask_bytes = original_mask_bytes[expected["file_name"]]
        mask_hash = hashlib.sha256(saved_mask_bytes).hexdigest()
        manifest_mask = mask_manifest_by_name.get(expected["file_name"])
        if (mask_hash != expected["binary_mask_png_sha256"] or manifest_mask is None
                or manifest_mask["binary_sha256"] != mask_hash
                or int(manifest_mask["lesion_pixels"]) != expected["lesion_pixels"]):
            raise ValueError(f"Saved original mask does not match its verified manifest for {demo_name}")
        with Image.open(io.BytesIO(saved_mask_bytes)) as original_mask_image:
            saved_mask = np.asarray(original_mask_image)
        if (saved_mask.shape != gt.shape or not set(np.unique(saved_mask).tolist()) <= {0, 1}
                or not np.array_equal(saved_mask.astype(bool), gt)):
            raise ValueError(f"Reconstructed COCO lesion mask differs from saved mask pixels for {demo_name}")

        image_tensor = tf.normalize(tf.to_tensor(rgb_image), mean, std).unsqueeze(0)
        sample_record = {"demo_sample": demo_name, "source_split": "valid",
                         "image_id": info["id"], "source_name": expected["source_name"],
                         "file_name": expected["file_name"], "annotation_ids": ids,
                         "category_counts": {str(k): v for k, v in category_counts.items()},
                         "source_image_sha256": image_hash, "binary_mask_png_sha256": mask_hash,
                         "reconstructed_mask_matches_original_pixels": True,
                         "source_dimensions": [1024, 512], "source_pixels_equal_demo_pixels": True,
                         "exif_orientation_metadata": "absent", "crown_pixels_excluded": int(crown.sum()),
                         "lesion_ground_truth_pixels": int(gt.sum()), "models": {}}

        for model_id, (relative_checkpoint, checkpoint_hash) in CHECKPOINTS.items():
            checkpoint_path = artifact_root / relative_checkpoint
            if not checkpoint_path.is_file() or sha256(checkpoint_path) != checkpoint_hash:
                raise ValueError(f"Original checkpoint missing/hash mismatch: {relative_checkpoint}")
            original_model = _build_original_model(model_id, checkpoint_path)
            with torch.inference_mode():
                original_output = original_model(image_tensor)
                if isinstance(original_output, dict):
                    original_output = original_output["out"]
                if tuple(original_output.shape) != (1, 1, 512, 1024):
                    raise ValueError(f"Original output tensor has wrong shape: {model_id}")
                original_mask = original_output[0, 0].sigmoid().cpu().numpy() >= 0.5

                unified_segmenter = service._load(model_id)
                unified_output = unified_segmenter.model(image_tensor)
                if isinstance(unified_output, dict):
                    unified_output = unified_output["out"]
                max_logit_delta = float((original_output - unified_output.cpu()).abs().max())
                if max_logit_delta > 1e-6:
                    raise AssertionError(f"Original/unified logits differ for {model_id}: {max_logit_delta}")

            unified_result = service.analyze(rgb_image, model_id, input_kind="radiograph")
            unified_mask_image = Image.open(io.BytesIO(base64.b64decode(unified_result["mask_png"])))
            overlay_image = Image.open(io.BytesIO(base64.b64decode(unified_result["overlay_png"])))
            unified_mask = np.asarray(unified_mask_image) > 0
            if unified_mask_image.size != rgb_image.size or overlay_image.size != rgb_image.size:
                raise AssertionError(f"API mask/overlay shape mismatch for {model_id}")
            if not np.array_equal(original_mask, unified_mask):
                raise AssertionError(f"Original and unified binary masks differ for {model_id}")
            if not np.array_equal(np.asarray(overlay_image)[~unified_mask], rgb[~unified_mask]):
                raise AssertionError(f"Overlay changed pixels outside the mask for {model_id}")
            tp = int((unified_mask & gt).sum())
            fp = int((unified_mask & ~gt).sum())
            fn = int((~unified_mask & gt).sum())
            union = tp + fp + fn
            metrics = {"tp": tp, "fp": fp, "fn": fn,
                       "predicted_pixels": int(unified_mask.sum()),
                       "iou": tp / union if union else 1.0,
                       "dice": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0}
            sample_record["models"][model_id] = metrics
            results["original_model_parity"].append({"sample": demo_name, "model_id": model_id,
                                                       "checkpoint_sha256": checkpoint_hash,
                                                       "max_abs_logit_delta": max_logit_delta,
                                                       "mask_exact_match": True})
            figure = output_dir / f"{Path(demo_name).stem}_{model_id}.png"
            _draw_diagnostic(figure, rgb, gt, unified_mask,
                             f"{demo_name} · {model_id} · IoU {metrics['iou']:.4f} · Dice {metrics['dice']:.4f}")
            del original_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        results["samples"].append(sample_record)

    output_path = output_dir / "segmentation_phase2_results.json"
    output_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"result_file": str(output_path), "samples": results["samples"],
                      "original_model_parity": results["original_model_parity"]}, indent=2))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-archive", type=Path, default=Path("/tmp/segmentation.zip"))
    parser.add_argument("--mask-archive", type=Path,
                        default=Path("/tmp/development_semantic_masks_v2.zip"))
    parser.add_argument("--samples-dir", type=Path, default=ROOT / "demo_samples")
    parser.add_argument("--artifact-root", type=Path, default=Path(".venv/artifacts"))
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/segmentation_phase2_diagnostics"))
    args = parser.parse_args()
    run_audit(args.dataset_archive, args.mask_archive, args.samples_dir,
              args.artifact_root, args.output_dir)


if __name__ == "__main__":
    main()
