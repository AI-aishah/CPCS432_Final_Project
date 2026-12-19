"""Lazy inference service used by downstream applications."""
from __future__ import annotations

import time
from collections import OrderedDict
from io import BytesIO
import base64
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from .registry import ModelRegistry


class InferenceService:
    def __init__(self, artifact_root: Path | None = None, device: str | None = None,
                 max_loaded_models: int = 4):
        import torch
        self.registry = ModelRegistry(artifact_root=artifact_root)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        if max_loaded_models < 1:
            raise ValueError("max_loaded_models must be positive")
        self.max_loaded_models = max_loaded_models
        self._loaded = OrderedDict()

    def list_models(self, task: str | None = None) -> list[dict]:
        return self.registry.list(task)

    def _load(self, model_id):
        if model_id in self._loaded:
            self._loaded.move_to_end(model_id)
            return self._loaded[model_id]
        spec = self.registry.get(model_id)
        paths = self.registry.resolve(model_id)
        if model_id.startswith("a1_"):
            from .adapters.classification import AssignmentOne
            vocab = self.registry.artifact_root / "A1/Aishah/ORB_Features/orb_features.npz"
            if model_id in ("a1_hanoi_orb_ann", "a1_hanoi_orb_svm", "a1_hanoi_orb_knn"):
                paths.append(vocab)
            support = self._support_paths(model_id)
            paths.extend(support)
            loaded = AssignmentOne(spec, paths, self.device)
        elif model_id.startswith("a2_") and spec["task"] == "segmentation":
            from .adapters.segmentation import Segmenter
            loaded = Segmenter(spec, paths, self.device)
        elif model_id.startswith("a2_") and spec["task"] == "detection":
            from .adapters.detection import Detector
            loaded = Detector(model_id, paths[0], self.device)
        elif model_id in {"a2_mobilenetv2", "a2_resnet50", "a2_efficientnet_b0"}:
            from .adapters.classification import FinalCNN
            if model_id == "a2_resnet50":
                paths.append(self.registry.artifact_root / "main/Aishah/Final_Evaluation/resnet50-11ad3fa6.pth")
            loaded = FinalCNN(spec, paths, self.device)
        elif model_id in {"final_e2", "final_e3"}:
            loaded = model_id
        elif model_id == "final_r3":
            from .adapters.r3 import R3Head
            loaded = R3Head(paths[0], paths[1], self.device)
        else:
            raise NotImplementedError(f"Model adapter is not implemented: {model_id}")
        while len(self._loaded) >= self.max_loaded_models:
            _, evicted = self._loaded.popitem(last=False)
            if hasattr(evicted, "to"):
                evicted.to("cpu")
            del evicted
            if self.device.startswith("cuda"):
                import torch
                torch.cuda.empty_cache()
        self._loaded[model_id] = loaded
        return loaded

    def _support_paths(self, model_id):
        root = self.registry.artifact_root
        if model_id.startswith("a1_dentex4_") and "_cnn_" not in model_id:
            estimator = model_id.split("_")[-1]
            feature = "lbp" if "_lbp_" in model_id else "orb"
            if estimator in ("svm", "knn"):
                return []
            scaler_model = "svm" if estimator == "ann" else estimator
            return [root / f"A1/Jana/SourceCode/Dentex/checkpoints and Results/{scaler_model}_{feature}.joblib"]
        if model_id.startswith("a1_dentex3_") and "_cnn_" not in model_id:
            feature = "HOG" if "_hog_" in model_id else "Gabor"
            return [root / f"A1/Luluah/Models/{feature}_ANN/{feature}_StandardScaler.joblib"]
        return []

    def predict_classification(self, model_id: str, image, input_kind: str):
        spec = self.registry.get(model_id)
        if spec["task"] != "classification":
            raise ValueError(f"{model_id} is not a classifier")
        if input_kind != spec["input_kind"]:
            raise ValueError(f"{model_id} requires input_kind={spec['input_kind']}")
        pil = self._image(image)
        # Reject panoramic-scale rasters even when a caller accidentally labels
        # them as a crop. Crop inputs can be arbitrary aspect ratios, so use a
        # conservative size+landscape check rather than a shape whitelist.
        if (pil.width >= 768 and pil.height >= 384
                and pil.width / pil.height >= 1.5):
            raise ValueError("Classification requires a lesion/tooth crop; full panoramic radiographs are not accepted")
        start = time.perf_counter()
        model = self._load(model_id)
        if model_id in {"final_e2", "final_e3"}:
            from .adapters.ensembles import vote
            members = {name: self.predict_classification(mid, pil, "lesion_crop")["probabilities"]
                       for name, mid in (("MobileNetV2", "a2_mobilenetv2"),
                                         ("ResNet50", "a2_resnet50"),
                                         ("EfficientNet-B0", "a2_efficientnet_b0"))}
            vectors = {name: np.array([values[c] for c in spec["classes"]])
                       for name, values in members.items()}
            probabilities, weights = vote(model_id, vectors)
            result = {"label": spec["classes"][int(probabilities.argmax())],
                      "probabilities": dict(zip(spec["classes"], map(float, probabilities), strict=True)),
                      "member_probabilities": members, "weights": weights}
        elif model_id == "final_r3":
            from .adapters.r3 import lbp_vector
            deep_parts = []
            for name, mid in (("EfficientNet-B0", "a2_efficientnet_b0"),
                              ("MobileNetV2", "a2_mobilenetv2"),
                              ("ResNet50", "a2_resnet50")):
                pooled, _ = self._load(mid).extract(pil)
                deep_parts.append(pooled.detach().cpu().numpy())
            deep = np.concatenate(deep_parts, axis=1)
            probabilities, label, gates = model.predict(deep, lbp_vector(pil))
            result = {"label": f"PAI {label}",
                      "probabilities": dict(zip(spec["classes"], map(float, probabilities), strict=True)),
                      "gate_weights": {"deep": float(gates[0]), "lbp": float(gates[1])}}
        elif model_id.startswith("a2_"):
            pooled, probabilities = model.extract(pil)
            labels = spec["classes"]
            result = {"label": labels[int(np.argmax(probabilities))],
                      "probabilities": dict(zip(labels, map(float, probabilities), strict=True))}
        else:
            result = model(pil)
        result.update(model_id=model_id, task="classification", inference_ms=(time.perf_counter()-start)*1000)
        return result

    def _image(self, image):
        if isinstance(image, Image.Image):
            out = image.copy()
        else:
            try:
                out = Image.open(image)
                out.load()
            except (OSError, UnidentifiedImageError, TypeError) as exc:
                raise ValueError("Input must be a readable image or PIL Image") from exc
        if out.width < 1 or out.height < 1:
            raise ValueError("Image dimensions must be positive")
        return out

    def compare(self, model_ids: list[str], image, input_kind: str):
        if not model_ids:
            raise ValueError("At least one model is required")
        specs = [self.registry.get(model_id) for model_id in model_ids]
        signature = {(s["task"], s["dataset"], s["input_kind"], tuple(s["classes"])) for s in specs}
        if len(signature) != 1:
            raise ValueError("Models must share task, input kind and class definitions")
        if specs[0]["task"] == "classification":
            if input_kind != specs[0]["input_kind"]:
                raise ValueError(f"Models require input_kind={specs[0]['input_kind']}")
            return [self.predict_classification(model_id, image, input_kind) for model_id in model_ids]
        if input_kind not in (None, "radiograph"):
            raise ValueError(f"{specs[0]['task']} comparison requires a full radiograph")
        return [self.analyze(image, model_id, input_kind="radiograph") for model_id in model_ids]

    def analyze(self, image, model_id: str, *, input_kind: str | None = None):
        spec = self.registry.get(model_id)
        pil = self._image(image)
        if spec["task"] == "classification":
            if input_kind is None:
                raise ValueError("input_kind is required for classification")
            return self.predict_classification(model_id, pil, input_kind)
        start = time.perf_counter()
        model = self._load(model_id)
        if spec["task"] == "detection":
            if input_kind not in (None, "radiograph"):
                raise ValueError("Detection requires a full radiograph")
            candidates = model(pil)
            # The original Part 4 reporting code applies this operating point
            # after inference. Keep the detector's evaluation settings intact.
            confidence_threshold = 0.25
            detections = [item for item in candidates
                          if item["confidence"] >= confidence_threshold]
            canvas = pil.convert("RGB").copy()
            from PIL import ImageDraw, ImageFont
            draw = ImageDraw.Draw(canvas)
            # Scale the labels with the radiograph so they remain legible when
            # an application displays the original-resolution overlay smaller.
            font = ImageFont.load_default(size=max(12, round(pil.width / 60)))
            padding = max(2, pil.width // 600)
            for item in detections:
                box = item["box_xyxy"]
                draw.rectangle(box, outline=(255, 40, 40), width=max(2, pil.width // 512))
                label = f"{item['class']} {item['confidence']:.2f}"
                left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
                label_width = right - left + 2 * padding
                label_height = bottom - top + 2 * padding
                x = max(0, min(box[0], pil.width - label_width))
                y = max(0, box[1] - label_height)
                draw.rectangle((x, y, x + label_width, y + label_height), fill=(130, 12, 12))
                draw.text((x + padding - left, y + padding - top), label,
                          font=font, fill=(255, 255, 255))
            stream = BytesIO()
            canvas.save(stream, format="PNG")
            return {"model_id": model_id, "task": "detection", "detections": detections,
                    "confidence_threshold": confidence_threshold,
                    "candidate_count": len(candidates),
                    "annotated_png": base64.b64encode(stream.getvalue()).decode("ascii"),
                    "image_size": list(pil.size), "inference_ms": (time.perf_counter()-start)*1000}
        if spec["task"] == "segmentation":
            if input_kind not in (None, "radiograph"):
                raise ValueError("Segmentation requires a full radiograph")
            result = model(pil)
            result.update(model_id=model_id, task="segmentation",
                          inference_ms=(time.perf_counter()-start)*1000)
            return result
        raise NotImplementedError(f"Inference is not implemented for task {spec['task']}")


_default_service = None


def _service():
    global _default_service
    if _default_service is None:
        _default_service = InferenceService()
    return _default_service


def list_models(task: str | None = None):
    return _service().list_models(task)


def get_model_info(model_id: str):
    return _service().registry.get(model_id)


def analyze(image, model_id: str, **options):
    return _service().analyze(image, model_id, **options)


def compare_models(image, model_ids: list[str], *, service: InferenceService | None = None, **options):
    input_kind = options.pop("input_kind", None)
    if options:
        raise TypeError(f"Unexpected options: {', '.join(options)}")
    return (service or _service()).compare(model_ids, image, input_kind)
