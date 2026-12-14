"""Lazy inference service used by downstream applications."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from .registry import ModelRegistry


class InferenceService:
    def __init__(self, artifact_root: Path | None = None, device: str | None = None):
        import torch
        self.registry = ModelRegistry(artifact_root=artifact_root)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        self._loaded = {}

    def list_models(self, task: str | None = None) -> list[dict]:
        return self.registry.list(task)

    def _load(self, model_id):
        if model_id in self._loaded:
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
        elif model_id in {"a2_mobilenetv2", "a2_resnet50", "a2_efficientnet_b0"}:
            from .adapters.classification import FinalCNN
            if model_id == "a2_resnet50":
                paths.append(self.registry.artifact_root / "main/Aishah/Final_Evaluation/resnet50-11ad3fa6.pth")
            loaded = FinalCNN(spec, paths, self.device)
        elif model_id in {"final_e2", "final_e3"}:
            loaded = model_id
        else:
            raise NotImplementedError(f"Model adapter is not implemented: {model_id}")
        self._loaded[model_id] = loaded
        return loaded

    def _support_paths(self, model_id):
        root = self.registry.artifact_root
        if model_id.startswith("a1_dentex4_"):
            estimator = model_id.split("_")[-1]
            feature = "lbp" if "_lbp_" in model_id else "orb"
            if estimator in ("svm", "knn"):
                return []
            scaler_model = "svm" if estimator == "ann" else estimator
            return [root / f"A1/Jana/SourceCode/Dentex/checkpoints and Results/{scaler_model}_{feature}.joblib"]
        if model_id.startswith("a1_dentex3_"):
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
        signature = {(s["task"], s["input_kind"], tuple(s["classes"])) for s in specs}
        if len(signature) != 1:
            raise ValueError("Models must share task, input kind and class definitions")
        return [self.predict_classification(model_id, image, input_kind) for model_id in model_ids]


def analyze(image, *, service: InferenceService, model_ids: list[str], input_kind: str):
    """Application entry point. Supply explicit crop/radiograph kind and selected model IDs."""
    if not isinstance(service, InferenceService):
        raise TypeError("service must be an InferenceService")
    return {"results": [service.predict_classification(mid, image, input_kind) for mid in model_ids]}
