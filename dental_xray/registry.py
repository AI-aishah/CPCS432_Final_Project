"""Model metadata and explicit external artifact resolution."""
from __future__ import annotations

import json
import os
from pathlib import Path


class ModelRegistry:
    def __init__(self, path: Path | None = None, artifact_root: Path | None = None):
        self.path = path or Path(__file__).with_name("models.json")
        self.artifact_root = artifact_root or Path(os.environ.get("DENTAL_XRAY_ARTIFACT_ROOT", "artifacts"))
        data = json.loads(self.path.read_text())
        self.models = {entry["id"]: entry for entry in data["models"]}
        self.artifacts = data["artifacts"]
        verification_path = self.path.with_name("verification.json")
        self.verification = json.loads(verification_path.read_text()) if verification_path.is_file() else {}
        self.verification_by_id = {row["model_id"]: row for row in self.verification.get("models", [])}

    def list(self, task: str | None = None) -> list[dict]:
        return [self._annotate(entry) for entry in self.models.values() if task is None or entry["task"] == task]

    def get(self, model_id: str) -> dict:
        try:
            return self._annotate(self.models[model_id])
        except KeyError as exc:
            raise ValueError(f"Unknown model id: {model_id}") from exc

    def _annotate(self, entry: dict) -> dict:
        result = entry.copy()
        result["registered"] = True
        required = [self.artifact_root / key for key in entry["assets"]]
        result["checkpoint_locations"] = list(entry["assets"])
        result["available"] = all(path.is_file() for path in required)
        # Loadability requires deserialization on the selected runtime and is
        # established only when the adapter is actually loaded.
        verification = self.verification_by_id.get(entry["id"], {})
        result["loadable"] = verification.get("checkpoint_loaded")
        result["verification_status"] = verification.get("status", "NOT TESTED")
        result["output_schema"] = {
            "classification": "label(s), optional probabilities/native decision scores, inference_ms",
            "detection": "detections with original-image xyxy boxes, PAI class, confidence",
            "segmentation": "base64 PNG binary mask and overlay, original dimensions, lesion area and native pixel probabilities",
        }[entry["task"]]
        return result

    def resolve(self, model_id: str) -> list[Path]:
        entry = self.get(model_id)
        paths = []
        for key in entry["assets"]:
            path = self.artifact_root / key
            if not path.is_file():
                raise FileNotFoundError(f"Artifact for {model_id} is unavailable: {path}")
            paths.append(path)
        return paths
