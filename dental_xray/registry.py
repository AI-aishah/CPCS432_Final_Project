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

    def list(self, task: str | None = None) -> list[dict]:
        return [entry.copy() for entry in self.models.values() if task is None or entry["task"] == task]

    def get(self, model_id: str) -> dict:
        try:
            return self.models[model_id].copy()
        except KeyError as exc:
            raise ValueError(f"Unknown model id: {model_id}") from exc

    def resolve(self, model_id: str) -> list[Path]:
        entry = self.get(model_id)
        paths = []
        for key in entry["assets"]:
            path = self.artifact_root / key
            if not path.is_file():
                raise FileNotFoundError(f"Artifact for {model_id} is unavailable: {path}")
            paths.append(path)
        return paths
