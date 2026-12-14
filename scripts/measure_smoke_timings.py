"""Measure one cold end-to-end call and one warm call on representative samples."""
import json
import os
import platform
import time
from pathlib import Path

import PIL
import numpy as np
import sklearn
import torch
import torchvision
from PIL import Image

from dental_xray import InferenceService

ROOT = Path(os.environ["DENTAL_XRAY_ARTIFACT_ROOT"])
CROP = Image.open(os.environ["DENTAL_XRAY_HANOI_CROP"])
DENTEX_CROP = Image.open(os.environ["DENTAL_XRAY_DENTEX_CROP"])
RADIOGRAPH = Image.open(os.environ["DENTAL_XRAY_RADIOGRAPH"])
MODELS = ("a1_hanoi_lbp_ann", "a1_dentex4_lbp_ann", "a1_dentex3_hog_ann",
          "a2_mobilenetv2", "a2_resnet50", "a2_efficientnet_b0", "final_e2", "final_e3",
          "final_r3", "a2_yolov8n", "a2_retinanet", "a2_ssdlite320", "a2_fcos",
          "a2_u_net_resnet18", "a2_fcn_resnet50", "a2_deeplabv3_mobilenetv3_large")

records = []
for model_id in MODELS:
    service = InferenceService(ROOT, "cpu")
    spec = service.registry.get(model_id)
    image = (CROP if spec["dataset"] == "hanoi" else DENTEX_CROP) if spec["task"] == "classification" else RADIOGRAPH
    kind = spec["input_kind"] if spec["task"] == "classification" else "radiograph"
    loader = InferenceService(ROOT, "cpu")
    dependencies = [model_id]
    if model_id in ("final_e2", "final_e3", "final_r3"):
        dependencies += ["a2_mobilenetv2", "a2_resnet50", "a2_efficientnet_b0"]
    t0 = time.perf_counter()
    for dependency in dict.fromkeys(dependencies):
        loader._load(dependency)
    checkpoint_load_ms = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    service.analyze(image, model_id, input_kind=kind)
    cold_total_ms = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    service.analyze(image, model_id, input_kind=kind)
    warm_total_ms = (time.perf_counter() - t0) * 1000
    preprocess_ms = None
    if model_id.startswith("a2_") and spec["task"] == "classification":
        from dental_xray.adapters.backbones import preprocess
        name = service._load(model_id).name
        t0 = time.perf_counter()
        preprocess(name, image)
        preprocess_ms = (time.perf_counter() - t0) * 1000
    records.append({"model_id": model_id, "task": spec["task"],
                    "cold_checkpoint_load_ms": checkpoint_load_ms,
                    "cold_first_request_ms": cold_total_ms, "warm_total_ms": warm_total_ms,
                    "preprocessing_only_ms": preprocess_ms, "size_px": list(image.size)})

report = {"device": "CPU", "python": platform.python_version(), "torch": torch.__version__,
          "torchvision": torchvision.__version__, "numpy": np.__version__,
          "pillow": PIL.__version__, "scikit_learn": sklearn.__version__,
          "method": "Cold checkpoint load timed separately with lazy dependency loading; a separate fresh service measured cold first request and warm request. End-to-end requests include validation, preprocessing, model execution and output packaging. Isolated preprocessing measured only for the three A2 CNNs; other adapters integrate transform execution in their forward wrappers. Single samples, not benchmarks.",
          "measurements": records}
print(json.dumps(report, indent=2))
