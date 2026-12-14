# Inference API

The `dental_xray` package exports `list_models`, `get_model_info`, `analyze`, and `compare_models`. The object-oriented equivalent is `InferenceService(artifact_root=None, device=None)`.

```python
from PIL import Image
from dental_xray import InferenceService

service = InferenceService()  # artifact root from DENTAL_XRAY_ARTIFACT_ROOT; CUDA auto-selected when available
choices = service.list_models("classification")
model = "final_e3"
info = service.registry.get(model)
result = service.analyze(Image.open("tooth.png"), model, input_kind="lesion_crop")
```

`list_models(task=None)` returns registry metadata with `registered`, artifact `available`, unknown-until-loaded `loadable`, and verification status. `get_model_info(model_id)` returns one record. Loading is lazy. Set `device="cpu"` for CPU, or `device="cuda"` to require CUDA.

`analyze(image, model_id, input_kind=...)` accepts a PIL image or readable image path. Classification requires the exact registered `lesion_crop` or `tooth_crop`; a conservative size/aspect guard also rejects panoramic-scale images mislabeled as crops. Detection and segmentation take a full radiograph. Errors are raised as `ValueError` for bad input/compatibility, `FileNotFoundError` for missing artifacts, and the underlying model error if deserialization or inference fails.

`compare_models(image, model_ids, input_kind=..., service=None)` only compares entries with the same task, dataset, input contract, and ordered class mapping. Pass an existing `InferenceService` to reuse its LRU cache. Detection and segmentation comparisons use `input_kind="radiograph"`.

Classification fields include `label` or `labels`, class `probabilities` only when supported by the trained estimator, optional native `decision_scores`, and `inference_ms`. Detection returns `detections` with `box_xyxy` in original image pixels, `class`, and `confidence`. Segmentation returns base64-encoded PNG `mask_png` and `overlay_png` plus original `size`. E2/E3 also return member probabilities and voting weights. R3 returns PAI 3/4/5 probabilities and gate weights.

All scalar and structured values are JSON-friendly. The image encodings are ASCII base64 strings; decode with `base64.b64decode`. Do not use outputs for clinical decisions.
