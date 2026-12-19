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

Segmentation also returns `lesion_pixels`, `lesion_area_fraction` (0–1), `mean_lesion_probability` (mean sigmoid probability across predicted foreground pixels, or null for an empty mask), `peak_lesion_probability` (maximum sigmoid probability over the image), and `mask_threshold` (0.5). These are native model scores and predicted area. Dice and IoU require a reference mask.

All scalar and structured values are JSON-friendly. The image encodings are ASCII base64 strings; decode with `base64.b64decode`. Do not use outputs for clinical decisions.

Detection applies the original Part 4 report operating point of confidence ≥ 0.25 before returning detections and drawing the overlay. The result includes `confidence_threshold` (0.25) and `candidate_count` (number returned by the detector before this reporting filter). Detector-level score screening, NMS, checkpoint weights and preprocessing retain their original settings.

The optional `dental_xray.quality.get_detection_quality(image, predictions, reference_root=None)` calculates precision, recall, F1, mean matched box IoU and matched/missed/false-positive counts for an exact development-image pixel match. References live outside Git in `DENTAL_XRAY_REFERENCE_ROOT/HANOI/Detection/*.json`, defaulting to local `samples/demo_sample_records`. Each reference includes `demo_pixel_sha256`, original `image_size`, development `split`, `source_image` and `annotations` with `class` and original `box_xyxy` coordinates. An unmatched upload returns None. Image hashes are produced by `image_fingerprint(image)`.

Matching uses descending confidence, identical PAI class and one-to-one box IoU ≥ 0.50. A duplicate or wrong class is a false positive. Precision without predictions and mean matched IoU without matches are null; recall/F1 on an annotated image with no predictions are zero. Streamlit labels these as quality on the current development image. Missing external references leave inference available and display a ground-truth requirement message.

Segmentation UI quality uses `get_segmentation_quality(image, predicted_mask, reference_root=None)` with Dice and lesion IoU calculated from the actual predicted binary mask and the exact image's saved lesion-only ground truth. Private references are stored in `DENTAL_XRAY_REFERENCE_ROOT/LESIONS/Segmentation/ground_truth/`. JSON metadata identifies the exact RGB pixel hash, dimensions, development split, PNG mask filename and SHA-256. Masks are never resized for scoring. A foreground miss scores zero; two empty masks score one by convention. Missing annotations return None. Analyze and Compare display Dice and IoU instead of the native pixel-probability summary.

Classification quality uses `get_classification_quality(image, result, model, reference_root=None)`. References under `DENTAL_XRAY_REFERENCE_ROOT/classification/` match exact image pixels, dataset, input kind and ordered class definitions. The UI displays ground-truth labels and exact decoded label-set agreement; multilabel outputs also display per-crop label F1 and missed/extra labels. Missing annotations return None. These are per-crop comparisons; dataset accuracy is not estimated from a single crop. Prediction probabilities and native decision scores remain model outputs.
