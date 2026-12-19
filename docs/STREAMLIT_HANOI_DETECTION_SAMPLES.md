# HANOI detection demo samples and Streamlit verification

**Date:** 2026-12-19

**Local collection cleanup:** The demo folder now contains only the twelve input PNGs, with their annotated classes in the filenames. The manifest, annotation JSON and verification outputs are preserved separately in the ignored `samples/demo_sample_records/` directory. Historical prediction records retain the filenames used during the original verification.

This follow-up resolves the original-radiograph extraction blocker documented in `STREAMLIT_PHASE2B_DETECTION.md`. No new dataset archive download was required. A previously cached 8 MiB prefix of the original image RAR contained complete JPEG members; libarchive decoded three selected files. The cleaned shared `hanoi_image_splits.csv` and `hanoi_crop_splits.csv` manifests establish development split, original source image identity, dimensions, PAI labels and original bounding boxes.

## Samples

The local ignored collection is `demo_samples/HANOI/Detection/`. Each input has its original 2473 × 1252 pixels preserved in lossless PNG format. Each original JPEG's SHA-256 matched the split manifest, and the decoded PNG pixels were identical to the decoded JPEG pixels. The three images were inspected for readable content and visible identifying information. The files contain no EXIF metadata. The original XML files were not independently retrieved; the companion JSON annotations use the original bounding boxes in the authoritative shared crop manifest.

| Input filename | Source JPEG | Cleaned split | Annotated PAI classes |
|---|---|---|---|
| HANOI_Detection_001_PAI3.png | 00021.jpg | validation | PAI 3 (1 lesion) |
| HANOI_Detection_002_PAI4.png | 00341.jpg | validation | PAI 4 (1 lesion) |
| HANOI_Detection_003_PAI4_PAI5.png | 00141.jpg | train | PAI 4, PAI 5 (2 lesions) |

The local `sample_manifest.csv` was updated with source split, original hash, image dimensions, class labels, annotation file paths and all four detector IDs. The private annotations, raw prediction JSON and twelve annotated images are kept in the ignored collection. The three inputs are appropriate for research demonstrations and all annotated PAI classes are represented.

## Verification

All four local checkpoints matched the recorded SHA-256 in the registry. Each model ran on each of the three images through the existing Streamlit upload and Run analysis flow using AppTest. All twelve combinations passed the following checks: no app errors/exceptions, returned image size and overlay dimensions equal the original image, positive-area original-coordinate boxes within image bounds, PAI grades restricted to the registered classes, confidence in [0, 1], displayed count equal to the returned count, and the displayed table grades, confidence and rounded coordinates equal to the backend values. Empty detection results showed the appropriate message.

Visual inspection of the YOLOv8n overlay revealed that the original fixed-size labels were too small when the full panorama was displayed at reduced size. The annotation renderer now scales the label font with image width and uses white text on a dark red background. The original box geometry and numeric results are retained. All twelve detections lists (including all box coordinates, scores and classes) matched exactly before and after the text-rendering change. Pillow 10.1 or later supports the scalable default font used here.

## Observed predictions

Raw counts are the actual unfiltered backend output counts. The confidence cutoff of 0.25 in the matching columns is used only for this descriptive comparison against manifest annotations, matching one prediction to one ground-truth box in descending confidence order with identical PAI class and IoU ≥ 0.50. It does not alter model inference, returned predictions or displayed tables. Low scores and overlapping detections account for the large raw counts from several models.

| Sample | Model | Raw boxes | At least 0.25 | Matched / missed / false positives | Matched IoUs | Streamlit check |
|---|---|---:|---:|---|---|---|
| 001 | YOLOv8n | 0 | 0 | 0 / 1 / 0 | — | PASS |
| 002 | YOLOv8n | 0 | 0 | 0 / 1 / 0 | — | PASS |
| 003 | YOLOv8n | 1 | 1 | 1 / 1 / 0 | 0.696 | PASS |
| 001 | RetinaNet | 31 | 1 | 0 / 1 / 1 | — | PASS |
| 002 | RetinaNet | 62 | 3 | 1 / 0 / 2 | 0.595 | PASS |
| 003 | RetinaNet | 50 | 10 | 2 / 0 / 8 | 0.771, 0.687 | PASS |
| 001 | SSDLite320 | 100 | 1 | 0 / 1 / 1 | — | PASS |
| 002 | SSDLite320 | 100 | 2 | 0 / 1 / 2 | — | PASS |
| 003 | SSDLite320 | 100 | 1 | 1 / 1 / 0 | 0.671 | PASS |
| 001 | FCOS | 95 | 2 | 1 / 0 / 1 | 0.747 | PASS |
| 002 | FCOS | 96 | 2 | 1 / 0 / 1 | 0.767 | PASS |
| 003 | FCOS | 100 | 6 | 2 / 0 / 4 | 0.728, 0.629 | PASS |

YOLOv8n returned PAI 5 on sample 003 at confidence 0.5346, with no detections on samples 001 and 002. The other three models returned all three PAI classes among their raw detections on each sample. The records in the ignored `verification/results.json` contain every predicted box and confidence. These three development samples provide a functional and descriptive check; no new held-out evaluation was run. Independent original-notebook prediction parity remains NOT TESTED.

## Environment and running the tests

CPU: Intel Core i9-13900H. Python 3.12, PyTorch 2.6.0+cpu, torchvision 0.21.0+cpu, Pillow 13.0.0, Streamlit 1.68.0. GPU NOT TESTED. The measured request times (including checkpoint loading on first use and overlay creation) ranged from approximately 1.0 to 11.7 seconds on this machine, with the test process using four PyTorch CPU threads. These are individual observations.

Playwright MCP was exposed but launching its browser failed because Chrome was missing at `/opt/google/chrome/chrome`. The app was verified through AppTest and direct visual inspection of generated PNGs. Browser rendering remains NOT TESTED.

The regression test is available with:

```bash
DENTAL_XRAY_ARTIFACT_ROOT=.venv/artifacts \
DENTAL_XRAY_HANOI_DETECTION_DIR=demo_samples/HANOI/Detection \
OMP_NUM_THREADS=4 \
./.venv/bin/python -m unittest discover -s tests -p 'test_streamlit_app.py' -v
```

The existing checkpoint-enabled UI suite can also receive `DENTAL_XRAY_DETECTION_RADIOGRAPH` separately from the LESIONS segmentation sample `DENTAL_XRAY_RADIOGRAPH`.

The complete available regression command was:

```bash
DENTAL_XRAY_ARTIFACT_ROOT=.venv/artifacts \
DENTAL_XRAY_RUN_STREAMLIT_CHECKPOINT_TESTS=1 \
DENTAL_XRAY_HANOI_CROP=demo_samples/HANOI/Classification/HANOI_Classification_001_PAI3.png \
DENTAL_XRAY_RADIOGRAPH=demo_samples/LESIONS/Segmentation/LESIONS_Segmentation_001_PeriapicalLesion.png \
DENTAL_XRAY_DETECTION_RADIOGRAPH=demo_samples/HANOI/Detection/HANOI_Detection_003_PAI4_PAI5.png \
DENTAL_XRAY_HANOI_DETECTION_DIR=demo_samples/HANOI/Detection \
YOLO_CONFIG_DIR=/tmp/Ultralytics OMP_NUM_THREADS=4 \
./.venv/bin/python -m unittest discover -s tests -v
```

**Result:** 23 tests discovered, 18 passed, 5 skipped, zero failures (70.309 seconds). All 12 Streamlit test methods passed, including the new all-detector test (12 real model/sample subtests), classification, E3, R3, comparison, segmentation and invalid-file handling. The five skipped methods are separate opt-in backend suites requiring their own reference configuration.
