# Detection count investigation

The Streamlit application displayed evaluation candidates from RetinaNet, SSDLite320 and FCOS as reportable detections. YOLOv8n already applied its default confidence threshold of 0.25. This inconsistent reporting caused zero YOLO detections alongside up to 100 boxes from the other detectors.

The original SSDLite and FCOS source files in the audited code cache both define `CONFIDENCE = 0.25` and apply `prediction["scores"] >= CONFIDENCE` in `filter_predictions` before reporting/visualization. Their model constructors deliberately use `score_thresh=0.001` and `detections_per_img=100` to retain evaluation candidates. The original RetinaNet notebook defines `SCORE_THRESHOLD = 0.25` and applies it to report predictions as well. The original comparison report documents the shared 0.25 operating point.

The inference service now applies the source reporting filter before returning the detections and constructing the annotated image. Both Analyze and Compare Models show the threshold. The model architectures, NMS, preprocessing, class decoding and checkpoints retain their original configuration. No threshold was tuned to these examples.

| Model | Image 001 before → after | Image 002 before → after | Image 003 before → after |
|---|---|---|---|
| YOLOv8n | 0 → 0 | 0 → 0 | 1 → 1 |
| RetinaNet | 31 → 1 | 62 → 3 | 50 → 10 |
| SSDLite320 | 100 → 1 | 100 → 2 | 100 → 1 |
| FCOS | 95 → 2 | 96 → 2 | 100 → 6 |

Images 001 and 002 are HANOI validation examples labelled PAI 3 and PAI 4. Image 003 is a training example labelled PAI 4 and PAI 5. The previously saved and newly returned retained box coordinates, class labels and confidence values are compared exactly in the real-checkpoint verification. Original raw candidates remain available through the internal adapter for investigation; the public API uses the reporting operating point.

YOLO's empty results on the first two images are real misses at confidence 0.25. SSDLite and RetinaNet still make false positives and misses, as documented in the existing HANOI sample report. A filtered box count alone does not establish prediction accuracy. Independent full original-notebook parity remains unverified.

Private per-image results and overlays are saved under ignored `samples/demo_sample_records/detection_threshold_fix/`. The existing source reporting rule, rather than a sample-dependent choice, determines the displayed threshold.

Verification passed for all twelve real CPU inference/AppTest combinations. Each retained prediction matched the previously saved filtered coordinates, class and score exactly. The default regression suite passed 15 tests with 12 optional checkpoint methods skipped (27 discovered). Two live Chromium uploads also passed for FCOS and YOLO on sample 001, including visible threshold captions and empty-result handling. Streamlit was restarted and returned a healthy response on port 8501.
