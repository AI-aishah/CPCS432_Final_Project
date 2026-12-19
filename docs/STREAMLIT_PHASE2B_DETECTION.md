# Phase 2B — Detection Sample Extraction and Output Validation

**Follow-up (2026-12-19):** The extraction blocker has been resolved using a cached RAR prefix and libarchive. Three development radiographs covering PAI 3, 4 and 5 were extracted and all four detectors passed Streamlit output checks. See [HANOI detection demo samples and Streamlit verification](STREAMLIT_HANOI_DETECTION_SAMPLES.md) for the current results.

**Date:** 2026-12-15
**Outcome:** blocked before sample extraction and model-output validation because the only HANOI full-radiograph source is an 849 MB outer ZIP containing a large nested RAR that the available local extractor cannot open. No HANOI detection sample, annotation file, or prediction was created. No demo recording was made.

## Local and Drive source audit

- Searched the repository, artifact cache, `/home/jana/CPCS432`, and the existing demo sample collection for HANOI source radiographs, XML annotations, COCO/detection manifests, and cached detection images. No full HANOI radiographs or source XML files were present locally. The existing HANOI images are classification crops; the two full radiographs are from LESIONS and are not compatible HANOI examples.
- The Assignment Resources Drive folder and its HANOI dataset location were accessible. Its detection source is `HANOI dataset.zip` (Drive file ID `1SneDqntO76QmWwXBI9tznZyOzJJW8hji`, 848,986,568 bytes). Small HTTP range requests successfully read the ZIP central directory, confirming that the outer ZIP can be queried without downloading it in full.
- The outer ZIP contains only a 6,352,965-byte `HANOI dataset/Image Annots.rar` and an 843,554,087-byte `HANOI dataset/Original JPG Images.rar` (compressed size 843,658,164 bytes). The annotations-only RAR was selectively read from the outer ZIP. The available 7-Zip 25.01 reports `Cannot open the file as archive` for it. The large image RAR is not locally available, and extracting individual members from it cannot be performed with the available toolchain without first retrieving that 844 MB nested archive. The full image archive was not downloaded.

The targeted extraction route was therefore investigated but could not be completed safely with the available archive support. No existing report image or classification crop was repurposed as a radiograph.

## Candidate provenance from shared split manifests

The shared `hanoi_image_splits.csv` and `hanoi_crop_splits.csv` manifests are accessible and were queried directly. They identify suitable candidates and original PAI box rows:

| Candidate source image | Authoritative image split | Source annotation path | Boxes in crop manifest |
|---|---|---|---|
| `00021.jpg` | validation | `HANOI dataset/Image Annots/00021.xml` | 1: PAI 3 |
| `00031.jpg` | train | `HANOI dataset/Image Annots/00031.xml` | 2: PAI 4 and PAI 3 |

The corresponding source paths are `HANOI dataset/Original JPG Images/00021.jpg` and `HANOI dataset/Original JPG Images/00031.jpg`. The image manifest records both dimensions as 2473×1252 and provides source image hashes. The crop manifest records the original-image boxes and corresponding PAI labels. These are promising eligible candidates, but without extracting and pixel-validating their original radiographs/XML they are **not marked as selected, verified samples**, and the manifest was not altered.

The original XML annotations are inside the nested annotations RAR, which the available extractor could not open. The shared crop manifest does independently record each candidate's original box coordinates and class, but it is not a substitute for extracting the requested original XML artifacts.

## Detector registry, checkpoint, and source audit

All four registry checkpoints are present locally under `.venv/artifacts` and their full-file hashes match `dental_xray/models.json`:

| Model ID | Checkpoint bytes | SHA-256 verified | Registry preprocessing summary |
|---|---:|---|---|
| `a2_yolov8n` | 6,274,602 | PASS | Ultralytics, 1024 Letterbox |
| `a2_retinanet` | 386,472,186 | PASS | centered gray Letterbox at 1024 |
| `a2_ssdlite320` | 9,247,575 | PASS | centered black Letterbox at 320 |
| `a2_fcos` | 128,808,779 | PASS | centered black Letterbox at 640 |

The model registry, unified detector adapter, and original assignment notebooks were inspected from Drive. The source notebooks confirm original-image Pascal VOC box coordinates and PAI 3/4/5 labels; RetinaNet uses 1024×1024 gray padding, SSDLite uses internal aspect-preserving black Letterbox at 320, and FCOS uses aspect-preserving black Letterbox at 640. YOLOv8n uses its 1024 training/inference Letterbox path. These source details agree with the registry/backend configuration at the inspected configuration level.

Checkpoint hashes and configuration inspection establish artifact identity, not prediction correctness. Since compatible full radiographs could not be extracted, this phase did **not** load/run the models on the two candidate images and did not compare unified predictions with notebook inference.

## Required validation status

| Validation item | Status | Reason |
|---|---|---|
| Two extracted HANOI train/validation images | NOT TESTED / BLOCKED | Source images are nested in the unavailable 844 MB image RAR. |
| Original annotation XML extracted and verified | NOT TESTED / BLOCKED | The 6.35 MB annotation RAR could be read from the outer ZIP but not opened by installed 7-Zip. |
| Each detector runs on both compatible images | NOT TESTED | No compatible full radiograph is locally available. Existing LESIONS images and HANOI lesion crops are incompatible substitutes. |
| Predicted classes, scores, original-coordinate boxes | NOT TESTED | No valid input was available in this phase. |
| Original notebook output parity | NOT TESTED | No same-image predictions can be computed without the source radiographs. |
| Detection quality, matching, IoU, misses, false positives | NOT TESTED | No verified image/XML pairs were extracted. No metrics are inferred. |
| Streamlit detector output alignment on compatible HANOI images | NOT TESTED | No compatible image. Prior generic AppTest is not counted as output validation. |
| Checkpoint identity | PASS | All four local checkpoint hashes match the registry. |

There is no detection output-validation matrix with fabricated/empty predictions. The annotated visualizations and bbox-IoU evaluation were not generated.

| Manifest candidate / split | Model | Checkpoint identity | Inference on candidate | Original parity | GT matching / box IoU | Streamlit alignment |
|---|---|---|---|---|---|---|
| `00021.jpg` / validation | YOLOv8n | PASS | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED |
| `00021.jpg` / validation | RetinaNet | PASS | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED |
| `00021.jpg` / validation | SSDLite320 | PASS | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED |
| `00021.jpg` / validation | FCOS | PASS | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED |
| `00031.jpg` / train | YOLOv8n | PASS | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED |
| `00031.jpg` / train | RetinaNet | PASS | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED |
| `00031.jpg` / train | SSDLite320 | PASS | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED |
| `00031.jpg` / train | FCOS | PASS | NOT TESTED | NOT TESTED | NOT TESTED | NOT TESTED |

## Minimal unblock

Provide the two original image files `00021.jpg`, `00031.jpg` and their corresponding `00021.xml`, `00031.xml` from the HANOI cleaned V2 **train/validation** source (or provide a functioning RAR extraction utility/password if the archive is protected). The source split manifests already give image hashes, dimensions, and candidate object labels/boxes for cross-checking. Place these files in a local restricted directory, not Git. Once available, extract lossless PNG demo copies, validate source hashes and XML-manifest box equivalence, then run all four detectors and perform original inference parity and IoU matching.

No application/backend code was changed, no model thresholds were changed, and no held-out evaluation data was used.
