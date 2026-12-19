# Unified Python Program — Implementation Status

Updated 2026-12-14. This final implementation extends the saved work at commit `5c43e82` and completes the remaining unified-program integrations and verification.

## Completed

- Integrated all 37 registered configurations with original saved artifacts: 18 classical A1 pipelines, six A1 CNNs, three A2 classifiers, four detectors, three segmenters, E2, E3 and R3.
- Implemented modular model adapters, explicit external artifact resolution, registry metadata/status, lazy loading with a four-model LRU limit, a unified classification/detection/segmentation API, compatible comparison, original-resolution detection mapping, segmentation masks/overlays, and detector annotations.
- E2 uses equal soft voting. E3 uses MobileNetV2 0.15, ResNet50 0.45, EfficientNet-B0 0.40. R3 uses the original 4,608-D deep features in EfficientNet/MobileNet/ResNet order, 10-bin LBP, frozen saved normalization and ordinal head; no GLCM.
- Added API docs, artifact setup, Streamlit backend call example, optional dependency files, automated contract and all-model tests, machine-readable registry/verification records, performance measurement utility, and research-paper implementation summary.
- Recorded cold checkpoint-load, cold request, warm request and isolated CNN preprocessing observations in [PERFORMANCE_REPORT.md](PERFORMANCE_REPORT.md). Measurements cover three A1 classifier families, all A2 classification/detection/segmentation configurations, E2/E3 and R3.
- The repository root is the software project. `02_Unified_Program/` remains only the Google Drive handoff folder.

## Asset audit

The Assignment Resources and Final Project Drive sources were inspected in the earlier audit. Required checkpoints and helper artifacts for all 37 entries were retrieved into the ignored local artifact cache and successfully exercised. This includes the large HOG KNN, RetinaNet and FCN checkpoints. No dataset, model weights, or patient sample was added to Git. The audit report is already in the Drive destination.

## Real checkpoint verification

The opt-in all-model suite tested all 37 configurations using CPU and audited development crops/radiographs. The final combined backend/UI test run: **20 tests discovered; 19 passed; 1 skipped**. The single skip is the older opt-in CNN test because the newer all-model suite already exercises those final CNNs and adds R3 parity. The integration suite itself passed all registered models, final CNN/R3 parity, E2/E3 numerical consistency, compatible classification/detection/segmentation comparisons, panorama-as-crop rejection, output mapping, bounding-box bounds, original-size mask/overlay, and repeated inference.

- Assignment 1: all 24 classical and CNN configurations passed. HANOI SVMs return native decision scores because their saved models do not support probability estimation.
- Assignment 2 classifiers: MobileNetV2, ResNet50 and EfficientNet-B0 passed saved pooled-feature/probability parity checks.
- Detection: YOLOv8n, RetinaNet, SSDLite320 and FCOS loaded and produced inference outputs on a 1024×512 development radiograph. Box coordinates were validated against original image bounds. RetinaNet inverse mapping was fixed and retested.
- Segmentation: U-Net ResNet18, FCN-ResNet50 and DeepLabV3-MobileNetV3-Large returned binary masks and overlays at the radiograph’s original dimensions.
- E2/E3: both executed all three final classifiers and passed direct equal/weighted voting calculations. The audited resources did not provide a standalone saved E2/E3 output reference.
- R3: saved output parity passed on its matched development crop; probability max absolute delta `1.17e-9`, gate max absolute delta `4.92e-11`.
- CPU: PASS. GPU: NOT TESTED; no CUDA execution was available for this verification.

Exact test command and complete 37-row status matrix: [VERIFICATION_REPORT.md](VERIFICATION_REPORT.md). Structured verification data: `dental_xray/verification.json`.

## Runtime and limitations

The verification environment was Python 3.12.13, PyTorch 2.6.0+cpu, torchvision 0.21.0+cpu, NumPy 2.1.3, Pillow 13.0.0, scikit-learn 1.6.1, TensorFlow 2.19.1 and Ultralytics 8.4.0. The R3 source/runtime specification pins Python 3.12.14 and NumPy 2.2.6, so the local patch/minor runtime differs. Final CNN and R3 saved-reference parity passed under this environment. A1 Joblib artifacts were saved under scikit-learn 1.9.1; 1.6.1 emitted compatibility warnings. Direct execution of original fitted steps worked without editing checkpoints. The checked-in dependency spec now pins scikit-learn 1.9.1 for setup.

GPU behavior is unverified. Timing data is a single-sample operational observation, not a benchmark. Segmentation thresholds and preprocessing reuse the audited implementations but there was no independent saved mask reference for numeric parity. The package is research software and has not been clinically validated.

## Running

Set `DENTAL_XRAY_ARTIFACT_ROOT` to the external artifact tree, install `requirements.txt` and optional `requirements-a1.txt` / `requirements-detection.txt` for those model families. Run from repository root:

```bash
python -m unittest discover -s tests -v
```

The Streamlit application should create and cache one `InferenceService`, populate the selection menu with `service.list_models()`, then call:

```python
result = service.analyze(image, selected_model_id, input_kind="lesion_crop")
```

For a full radiograph use a detector/segmenter and `input_kind="radiograph"`. Module-level functions are also exported: `list_models()`, `get_model_info(model_id)`, `analyze(image, model_id, **options)`, and `compare_models(image, model_ids, **options)`. See [docs/API.md](docs/API.md).

## Final validation and delivery

- Final combined opt-in test: `20` tests, `19` passed, `1` optional legacy checkpoint parity test skipped; all 37 backend configurations and all 11 Streamlit UI tests passed.
- `git diff --check`: passed.
- `python -m compileall -q dental_xray tests examples scripts`: passed.
- Default test suite: 20 discovered, 9 passed, 11 skipped (artifact-dependent backend/UI methods and the optional legacy CNN test).
- GPU: not tested (CUDA unavailable).
- Google Drive destination confirmed as the existing `02_Unified_Program/` child of the Final Project folder. The 45 KB source/documentation bundle was uploaded and verified by Drive metadata at [CPCS432_Unified_Program_Deliverables.zip](https://drive.google.com/file/d/1vLKuSjOeZsRqAhMPnEi5mVzwk_G5bnUT/view?usp=drivesdk). The bundle excludes checkpoints, datasets, development samples and caches.
- `IMPLEMENTATION_STATUS.md` is also uploaded and verified in the same Drive destination. No checkpoints, datasets, samples, credentials or caches are intended for the Git commit.

## Streamlit application implementation

- Added root `streamlit_app.py`, light-only theme configuration, and `requirements-app.txt`.
- Added Analyze, Compare Models, and searchable Model Library sections backed by the existing 37-entry registry and inference APIs. Classification choices are grouped by dataset/input/class contract. Compare selections use compatible registry groups, and the backend performs a second compatibility validation.
- The frontend caches one `InferenceService`, retains the backend’s lazy model loading/LRU behavior, and runs only on explicit button clicks. Missing local artifacts disable inference and are reported clearly. Ensemble and R3 availability also depends on their registered base-model files. Result renderers consume the documented classification, detection PNG/box, and segmentation mask/overlay schemas.
- UI verification with Streamlit 1.68.0 `AppTest`: eleven tests passed, including real uploaded-image inference through MobileNetV2, compatible MobileNetV2/ResNet50 comparison, E3 member/voting display, R3 gate display, YOLOv8n detection rendering, and U-Net segmentation rendering. Light theme, page navigation, task-specific filters, availability state, invalid upload handling, and model library all rendered without app exceptions.
- Combined backend/UI run: 17 tests, 16 passed, 1 skipped (the redundant optional CNN parity test). The backend all-model loop exercised all 37 checkpoints; real UI tests exercised classification, comparison, detection, and segmentation. The default no-checkpoint run reports 17 tests, 8 passed and 9 expected artifact-dependent tests skipped.
- Exact commands: `streamlit run streamlit_app.py`; UI tests: `python -m unittest discover -s tests -p 'test_streamlit_app.py' -v`. Real UI checkpoint test environment is described in `docs/STREAMLIT_APP.md`.
- The app remains a research interface; it makes no clinical accuracy claims. Backend GPU verification remains NOT TESTED.

## Streamlit Phase 2B — detector output validation

- **Blocked before inference** because no full HANOI radiograph/XML pair is locally available. Drive's 848,986,568-byte outer HANOI ZIP is range-readable, but contains a 843,554,087-byte nested image RAR. The smaller annotations RAR was selectively retrieved from the outer ZIP but cannot be opened with the available 7-Zip 25.01 (`Cannot open the file as archive`). The image RAR was not downloaded.
- The shared split manifests identify eligible candidates `00021.jpg` (validation, one PAI 3 box) and `00031.jpg` (train, PAI 4 and PAI 3 boxes), dimensions 2473×1252. No images/annotation files were extracted or appended to the external demo manifest because the original files could not be verified.
- All four detector checkpoint hashes match the registry. The original notebooks and configured preprocessing were reviewed, but actual per-image outputs, original inference parity, bbox matching/IoU, and compatible Streamlit display checks are NOT TESTED pending source image/XML files.
- Detailed investigation and minimum unblock are documented in [STREAMLIT_PHASE2B_DETECTION.md](docs/STREAMLIT_PHASE2B_DETECTION.md). No implementation code or checkpoints were changed in this phase.

## HANOI detection demo follow-up — 2026-12-19

- Resolved the extraction blocker with libarchive and the existing cached RAR prefix. Three original 2473×1252 HANOI development radiographs, their manifest-derived annotations, and twelve prediction overlays are available in the local ignored `demo_samples/HANOI/Detection/` collection. All three source JPEG hashes and PNG decoded pixel equality were verified; samples cover annotated PAI 3, PAI 4 and PAI 5. No held-out data was selected.
- Four original checkpoint hashes verified. All 12 detector/sample combinations passed CPU inference and Streamlit AppTest count, table, class, confidence and original-coordinate checks. Scaled high-contrast overlay text fixed the illegible labels on the original-resolution radiographs. All predicted boxes, scores and classes are exactly unchanged across 12 runs before/after the rendering fix.
- Checkpoint-enabled UI and default contract regression suite: 23 tests discovered, 18 passed, 5 opt-in backend tests skipped, no failures. Browser verification NOT TESTED because Playwright MCP was missing its required Chrome installation. GPU NOT TESTED.
- Exact test command, hardware, timing, matching policy and descriptive per-sample results are documented in [STREAMLIT_HANOI_DETECTION_SAMPLES.md](docs/STREAMLIT_HANOI_DETECTION_SAMPLES.md). Independent original-notebook parity and independent XML retrieval remain NOT TESTED.

## Live browser verification — 2026-12-19

- Playwright MCP could not launch its configured Chrome, but the local Playwright package and a headless Chromium shell installed in `/tmp/cpcs-playwright-browser` accessed the actual running app at localhost:8501.
- Uploaded all twelve renamed development images through the browser. Real inference and result image rendering passed for 18 model/image combinations: seven classification images (E3, Jana CNN and Luluah HOG ANN), R3 on the PAI 5 crop, all four detectors (FCOS on all three HANOI panoramas), and all three segmenters (U-Net on both LESIONS panoramas). Browser results confirm the previously observed DENTEX4 periapical lesion example is classified as Caries and some detector overlays are crowded by native low-confidence predictions.
- The browser check verifies live upload, model selection, explicit analysis, displayed predictions, and decoded output images. The earlier AppTest checks provide the exact numeric table/backend comparison. Private screenshots and browser text/results are saved in the ignored `samples/demo_sample_records/browser_verification/` directory. No inference or model configuration changes were made in this check.

## Segmentation demo replacement and pixel scores — 2026-12-19


- Replaced only `LESIONS_Segmentation_001_PeriapicalLesion.png` with original LESIONS validation image `044_jpg.rf.cbc49742b505c7c73aca1a741eb68442.jpg` (1024×512). The validation mask manifest identifies 2,368 annotated lesion pixels. The image is the first candidate from a list ordered by annotated lesion area and meets the demonstration criterion of a nonempty predicted mask with positive annotated overlap for all three models. The prior two-image audit inputs and manifest are archived locally at `samples/demo_sample_records/historical_segmentation/`; sample 002 remains unchanged.
- The replacement gives U-Net 2,336 predicted lesion pixels, IoU 0.6681, Dice 0.8010; FCN 1,964 pixels, IoU 0.1775, Dice 0.3015; DeepLabV3 1,514 pixels, IoU 0.3640, Dice 0.5337. These are descriptive results on a demo-selected validation sample. The original checkpoints and threshold remain at their saved settings.
- Added native sigmoid mean over predicted lesion pixels, peak pixel probability, predicted lesion area fraction and count to the segmentation output schema. The Analyze and Compare Models views display these values; empty masks show N/A for mean and zero area. Neither mean nor peak is a calibrated diagnostic confidence. The original segmentation masks and thresholds are preserved.
- CPU real-checkpoint AppTest verification on both current samples and all three models passed (six analyses, plus U-Net/FCN comparison). The replacement mean probability values are 97.1%, 93.9%, 95.7%, respectively. On sample 002, U-Net and DeepLab mean probabilities are 94.7% and 92.4%; FCN returns zero foreground pixels, N/A mean, 4.1% peak. Synthetic metric tests passed (2/2).
- Default test discovery: 25 tests, 13 passed, 12 optional checkpoint tests skipped, zero failures. The updated FCN UI also passed two real live Chromium uploads and displayed 93.9% / 0.37% mean probability / area for sample 001, and N/A / 0.00% for sample 002. Private evidence is preserved in `samples/demo_sample_records/LESIONS/Segmentation/verification/`. Local Streamlit restarted in a detached process on port 8501.

## Detection reporting correction — 2026-12-19


- Confirmed missing original 0.25 report filter in the unified detection service. Original RetinaNet notebook `SCORE_THRESHOLD` and SSDLite/FCOS `CONFIDENCE` are all 0.25. Evaluation candidate thresholds and 100-box caps account for the crowded overlays; YOLO already filters at 0.25.
- Restored the fixed source reporting filter before API return and overlay creation. Added API threshold/candidate-count metadata and a visible threshold caption in Analyze/Compare. All 12 real CPU model/sample AppTest runs passed; retained boxes, classes and scores match the previously saved raw predictions filtered at 0.25 exactly.
- Counts on images 001/002/003 respectively: YOLO 0/0/1, RetinaNet 1/3/10, SSDLite 1/2/1, FCOS 2/2/6. YOLO misses on 001/002 persist at the source threshold. New regression tests protect the threshold boundary and empty overlays. Default suite passed 15 tests, skipped 12 optional checkpoint methods, zero failures (27 total). Details in `docs/DETECTION_THRESHOLD_INVESTIGATION.md`; private outputs under `samples/demo_sample_records/detection_threshold_fix/`. Streamlit restarted on port 8501 and health checked.

## Detection image quality cards — 2026-12-19

- Added optional external-reference image matching and per-image detection precision, recall, F1, mean matched-box IoU, annotated/matched/missed counts and false positives. The private demo annotation JSON files include hashes of exact decoded RGB pixels and image dimensions. Unmatched uploads display the annotation requirement. The matching rule uses descending confidence, identical PAI class and one-to-one IoU ≥ 0.50 on the returned 0.25-threshold detections.
- Added cards in Analyze and compact metrics in Compare Models. Values describe each selected development image. Empty predictions show N/A precision and matched IoU, zero recall and F1 when lesions are annotated. The annotation source remains the original shared HANOI crop manifest.
- Three new unit regressions passed (wrong-class/duplicate matches, empty predictions, and differing image pixels). All 12 real-checkpoint AppTest model/image checks passed, including exact metric display values and agreement with saved ground-truth matching counts. Private metric results are in `samples/demo_sample_records/detection_quality_verification/results.json`. API documentation includes the optional `DENTAL_XRAY_REFERENCE_ROOT` path.

## Segmentation ground-truth quality display — 2026-12-19

- Replaced the Analyze and Compare segmentation probability/area cards with Dice and lesion IoU computed on every result against the exact uploaded demo image's saved original validation mask. The two private masks and original PNG SHA-256 values were verified against the original semantic-mask manifest. Only the lesion foreground is used; image pixel hashes and native dimensions prevent accidental annotation matching or resizing.
- The current image 001 yields Dice/IoU of 80.1%/66.8% for U-Net, 30.1%/17.7% for FCN, 53.4%/36.4% for DeepLab. Image 002 yields 61.3%/44.2%, 0%/0%, 55.3%/38.2%, respectively. These are per-image development quality measurements calculated from the actual predicted mask, rather than stored metric constants.
- All six real-checkpoint AppTest analyses and a two-model comparison passed with exact metric display checks. Three unit checks passed for partial overlap, empty masks and mismatched dimensions. References are private under `samples/demo_sample_records/LESIONS/Segmentation/ground_truth/`; unknown uploads show the ground-truth requirement. Server restarted and health verified on port 8501.

## Classification ground-truth comparison — 2026-12-19

- Added exact image-pixel and model label-space matching for the seven classification demo crops, with references kept in the private `samples/demo_sample_records/classification/` directory. DENTEX-4 complete disease sets were checked against the original cropped validation manifest. HANOI and DENTEX-3 references use their previously verified development manifest labels.
- Analyze and Compare display annotated labels and Correct/Incorrect based on exact decoded class/label-set agreement. Multilabel cases additionally show per-crop label F1 and missed/extra labels. Dataset accuracy is not inferred from a single image. Unknown images display the ground-truth requirement.
- Seven real-checkpoint AppTest image checks and an E2/E3 comparison passed. E3 matched all three HANOI labels; DENTEX-3 HOG ANN matched Caries and Impacted; DENTEX-4 CNN matched the Impacted crop and correctly displayed Incorrect for the annotated Periapical Lesion crop predicted as Caries. Three unit regressions passed for multiclass agreement, partial multilabel agreement and empty predictions. Private results are in `samples/demo_sample_records/classification_verified_quality.json`. Streamlit restarted and health checked on port 8501.

## Publication cleanup — 2026-12-19

- Rewrote the README as a concise setup and usage guide and added the development sample folder tree. The sample collection remains local and excluded from Git because redistribution permission has not been established; private annotations and generated outputs remain under ignored `samples/`.
- Replaced the generic Python ignore template with focused project rules, removed empty generated detector-run folders, and replaced local machine paths in the Phase 1 report with repository-relative descriptions.
- Verified all 12 local demo PNGs open. Default command `.venv/bin/python -m unittest discover -s tests -v`: 36 tests discovered, 24 passed, 12 skipped because external checkpoint or sample paths were not configured for this run; no failures. `git diff --check` passed.
- Public commit/push excludes datasets, checkpoints, demo images, annotation references, generated predictions, caches, and credentials.
