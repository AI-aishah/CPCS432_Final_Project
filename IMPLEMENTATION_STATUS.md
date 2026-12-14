# Unified Python Program implementation status

Updated 2026-12-14. This is an interim handoff. Implementation is incomplete and is not ready for web application integration.

## Completed

- Confirmed repository root and clean initial status. Work is being kept at repository root, not in a local `02_Unified_Program/` directory.
- Completed a read-only audit of Assignment Resources and Final Project Drive. The detailed audit was saved to the existing Drive destination as [Unified Program Asset Audit](https://drive.google.com/open?id=1s03-YRrpwU6HoplWvHLaZyaUXqUPgtUy).
- Added an initial 37-entry model metadata registry at `dental_xray/models.json`.
- Added partial adapters for A1 feature classifiers/CNNs, final pretrained CNNs, segmentation, feature extraction, original CNN/UNet definitions, and detector geometry.
- Extracted small representative development crops and saved reference outputs to a local ignored environment for attempted checks.
- Ran `python3 -m compileall -q dental_xray`. It completed without syntax errors for files present at that point. This does not establish model loading or inference.

## Asset audit findings

- Drive audit located artifacts for all 37 specified configurations: 18 A1 classical pipelines, six A1 CNNs, three Assignment 2 classifiers, four detectors, three segmenters, E2, E3 and R3.
- SHA-256 matched the three final CNN checkpoints, ResNet50 ImageNet base, R3 checkpoint and R3 frozen normalization against saved records.
- Three large files exceeded the connector's 256 MiB direct-download ceiling. Authenticated ranged retrieval obtained them for temporary local testing. They remain excluded from Git.
- R3 source pins Python 3.12.14, NumPy 2.2.6 and PyTorch 2.6.0+cpu. A local Python 3.12.13 CPU virtual environment was created. A second installation changed NumPy to 2.1.3 while adding TensorFlow and Ultralytics, so the environment no longer matches the R3 pins.

## Implemented versus tested

The registry names all configurations. Adapters are only partial implementation, and no model configuration has passed a documented end-to-end test in this repository.

- Implemented partially, without actual prediction verification: A1 classical/CNN adapter, final CNN adapter, segmentation adapter, feature functions and geometry transform.
- Not implemented: centralized registry runtime/API, lazy loader/model manager, detection predictor adapters, E2/E3/R3 inference wiring, compatible-model comparison, unified `analyze` entry point, visualizations for detections, full result schemas, CLI/example, README/setup, dependency specifications and automated functional tests.
- Verified real inference configurations: none yet.

## Tests and actual results

| Check | Actual result |
|---|---|
| `python3 -m compileall -q dental_xray` | Passed at the time run. |
| Loaded available A1 Joblib models into Python 3.12.13 | Deserialization completed for the listed files. Several emitted scikit-learn 1.9.1 compatibility warnings. No feature extraction or prediction was run. |
| Downloaded available Drive artifacts | SHA-256 verification passed for downloaded files. HOG KNN (293,207,956 bytes), Jana detector checkpoint (386,472,186 bytes), and Jana segmentation checkpoint (527,945,437 bytes) exceed the connector limit and still require a separate download method. |
| Model forward, output mappings, image geometry, E2/E3/R3 parity, CPU/GPU, timing | Not run. |
| Environment install | CPU PyTorch/torchvision installed. TensorFlow CPU and Ultralytics were then installed, changing NumPy from 2.2.6 to 2.1.3. GPU availability is unverified. |

## Known errors and blockers

- No real checkpoint inference has passed. Do not present the partial adapters as a functioning unified program.
- A1 DENTEX checkpoint label/config contracts need inspection. The current generic adapter assumes a class mapping that may not match saved metadata.
- HANOI ORB preprocessing and A1/Luluah feature implementations need parity checks against their original sources and development data.
- The A1 DENTEX validation crop is not an appropriate substitute for a development training crop. Retrieve a representative training crop from the original Drive archive.
- HOG KNN and Jana detection/segmentation checkpoint files were not downloaded due to connector size limits.
- A2 detection and segmentation loaders are unfinished. Checkpoint keys, transforms, class indices and output geometry must be verified from their original notebooks before implementation.
- The extracted FCOS transform and generic segmentation input assumptions are untested. In particular, do not assume all segmentation inputs must have 1024×512 dimensions without checking each training protocol.
- Final CNN loader needs a parity test against saved three-crop smoke references. R3 requires the complete original refinement/inputs/normalization implementation and development embeddings. Only partial source assets were staged.
- Existing `.venv/` and `.venv/artifacts/` are local, untracked test environment and downloaded model data. They must not be committed.

## Exact next steps

1. Check repository status and inspect all adapter files before proceeding.
2. Add ignore rules for local `.venv/`, `.venv/artifacts/`, and sample files if needed. Keep external model files outside source control.
3. Restore a clean Python 3.12.14 environment with R3's exact pinned versions. Install the minimum additional dependencies in a separate environment if Keras/Ultralytics conflict.
4. Create registry asset resolution from explicit local artifact root, validate hashes and mark missing files as unavailable.
5. Finish and test A1 adapters using actual crops and label mappings. Confirm calibrated probability outputs only where native models support them.
6. Implement and test final CNN loaders against saved smoke outputs, then implement E2/E3 and R3 parity against saved references.
7. Implement each detector and segmentation loader from the original checkpoint structures and source transforms. Add synthetic inverse-box tests and development-image inference.
8. Add the unified API, lazy model cache, compatible comparisons, serialization schemas, visualization utilities, and invalid-input handling.
9. Run actual checkpoint inference on CPU, GPU only if available, record hardware and latency, then run output, label, geometry and parity tests. Do not run held-out evaluation.
10. Add README, requirements/environment files, API docs, examples, verification report and implementation summary.
11. Review staged files to exclude all datasets, checkpoint files, virtual environments and temporary outputs. Commit the verified implementation locally, then export the deliverables to the existing Drive folder.

## Continuation update — 2026-12-14

### Additional implementation

- Added `dental_xray/registry.py` for registry listing, explicit artifact-root resolution, and missing-file errors.
- Added a lazy `InferenceService` in `dental_xray/inference.py`, with classification dispatch, explicit image-kind validation and compatible-label comparison checks.
- Added E2 and E3 soft voting using the approved final weights. Added the detector constructor module for RetinaNet, SSDLite and FCOS. These detector loaders have not passed checkpoint load or prediction checks. YOLOv8 inference is still not wired.
- Added README, `requirements.txt`, registry contract tests and an opt-in final-CNN smoke test.

### Actual model tests

The following three final classifiers loaded their real external checkpoints and ran CPU inference on the audited PAI 3 HANOI development crop:

- MobileNetV2: pooled shape `[1, 1280]`; maximum absolute difference against saved reference pooled features `4.17e-6`, probabilities `9.83e-9`.
- ResNet50: loaded ImageNet1K V2 base plus final checkpoint; pooled shape `[1, 2048]`; maximum absolute difference `4.35e-6`, probabilities `1.87e-8`.
- EfficientNet-B0: pooled shape `[1, 1280]`; maximum absolute difference `1.37e-5`, probabilities `8.01e-9`.

E2 and E3 both ran from the three real classifiers, returned normalized probabilities, and used the requested weight vectors. One observed CPU run measured E2 at 4392 ms and E3 at 352 ms. These are single-run measurements in this container with cold E2 model loading and warm subsequent inference, so they are not comparable latency benchmarks.

`PYTHONPATH=. .venv/bin/python -m unittest discover -s tests -v` passed 3 contract tests and skipped the opt-in checkpoint test. Re-running with `DENTAL_XRAY_RUN_MODEL_TESTS=1`, artifact root and smoke sample/reference environment variables passed all 4 tests. `python3 -m compileall -q dental_xray tests` passed. Wrong input type and incompatible comparison requests were rejected as expected.

### Corrected artifact status and remaining scope

The earlier statement that three large checkpoints remained undownloaded was stale. Authenticated Drive retrieval successfully staged the >256 MiB Jana RetinaNet and FCN checkpoints and the HOG KNN checkpoint in the ignored local artifact cache. They were not committed. All staged artifacts remain external to Git.

Real inference coverage remains limited to the three final CNNs and E2/E3. A1 models, all detectors, all segmenters and R3 remain unverified. GPU availability and GPU inference remain untested. The current service only exposes classification prediction. Segmentation class construction exists but its input protocol is hard-coded and unverified. The detector constructors do not yet load audited checkpoints. R3 cannot run until the locked dependency set and original helper sources/data path are restored. The current local Python is 3.12.13 with NumPy 2.1.3, while the audited R3 source requires Python 3.12.14 and NumPy 2.2.6.

### Continue from here

1. Reconcile registry asset rows with helper artifacts such as the DENTEX ANN scalers and A1 ORB vocabulary. Add SHA-256 validation during runtime resolution.
2. Test A1 HANOI and DENTEX checkpoints on correct development crops. Fix estimator-specific scaling and label decoding based on stored checkpoint metadata.
3. Reconstruct detection models from their exact notebook implementations, load each actual checkpoint, and verify original-image boxes with synthetic coordinate round trips and development radiographs.
4. Load each segmentation checkpoint using its original architecture and preprocessing. Verify dimensions and thresholded masks on development radiographs.
5. Restore exact R3 dependencies and original helper modules, then verify head outputs against the saved R3 development reference.
6. Add full `analyze` dispatch for classification, detection, segmentation and R3, plus model comparisons for compatible groups and output serialization.
7. Expand functional tests and record repeatable warm/cold latencies and hardware. Then finish API docs, examples, implementation summary and Drive export.
