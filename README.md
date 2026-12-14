# CPCS432 Dental X-ray Research Demo

This repository contains the inference backend and a minimal Streamlit research application. Checkpoints and datasets remain in external storage; the Google Drive `02_Unified_Program/` folder is the shared-deliverable destination and is not a repository directory.

## Setup

Use Python 3.12 and install `requirements.txt` and `requirements-app.txt` in a clean virtual environment. TensorFlow CPU and Ultralytics are optional additions for the Assignment 1 Keras CNNs and YOLOv8n respectively; install `requirements-a1.txt` and `requirements-detection.txt` when using those models. The audited Joblib artifacts were serialized by scikit-learn 1.9.1; use that version where available to avoid cross-version warnings. Checkpoint compatibility depends on the original artifact versions.

```bash
python -m pip install -r requirements.txt -r requirements-app.txt
```

Place the audited Drive artifacts under a local artifact root preserving the relative paths in `dental_xray/models.json`, then set:

```bash
export DENTAL_XRAY_ARTIFACT_ROOT=/path/to/project-artifacts
```

No datasets or checkpoints belong in Git. See [API documentation](docs/API.md) and [artifact setup](docs/ARTIFACTS.md).

## Run the Streamlit application

After configuring the artifact root and installing the application dependencies:

```bash
streamlit run streamlit_app.py
```

The app provides Analyze, Compare Models, and Model Library sections. It uses the backend registry and inference service, caches one service resource across reruns, and calls inference only when the user presses an analysis button. Missing external artifacts are shown as unavailable rather than substituted.

See [Streamlit app setup and behavior](docs/STREAMLIT_APP.md). UI smoke tests run with:

```bash
python -m unittest discover -s tests -p 'test_streamlit_app.py' -v
```

To additionally exercise real uploaded-image classification, comparison, detection and segmentation paths, set `DENTAL_XRAY_RUN_STREAMLIT_CHECKPOINT_TESTS=1` and the artifact/sample environment variables described in `IMPLEMENTATION_STATUS.md`.

## Python interface

```python
from PIL import Image
from dental_xray import analyze, get_model_info, list_models

models = list_models("classification")
selected = "a2_mobilenetv2"
metadata = get_model_info(selected)
result = analyze(Image.open("tooth_crop.png"), selected, input_kind="lesion_crop")
```

Classification requires an explicit `input_kind` (`lesion_crop` or `tooth_crop`). Detection and segmentation use a full `radiograph`. Results include `inference_ms`; images are base64 PNG strings and masks are binary PNGs. Models load lazily when first selected. `InferenceService` instances can be reused by an application.

## Verification

The full verification matrix and limitations are in [VERIFICATION_REPORT.md](VERIFICATION_REPORT.md) and `dental_xray/verification.json`. The repository registers 37 configurations. Current real-checkpoint testing was CPU-only; GPU was not available/verified. Functional inference is research software and is not clinically validated.

Run contract tests with:

```bash
python -m unittest discover -s tests -v
```

Checkpoint-backed tests require artifacts and representative samples; see the verification report for the exact environment variables and commands.
