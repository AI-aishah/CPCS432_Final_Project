# Dental X-ray AI Research Demo

A Python inference backend and minimalist Streamlit interface for the CPCS432 dental X-ray project. The registry describes 37 trained configurations across classification, detection, segmentation, and ensemble tasks. Models load only when selected.

This is a research demonstration, not a clinically validated diagnostic system. Model checkpoints, source datasets, and annotation references are stored separately and are not included in this repository.

## Install and run

Use Python 3.12. Install the core backend and Streamlit dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

TensorFlow/Keras classification models and YOLOv8n have optional dependencies:

```bash
python -m pip install -r requirements-a1.txt       # Assignment 1 CNNs
python -m pip install -r requirements-detection.txt # YOLOv8n
```

Place the original, verified model artifacts in an external directory that preserves the paths listed in `dental_xray/models.json`, then configure the root and start the app:

```bash
export DENTAL_XRAY_ARTIFACT_ROOT=/path/to/project-artifacts
streamlit run streamlit_app.py
```

The app provides **Analyze**, **Compare Models**, and **Model Library**. Classification accepts compatible lesion or tooth crops; detection and segmentation require full radiographs. Inference runs only after the user submits the form.

## Demo samples

The development sample collection is kept outside Git because dataset redistribution and privacy permissions are not established. If you have authorized access, place the sample images in this layout and select them in the app:

```text
demo_samples/
├── DENTEX3/Classification/
│   ├── DENTEX3_Classification_001_Caries.png
│   └── DENTEX3_Classification_002_Impacted.png
├── DENTEX4/Classification/
│   ├── DENTEX4_Classification_001_Impacted.png
│   └── DENTEX4_Classification_002_PeriapicalLesion.png
├── HANOI/Classification/
│   ├── HANOI_Classification_001_PAI3.png
│   ├── HANOI_Classification_002_PAI4.png
│   └── HANOI_Classification_003_PAI5.png
├── HANOI/Detection/
│   ├── HANOI_Detection_001_PAI3.png
│   ├── HANOI_Detection_002_PAI4.png
│   └── HANOI_Detection_003_PAI4_PAI5.png
└── LESIONS/Segmentation/
    ├── LESIONS_Segmentation_001_PeriapicalLesion.png
    └── LESIONS_Segmentation_002_PeriapicalLesion.png
```

Use only authorized development samples; do not use the held-out test split for demonstrations or verification. Ground-truth comparison cards are available only for the exact development images with locally configured references. See `docs/STREAMLIT_APP.md` for input details.

## Python API

```python
from PIL import Image
from dental_xray import InferenceService

service = InferenceService()
models = service.list_models(task="classification")
result = service.analyze(
    Image.open("tooth_crop.png"),
    model_id="a2_mobilenetv2",
    input_kind="lesion_crop",
)
```

Use `input_kind="radiograph"` with detection or segmentation models. See [API documentation](docs/API.md) for comparison, output formats, and the complete interface.

## Verification and reproducibility

Run the default test suite:

```bash
python -m unittest discover -s tests -v
```

Checkpoint-backed tests require the external artifacts and development samples. Their setup and exact command are documented in `VERIFICATION_REPORT.md` and `IMPLEMENTATION_STATUS.md`. Verification records and model metadata are in `dental_xray/verification.json` and `dental_xray/models.json`.

See [artifact setup](docs/ARTIFACTS.md), [verification results](VERIFICATION_REPORT.md), [performance measurements](PERFORMANCE_REPORT.md), and [implementation summary](docs/IMPLEMENTATION_SUMMARY.md). GPU execution was not verified. Timings are operational observations, not benchmarks; no clinical performance claim is made.
